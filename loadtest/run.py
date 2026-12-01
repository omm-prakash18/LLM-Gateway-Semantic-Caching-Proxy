"""Load test + cost simulation for the gateway.

    uv run python -m loadtest.run --spawn --concurrency 64 --duration 30

Workload: prompts from the router's seed dataset (simple and complex), drawn with a Zipf
distribution, so a few prompts are popular and most are rare, as in real traffic. That is
what makes caching pay off, so the measured savings depend on --zipf and --pool.

Reports throughput, end-to-end latency, gateway overhead (from x-gateway-overhead-ms), cache hit
rate, tier mix, and spend vs the all-frontier counterfactual (read from /metrics before and after).

--spawn starts a gateway subprocess (mock providers with a simulated time-to-first-token) so the
load generator and the gateway don't share one event loop.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import random
import re
import statistics
import subprocess
import sys
import time
from collections import Counter

import httpx
import numpy as np

from workers.router_training.dataset import synthetic_examples

COST_RE = re.compile(r'^cost_usd_total\{path="(\w+)",tenant="[^"]*"\} ([0-9.e+-]+)$', re.M)


def pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    return float(np.percentile(values, q))


async def scrape_cost(client: httpx.AsyncClient) -> dict[str, float]:
    text = (await client.get("/metrics")).text
    out: dict[str, float] = {"actual": 0.0, "counterfactual": 0.0}
    for path, value in COST_RE.findall(text):
        out[path] = out.get(path, 0.0) + float(value)
    return out


async def run(args: argparse.Namespace) -> None:
    prompts = [e.prompt for e in synthetic_examples(per_template=40, seed=1)]
    random.Random(3).shuffle(prompts)
    prompts = prompts[: args.pool]
    # Zipf weights: rank r gets weight 1 / r^a
    weights = [1 / (r ** args.zipf) for r in range(1, len(prompts) + 1)]

    limits = httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency)
    headers = {"authorization": f"Bearer {args.key}"}
    async with httpx.AsyncClient(base_url=args.url, headers=headers, limits=limits, timeout=30) as client:
        for _ in range(100):
            try:
                if (await client.get("/readyz")).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.2)
        before = await scrape_cost(client)

        latencies: list[float] = []
        overhead_hit: list[float] = []
        overhead_miss: list[float] = []
        statuses: Counter[int] = Counter()
        cache: Counter[str] = Counter()
        targets: Counter[str] = Counter()
        rng = random.Random(7)
        deadline = time.perf_counter() + args.duration

        async def worker() -> None:
            while time.perf_counter() < deadline:
                prompt = rng.choices(prompts, weights)[0]
                body = {"model": args.model, "messages": [{"role": "user", "content": prompt}],
                        "stream": args.stream}
                t0 = time.perf_counter()
                try:
                    r = await client.post("/v1/chat/completions", json=body)
                    await r.aread()
                except httpx.HTTPError:
                    statuses[0] += 1
                    continue
                latencies.append((time.perf_counter() - t0) * 1000)
                statuses[r.status_code] += 1
                c = r.headers.get("x-gateway-cache", "none")
                cache[c.split(":")[0]] += 1
                if r.status_code == 200:
                    targets[r.headers.get("x-gateway-target", "cache")] += 1
                if (oh := r.headers.get("x-gateway-overhead-ms")) is not None:
                    (overhead_hit if c.startswith("hit") else overhead_miss).append(float(oh))

        started = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(args.concurrency)))
        elapsed = time.perf_counter() - started
        await asyncio.sleep(0.5)  # let the gateway finish background accounting
        after = await scrape_cost(client)

    total = sum(statuses.values())
    hits = sum(v for k, v in cache.items() if k.startswith("hit"))
    spent = after["actual"] - before["actual"]
    counterfactual = after["counterfactual"] - before["counterfactual"]
    print(f"\nrequests      {total}  in {elapsed:.1f}s  ->  {total / elapsed:,.0f} RPS "
          f"(concurrency {args.concurrency}, upstream TTFT {args.ttft_ms} ms)")
    print(f"status        {dict(statuses)}")
    p50, p95, p99 = (pct(latencies, q) for q in (50, 95, 99))
    print(f"latency ms    p50 {p50:.1f}  p95 {p95:.1f}  p99 {p99:.1f}")
    print(f"overhead ms   miss p50 {pct(overhead_miss, 50):.2f}  p99 {pct(overhead_miss, 99):.2f}   "
          f"hit p50 {pct(overhead_hit, 50):.2f}  p99 {pct(overhead_hit, 99):.2f}")
    print(f"cache         hit rate {hits / max(1, total):.1%}  {dict(cache)}")
    print(f"served by     {dict(targets.most_common())}")
    if counterfactual > 0:
        print(f"cost          ${spent:.4f} vs ${counterfactual:.4f} all-frontier  ->  "
              f"savings {100 * (1 - spent / counterfactual):.1f}%")
    if latencies:
        print(f"mean latency  {statistics.mean(latencies):.1f} ms")


def spawn_gateway(args: argparse.Namespace) -> subprocess.Popen:
    env = {
        **os.environ,
        "GW_ENABLE_MOCK_PROVIDER": "true",
        "GW_MOCK_TTFT_MS": str(args.ttft_ms),
        "GW_REDIS_URL": args.redis_url,
        "GW_SSE_PING_INTERVAL_S": "15",
    }
    env.pop("GW_DATABASE_URL", None)  # use the seed config (dev key)
    port = args.url.rsplit(":", 1)[1].strip("/")
    cmd = [sys.executable, "-m", "uvicorn", "gateway.main:app", "--port", port, "--no-access-log",
           "--log-level", "warning"]
    return subprocess.Popen(cmd, env=env)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--key", default="sk-gw-dev-loadtest")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--duration", type=float, default=20)
    ap.add_argument("--pool", type=int, default=400, help="distinct prompts")
    ap.add_argument("--zipf", type=float, default=1.0, help="popularity skew (0 = uniform)")
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--spawn", action="store_true", help="start a local gateway subprocess")
    ap.add_argument("--ttft-ms", type=float, default=50, help="mock upstream time to first token")
    ap.add_argument("--redis-url", default="redis://localhost:6379/0")
    args = ap.parse_args()

    proc = spawn_gateway(args) if args.spawn else None
    try:
        asyncio.run(run(args))
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=15)


if __name__ == "__main__":
    main()
