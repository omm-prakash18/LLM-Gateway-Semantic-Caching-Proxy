"""Live end-to-end check of the running stack (docker compose) against ARCHITECTURE.md.

Needs: the compose stack (gateway :8080, admin :8090, Redis, Postgres, metering) and a second
gateway "gw2" on :8082 whose vLLM provider points at a host that doesn't exist:

  docker run -d --name gw2 --network deploy_default -p 8082:8080 \
    -e GW_REDIS_URL=redis://redis:6379/0 -e GW_REDIS_CACHE_URL=redis://redis-cache:6379/0 \
    -e GW_DATABASE_URL=postgresql://gateway:gateway@postgres:5432/gateway \
    -e GW_VLLM_BASE_URL=http://vllm-down:8000/v1 -e 'GW_VLLM_MODELS=["llama-8b"]' deploy-gateway

Run:  uv run python scripts/e2e_check.py
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
import uuid

import httpx
import redis

GW1, GW2, ADMIN = "http://127.0.0.1:8080", "http://127.0.0.1:8082", "http://127.0.0.1:8090"
# The admin token comes from deploy/.env when set there (CP_ADMIN_TOKEN), else the dev default.
ADMIN_H = {"authorization": f"Bearer {os.environ.get('CP_ADMIN_TOKEN', 'dev-admin-token')}"}
results: list[tuple[str, bool, str]] = []
# One persistent client per service: a fresh client per call costs ~300 ms on Windows (proxy and
# certificate discovery), which would drown the latencies these checks measure.
_clients: dict[str, httpx.Client] = {}


def client(base: str) -> httpx.Client:
    if base not in _clients:
        _clients[base] = httpx.Client(base_url=base, timeout=15, trust_env=False)
    return _clients[base]


def check(section: str, name: str, ok: bool, detail: str = "") -> bool:
    results.append((f"{section}: {name}", ok, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    return ok


def chat(base, key, text, model="mock/echo", stream=False, nocache=False, timeout=15):
    h = {"authorization": f"Bearer {key}"} if key is not None else {}
    if nocache:
        h["cache-control"] = "no-store"
    body = {"model": model, "stream": stream, "messages": [{"role": "user", "content": text}]}
    t0 = time.perf_counter()
    r = client(base).post("/v1/chat/completions", json=body, headers=h, timeout=timeout)
    return r, (time.perf_counter() - t0) * 1000


def scrape(base) -> str:
    """/metrics of one gateway. Envoy doesn't expose /metrics publicly (it carries tenant labels), so
    for the gateways behind it (GW1) read a replica from inside the Docker network, as Prometheus does."""
    if base != GW1:
        return client(base).get("/metrics").text
    code = "import urllib.request;print(urllib.request.urlopen('http://127.0.0.1:8080/metrics').read().decode())"
    out = subprocess.run(["docker", "exec", "deploy-gateway-1", "python", "-c", code],
                         check=True, capture_output=True, text=True)
    return out.stdout


def metric(base, pattern) -> float | None:
    m = re.search(pattern, scrape(base), re.M)
    return float(m.group(1)) if m else None


def admin(method, path, **kw):
    return client(ADMIN).request(method, path, headers=ADMIN_H, **kw)


def wait_key(base, key, status=200, timeout=3.0) -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if chat(base, key, "ping", nocache=True)[0].status_code == status:
            return time.perf_counter() - t0
        time.sleep(0.02)
    return float("inf")


def main() -> int:
    run = uuid.uuid4().hex[:6]
    r_local = redis.Redis.from_url("redis://127.0.0.1:6379/0")  # Redis A: limits, pub/sub
    r_cache = redis.Redis.from_url("redis://127.0.0.1:6380/0")  # Redis B: cache + vectors

    # ------------------------------------------------------------------ A. gateway core
    print("\nA. Gateway core (Part 1)")
    for base in (GW1, GW2):
        check("A", f"{base} ready", client(base).get("/readyz").status_code == 200)
    models = [m["id"] for m in client(GW2).get("/v1/models").json()["data"]]
    check("A", "/v1/models lists providers + auto tiers", {"vllm/llama-8b", "auto"} <= set(models), str(models))

    # ------------------------------------------------------------------ B. control plane
    print("\nB. Control plane + auth (Part 5, Part 2)")
    t_main, t_small = f"e2e-{run}", f"e2e-small-{run}"
    # below the lease threshold (6,000 rpm), so its limits are checked exactly per request
    admin("POST", "/admin/tenants", json={"id": t_main, "rpm": 5000, "tpm": 100000000})
    admin("POST", "/admin/tenants", json={"id": t_small, "rpm": 3, "tpm": 100000})
    admin("PUT", "/admin/config/routing", json={
        "tiers": {"small": ["mock/small-8b"], "medium": ["mock/medium"], "frontier": ["mock/frontier"]}})
    key = admin("POST", f"/admin/tenants/{t_main}/keys").json()["key"]
    small_key = admin("POST", f"/admin/tenants/{t_small}/keys").json()["key"]
    d1, d2 = wait_key(GW1, key), wait_key(GW2, key)
    check("B", "new key live on BOTH gateways via pub/sub < 1 s", max(d1, d2) < 1, f"gw1 {d1*1000:.0f} ms, gw2 {d2*1000:.0f} ms")
    r, _ = chat(GW1, None, "x")
    check("B", "missing key -> 401", r.status_code == 401)
    r, _ = chat(GW1, "sk-gw-nope", "x")
    check("B", "invalid key -> 401", r.status_code == 401)

    r, ms = chat(GW1, key, f"hello {run}", nocache=True)
    body = r.json()
    check("A", "non-streaming completion (OpenAI shape)",
          r.status_code == 200 and body["object"] == "chat.completion" and body["usage"]["total_tokens"] > 0,
          f"{ms:.0f} ms, request id {r.headers.get('x-request-id', '')[:8]}")
    r, _ = chat(GW1, key, f"stream {run}", stream=True, nocache=True)
    frames = [ln for ln in r.text.splitlines() if ln.startswith("data: ")]
    check("A", "streaming SSE ends with [DONE]",
          r.headers["content-type"].startswith("text/event-stream") and frames[-1] == "data: [DONE]",
          f"{len(frames)} frames")

    # ------------------------------------------------------------------ C. rate limiting
    print("\nC. Rate limiting (Part 2)")
    codes, retry = [], None
    for i in range(6):  # alternate pods: the limit must be enforced across BOTH
        r, _ = chat(GW1 if i % 2 == 0 else GW2, small_key, f"rl {i} {run}", nocache=True)
        codes.append(r.status_code)
        if r.status_code == 429:
            retry = r.headers.get("retry-after")
            limit_hdr = r.headers.get("x-ratelimit-limit-requests")
    check("C", "rpm=3 enforced across 2 pods: exactly 3 x 200 then 429", codes.count(200) == 3 and codes[3:] == [429] * 3, str(codes))
    check("C", "429 carries Retry-After + x-ratelimit headers", retry is not None and limit_hdr == "3", f"Retry-After {retry}s (3 rpm => 20 s)")
    r, _ = chat(GW2, key, f"other tenant {run}", nocache=True)
    check("C", "other tenant unaffected", r.status_code == 200)
    keys = [k.decode() for k in r_local.scan_iter(match=f"rl:{{{t_small}}}:*")]
    check("C", "buckets live in Redis under a cluster hash tag", len(keys) == 2, str(sorted(keys)))
    rem = int(r.headers.get("x-ratelimit-remaining-tokens", "0"))
    check("C", "TPM bucket reconciled after response (est -> actual)", rem > 100_000_000 - 2_000, f"remaining tokens {rem}")

    # ------------------------------------------------------------------ D. circuit breaker
    print("\nD. Circuit breaker + fallback (Part 2) -- vllm-down is unreachable")
    admin("PUT", "/admin/config/fallbacks", json={"vllm/llama-8b": ["mock/echo"]})
    time.sleep(0.3)
    rows = []
    for i in range(10):
        r, ms = chat(GW2, key, f"cb {i} {run}", model="vllm/llama-8b", nocache=True)
        rows.append((r.status_code, r.headers.get("x-gateway-target"), r.headers.get("x-gateway-attempts", ""), ms))
    check("D", "clients never see the outage (10/10 x 200)", all(s == 200 for s, *_ in rows))
    check("D", "served by fallback mock/echo", all(t == "mock/echo" for _, t, *_ in rows))
    tried = sum("vllm/llama-8b:error_502" in a for *_, a, _ in rows)
    skipped = sum("skipped_open" in a for *_, a, _ in rows)
    check("D", "breaker opens after 5 consecutive failures, then skips instantly", tried == 5 and skipped == 5,
          f"{tried} failed attempts, {skipped} skipped")
    fast = [ms for *_, a, ms in rows if "skipped_open" in a]
    check("D", "open circuit wastes no time on the dead upstream", max(fast) < 100, f"max {max(fast):.0f} ms when open")
    check("D", "gw2 exports circuit_breaker_state=2 (open)",
          metric(GW2, r'^circuit_breaker_state\{target="vllm/llama-8b"\} (\S+)') == 2.0)
    check("D", "OPEN broadcast to gw1 via Redis pub/sub",
          metric(GW1, r'^circuit_breaker_state\{target="vllm/llama-8b"\} (\S+)') == 2.0)
    admin("PUT", "/admin/config/fallbacks", json={})
    time.sleep(0.3)
    r, ms = chat(GW2, key, f"no fallback {run}", model="vllm/llama-8b", nocache=True)
    check("D", "no fallback + open circuit -> fast 503 + Retry-After", r.status_code == 503 and ms < 100,
          f"{r.status_code} in {ms:.0f} ms, Retry-After {r.headers.get('retry-after')}")
    errs = metric(GW2, r'^upstream_errors_total\{outcome="error_502",target="vllm/llama-8b"\} (\S+)')
    check("D", "upstream errors counted in /metrics", errs == 5.0, f"{errs}")

    # ------------------------------------------------------------------ E. semantic cache
    print("\nE. Semantic cache (Part 3)")
    q = f"What is the capital of France? [{run}]"
    r1, ms1 = chat(GW1, key, q)
    time.sleep(0.3)
    r2, ms2 = chat(GW1, key, q)
    # First request: any miss ("miss", or "miss:embed_timeout" when a cold embedding service is slow).
    first, second = r1.headers["x-gateway-cache"], r2.headers["x-gateway-cache"]
    check("E", "repeat -> hit-exact", first.startswith("miss") and second == "hit-exact",
          f"{first} {ms1:.0f} ms -> {second} {ms2:.0f} ms, lookup {r2.headers.get('x-gateway-cache-lookup-ms')} ms")
    r3, _ = chat(GW2, key, q)
    check("E", "cache shared across pods (gw2 hits gw1's answer via Redis L2)", r3.headers["x-gateway-cache"] == "hit-exact")
    docs = int(r_cache.ft("idx:semcache").info()["num_docs"])
    check("E", "Redis HNSW vector index populated", docs > 0, f"{docs} vectors")
    r, _ = chat(GW1, key, q, nocache=True)
    check("E", "Cache-Control: no-store bypasses", r.headers["x-gateway-cache"] == "bypass")

    # ------------------------------------------------------------------ F. router
    print("\nF. Semantic router (Part 4)")
    r, _ = chat(GW1, key, "Translate 'good night' into German.", model="auto", nocache=True)
    check("F", "simple prompt -> small tier", r.headers.get("x-gateway-target") == "mock/small-8b", r.headers.get("x-gateway-route", ""))
    r, _ = chat(GW1, key, "Design a multi-region payment ledger with exactly-once semantics; analyze failure modes "
                "and trade-offs step by step.", model="auto", nocache=True)
    check("F", "complex prompt -> frontier tier", r.headers.get("x-gateway-target") == "mock/frontier", r.headers.get("x-gateway-route", ""))
    oh = float(r.headers["x-gateway-overhead-ms"])
    check("F", "gateway overhead on a routed miss < 15 ms", oh < 15, f"{oh:.2f} ms")

    # ------------------------------------------------------------------ I. new capabilities
    print("\nI. Deadlines, tracing, PII, edge proxy")
    t0 = time.perf_counter()
    r = client(GW2).post(
        "/v1/chat/completions",
        json={"model": "vllm/llama-8b", "messages": [{"role": "user", "content": f"deadline {run}"}]},
        headers={"authorization": f"Bearer {key}", "cache-control": "no-store", "x-request-timeout": "0.3"},
    )
    took = (time.perf_counter() - t0) * 1000
    check("I", "x-request-timeout bounds the whole request", r.status_code in (503, 504) and took < 600,
          f"{r.status_code} in {took:.0f} ms with a 300 ms budget")
    r = client(GW2).post("/v1/chat/completions", json={"model": "auto", "messages": [{"role": "user", "content": "x"}]},
                         headers={"authorization": f"Bearer {key}", "x-request-timeout": "abc"})
    check("I", "invalid x-request-timeout -> 400", r.status_code == 400)

    r, _ = chat(GW1, key, f"Define latency. [{run}]", model="auto", nocache=True)
    trace_id = r.headers.get("x-trace-id", "")
    found = False
    for _ in range(20):  # spans are exported in batches
        time.sleep(0.5)
        resp = httpx.get(f"http://127.0.0.1:16686/api/traces/{trace_id}", timeout=5, trust_env=False)
        if resp.status_code == 200 and resp.json().get("data"):
            ops = sorted({sp["operationName"] for sp in resp.json()["data"][0]["spans"]})
            found = {"gateway.chat", "rate_limit", "route", "upstream"} <= set(ops)
            break
    check("I", "request trace exported to Jaeger with stage spans", found, f"trace {trace_id[:12]}... {ops if found else ''}")

    r, _ = chat(GW1, key, f"My email is jane.doe@example.com, what is my plan? [{run}]")
    check("I", "PII kept out of the cache by default", r.headers.get("x-gateway-cache") == "skip:pii"
          and r.headers.get("x-gateway-pii") == "not_cached:EMAIL=1", r.headers.get("x-gateway-pii", ""))

    r, _ = chat(GW1, key, f"route check [{run}]", model="auto", nocache=True)
    check("I", "Docker router uses the full model (not the backup)", "src=model" in r.headers.get("x-gateway-route", ""),
          r.headers.get("x-gateway-route", ""))

    clusters = httpx.get("http://127.0.0.1:9901/clusters", timeout=5, trust_env=False).text
    served = [int(v) for v in re.findall(r"^gateway::[\d.:]+::rq_total::(\d+)$", clusters, re.M)]
    healthy = clusters.count("health_flags::healthy")
    check("I", "Envoy spreads traffic over healthy gateway replicas", len(served) >= 2 and min(served) > 0 and healthy >= 2,
          f"requests per replica {served}, {healthy} healthy")

    # ------------------------------------------------------------------ G. Redis outage
    print("\nG. Redis outage (fail-safe design)")
    subprocess.run(["docker", "pause", "deploy-redis-1"], check=True, capture_output=True)
    try:
        lat, codes = [], []
        for i in range(12):
            r, ms = chat(GW1, key, f"redis down {i} {run}")
            codes.append(r.status_code)
            lat.append(ms)
        check("G", "requests keep succeeding with Redis paused", codes == [200] * 12, str(codes))
        # Each replica needs 3 consecutive failures before switching to local fallbacks (so one
        # slow reply under load isn't mistaken for an outage); :8080 is 2 replicas behind Envoy.
        check("G", "after <= 3 slow requests per replica the gateway uses local fallbacks", max(lat[6:]) < 100,
              f"first 6: {', '.join(f'{x:.0f}' for x in lat[:6])} ms, then max {max(lat[6:]):.0f} ms")
    finally:
        subprocess.run(["docker", "unpause", "deploy-redis-1"], check=True, capture_output=True)

    # ------------------------------------------------------------------ H. metering
    print("\nH. Metering pipeline (Part 5)")
    time.sleep(7)  # Redis-degraded window (5 s) + sink flush + worker batch
    usage = admin("GET", "/admin/usage", params={"tenant_id": t_main, "hours": 1}).json()
    check("H", "usage events reached Postgres via Redis Stream + worker", usage["requests"] > 20,
          f"{usage['requests']} requests, hit rate {usage['cache_hit_rate']:.0%}, savings {usage['savings_pct']}%")
    dropped = metric(GW1, r"^usage_events_dropped (\S+)")
    check("H", "no usage events dropped during the Redis pause (buffered, then flushed)", dropped == 0.0, f"{dropped}")

    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    for name, _, detail in failed:
        print(f"  FAILED: {name} {detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
