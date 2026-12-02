# High-Throughput LLM Gateway & Semantic Caching Proxy

An enterprise gateway that sits between application microservices and LLM providers
(OpenAI, Anthropic, self-hosted vLLM). It reduces redundant LLM spend, hides provider rate limits and
outages, and routes each query to the cheapest model that can answer it well.

**Live console:** [llm-gateway-console.vercel.app](https://llm-gateway-console.vercel.app) (UI preview on Vercel; it shows "Gateway unreachable" until a public gateway is connected, see [frontend/DEPLOY.md](frontend/DEPLOY.md))
**Read the full design:** [ARCHITECTURE.md](ARCHITECTURE.md)
**Backend split into 5 buildable parts:** [docs/BACKEND_PARTS.md](docs/BACKEND_PARTS.md)

## Highlights

- **Per-tenant token-bucket rate limiting** (requests/min and tokens/min) enforced atomically in Redis Lua.
- **Circuit breaking** per provider/model with exponential backoff, jitter, and automatic fallback to secondary providers.
- **Unified SSE streaming:** OpenAI, Anthropic, and vLLM streams normalized to one OpenAI-compatible format.
- **Semantic cache** on Redis Vector Search (HNSW): queries with cosine similarity ≥ 0.94 are served from cache in ≤ 10 ms.
- **Semantic router:** a lightweight classifier on the cache embedding sends simple queries to an 8B model and complex reasoning to frontier models.
- **Built for compute-heavy scale:** separate I/O, AI-compute, and generation planes; GPU dynamic batching; vLLM continuous batching with prefix-aware load balancing; KEDA autoscaling on queue depth; adaptive admission control and load shedding.
- **Client deadlines:** `x-request-timeout` caps every wait inside the gateway and returns a fast 504.
- **vLLM replica balancing:** consistent hashing on the prompt prefix (KV-cache reuse) with bounded load on queued tokens.
- **Self-correcting cache:** a sample of semantic hits is re-checked against the model; tenants whose cached answers disagree get a stricter threshold automatically.
- **PII protection:** requests containing PII are kept out of the cache by default, or redacted before they reach any provider.
- **Operations:** OpenTelemetry traces (Jaeger), Prometheus metrics, Envoy in front of the replicas, canary rollouts for router models, per-pod rate-limit leases for very high-traffic tenants.

## Targets

| Metric | Target |
|---|---|
| Throughput | ≥ 2,500 RPS per region |
| Gateway overhead | p99 < 15 ms |
| Semantic cache hit latency | ≤ 10 ms p95 |
| Token cost reduction | ≥ 40% vs. all-frontier baseline |

## Tech stack

| Layer | Technologies |
|---|---|
| Backend | FastAPI (uvloop), Go (optional data-plane), Redis Stack, PostgreSQL, PgBouncer |
| AI | vLLM, bge-small / e5-small embeddings (Triton / TEI), Redis Vector Search, classifier head |
| Infra | Kubernetes, Envoy, KEDA, Karpenter / Cluster Autoscaler, Helm, Argo CD |
| Observability | Prometheus, Grafana, OpenTelemetry |

## Architecture at a glance

```mermaid
flowchart LR
    Apps[Client services] --> LB[Envoy] --> GW[Gateway pods<br/>auth · rate limit · cache · route]
    GW <--> Redis[(Redis<br/>limits · vector cache)]
    GW <--> EMB[Embedding service<br/>GPU batching]
    GW --> VLLM[vLLM 8B / 70B]
    GW --> EXT[OpenAI / Anthropic]
    GW -. usage stream .-> PG[(PostgreSQL)]
    GW -. metrics .-> PROM[Prometheus / Grafana]
```

## Quickstart

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                   # install dependencies
uv run uvicorn gateway.main:app --port 8080
```

Or run the gateway with Redis Stack in Docker:

```bash
docker compose -f deploy/docker-compose.yml up --build
```

The built-in `mock` provider works without any provider API keys. Gateway keys and per-tenant
limits come from [config/seed.toml](config/seed.toml) (dev key: `sk-gw-dev-demo`):

```bash
curl -N http://localhost:8080/v1/chat/completions \
  -H "authorization: Bearer sk-gw-dev-demo" \
  -H "content-type: application/json" \
  -d '{"model":"mock/echo","stream":true,"messages":[{"role":"user","content":"hi"}]}'
```

Real providers are enabled by environment variables (see [.env.example](.env.example)). Models are
addressed as `provider/model`, e.g. `anthropic/claude-sonnet-5-5`, `openai/<model>`, or
`vllm/meta-llama/Llama-3.1-8B-Instruct`. Any OpenAI SDK works by pointing `base_url` at the gateway.

Run the tests (Redis integration tests run automatically when a Redis Stack is reachable on
`localhost:6379`, e.g. `docker compose -f deploy/docker-compose.yml up -d redis`):

```bash
uv run pytest
```

### Web console

`frontend/` is a React + TypeScript console for the gateway, served through Envoy on the same origin
as the API (`/` console, `/v1` gateway, `/admin` admin API), so there is no CORS and the page can
read every `x-gateway-*` header.

- **Playground:** send prompts (streamed or not) with any key and model; each answer shows the
  cache result, routing tier and score, the model that answered, gateway overhead, time to first
  token, tokens, PII handling, the fallback path, remaining quota and a Jaeger trace link.
  *Send twice* shows the second answer coming from the cache.
- **Tenants & keys:** create and edit tenants (limits, priority, lowest tier, PII mode, enabled),
  create keys (shown once) and revoke them, purge a tenant's cache. Changes reach the gateways
  within a second.
- **Usage & savings:** requests, cache hit rate, actual vs all-frontier cost and savings, per
  serving target, from the metering pipeline.

With Docker: open http://localhost:8080 (dev key `sk-gw-dev-demo`, admin token `dev-admin-token`;
the admin API imports `config/seed.toml` at startup). For frontend development:

```bash
cd frontend && npm install && npm run dev   # http://localhost:5173, proxies /v1 and /admin to :8080
npm test                                    # unit tests (SSE parser)
```

### Response headers worth knowing

| Header | Meaning |
|---|---|
| `x-gateway-cache` | `hit-exact`, `hit-semantic`, `miss`, `bypass`, or `skip:<reason>` |
| `x-gateway-cache-similarity` | cosine similarity of the best cached match |
| `x-gateway-target` | which provider/model actually answered |
| `x-gateway-attempts` | the retry / fallback path, when there was more than one attempt |
| `x-ratelimit-remaining-requests` / `-tokens` | the tenant's remaining quota |
| `x-gateway-route` | router decision: tier, score, and which model decided (`model`, `canary`, ...) |
| `x-gateway-overhead-ms` | time the gateway itself added before the first byte |
| `x-gateway-pii` | PII found in the request and what was done (`not_cached:…` or `redacted:…`) |
| `x-trace-id` | OpenTelemetry trace id (look it up in Jaeger) |
| `x-request-id` | request id (a well-formed incoming one is reused) |

Request headers:

| Header | Effect |
|---|---|
| `Cache-Control: no-store` or `x-gateway-cache: off` | skip the cache for this request |
| `x-request-timeout: <seconds>` | deadline for the whole request; past it the gateway returns 504 |
| `traceparent` | W3C trace context: the gateway's spans join your trace |

### Web UI and dry runs

The gateway serves the Switchyard page at `http://localhost:8080/ui/` (`/` redirects there; turn it
off with `GW_UI_ENABLED=false`). Its live router panel calls `POST /v1/explain`, which takes a
chat-completions body and returns the cache lookup, routing decision and target chain **without
calling a model**. Nothing is cached and no tokens are charged, but the call counts against the
tenant's requests per minute. The panel's "Send for real" button makes a normal chat call, so a
repeat of the same prompt then shows as a cache hit.

```bash
curl localhost:8080/v1/explain -H "authorization: Bearer sk-gw-dev-demo" \
  -H "content-type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"hi"}]}'
```

### Google sign-in for the console

The web console and admin API can sit behind Google sign-in (oauth2-proxy, PKCE, server-side
sessions in Redis), letting through only the emails you list. API clients are unaffected. Setup and
the production checklist: [deploy/sso/README.md](deploy/sso/README.md).

### Control plane (admin API)

With `GW_DATABASE_URL` set, tenants, API keys and routing come from Postgres and are managed through
the admin API (`uv run uvicorn control_plane.app:create_admin_app --factory --port 8090`, bearer
`CP_ADMIN_TOKEN`). Changes reach every gateway pod in well under a second via Redis pub/sub.

```bash
curl -X POST localhost:8090/admin/tenants -H "authorization: Bearer $CP_ADMIN_TOKEN"      -H "content-type: application/json" -d '{"id": "acme", "rpm": 600, "tpm": 1000000}'
curl -X POST localhost:8090/admin/tenants/acme/keys -H "authorization: Bearer $CP_ADMIN_TOKEN"   # key shown once
curl "localhost:8090/admin/usage?tenant_id=acme&hours=24" -H "authorization: Bearer $CP_ADMIN_TOKEN"
```

The metering worker (`uv run python -m workers.metering`) moves usage events from the Redis Stream
into Postgres; `/admin/usage` reports spend, counterfactual spend and the savings percentage.

### Semantic routing

Use `"model": "auto"` and the gateway picks a tier from a complexity score: `small` (8B-class),
`medium`, or `frontier`, configured in [config/seed.toml](config/seed.toml). Force a tier with
`auto:small|medium|frontier`; `x-gateway-route` shows the decision. If a tier is down, requests move
*up* to stronger tiers, never down.

The classifier is a logistic regression over the query embedding plus prompt features, trained by
`uv run python -m workers.router_training.train`. **The bundled model is trained on a synthetic seed
set** (see [the metrics files](gateway/router/models)), which is far easier than real traffic.
Retrain with labeled production prompts (`--data labels.jsonl`) before relying on it. Router models
are stored per embedder (`router-full--<embedder>.npz`) and the gateway loads the one that matches
its embedding model; train one for a new embedder with `--embedding-url`. Train with `--candidate`
to stage a new model and set `GW_ROUTER_CANARY_PERCENT` to route a share of traffic with it; it is
always scored in shadow (`router_canary_decisions_total`) so you can compare before promoting it.

## Status

All five parts are implemented ([docs/BACKEND_PARTS.md](docs/BACKEND_PARTS.md)):

| Part | What's in it |
|---|---|
| 1 — Core Gateway & Providers | OpenAI-compatible API; OpenAI / Anthropic / vLLM / mock adapters; unified SSE |
| 2 — Traffic Control & Resilience | API keys, Redis token buckets (RPM + TPM), circuit breakers, fallback, retry budget, AIMD |
| 3 — Semantic Cache | exact L1/L2 + Redis HNSW vector cache, batched embedding service |
| 4 — Semantic Router | complexity classifier, tiers, upward-only fallback, training pipeline |
| 5 — Control Plane & Observability | Postgres admin API, live config reload, metering worker, Prometheus/Grafana, k8s + KEDA |
| Beyond the five parts | client deadlines, OpenTelemetry tracing, vLLM replica balancing, cache spot-checks, router canaries, PII protection, rate-limit leases, Envoy edge proxy |

**Not built yet (final roadmap phase):** multi-region deployment (per-region stacks with tenant
homing and a split global rate budget) and a Go rewrite of the data plane. Both are infrastructure
or separate projects rather than features of this codebase.

## Measured results (and their limits)

Measured on a Windows laptop (Docker Desktop), mock upstreams. Treat them as a sanity check,
not a benchmark.

| What | Result |
|---|---|
| Gateway overhead, cache hit (Linux container) | p50 0.93 ms, p99 3.3 ms |
| Gateway overhead, cache miss incl. rate limit + cache lookup + routing (Linux container) | p50 2.8 ms, p99 12.7 ms (SLO < 15 ms) |
| Exact cache hit vs. 300 ms-TTFT upstream (end to end) | ~6 ms vs ~325 ms |
| Gateway vs. a bare FastAPI app, same client | ~4 % lower throughput |
| Config change (new key, revoked key) visible on the gateway | < 1 s (tested) |
| Zipf workload, `model=auto` (`loadtest/run.py`) | 82–94 % cache hits, 87–96 % lower cost than all-frontier |

The cost savings depend entirely on the workload's repetition and on how well the router is
trained. The bundled router model is trained on synthetic data.

### Throughput (k6, inside Docker on the same laptop)

Measured with `loadtest/k6_capacity.js` running in a container on the Docker network (8-core /
12-thread laptop, 8 GB Docker VM, mock upstreams with no model latency). Each gateway pod is one
Python process (one CPU core).

| Scenario | Result |
|---|---|
| 1 pod, cache hits only, saturated | 616–640 RPS, 0 errors, pod at 100 % CPU |
| 1 pod, cache misses, cache bypassed | 581 RPS |
| 1 pod, new prompts with the cache on (embed + vector search + cache write) | 250–376 RPS |
| 3 pods, cache hits only | 1,363 RPS |
| 5 pods, cache hits only | 1,339 RPS (the laptop runs out of CPU at 3 pods) |
| 3 pods, mixed (60 % repeats), saturated | 550–770 RPS |
| 3 pods, cache hits at a steady 700 RPS (about 50 % CPU) | overhead p50 0.7–1.3 ms, p99 10–31 ms |

**2,500 RPS was not reached on this hardware.** One pod serves about 600 requests/sec of cached
traffic and about 300–550 of mixed traffic, so 2,500 RPS needs roughly 5–8 pods on dedicated cores,
which matches the sizing in ARCHITECTURE.md (6–8 pods × 2 vCPU). Confirming it needs a cluster or a
larger machine: run `k6 run -e URLS=... -e KEY=... loadtest/k6_capacity.js` against 6+ pods.

Load testing found and fixed three problems:

- **Cancelled vector searches forced Redis reconnects.** A timed-out search was cancelled
  mid-command, so redis-py dropped the connection (about 1 reconnect per 5 requests under
  load). Searches now finish in the background after the deadline: 8× fewer reconnects.
- **Busy Redis was mistaken for an outage.** Heavy vector searches and rate-limit calls shared
  one Redis, and one slow reply switched a pod to local rate limits for 5 s. The cache now has its
  own Redis (`GW_REDIS_CACHE_URL`), and the fallback needs 3 consecutive failures.
- **Timeouts were too tight for a loaded gateway.** A saturated event loop couldn't read replies
  within 100 ms; hot-path timeouts are now 0.5 s (read) and 1 s (connect).

## Running everything

```bash
docker compose -f deploy/docker-compose.yml up -d --build
# console + gateway via Envoy :8080 (2 replicas) · admin API :8090 (token dev-admin-token) · embeddings :8081
# Prometheus :9090 · Grafana :3000 (dashboard "LLM Gateway") · Jaeger :16686 · Envoy admin :9901
uv run python -m loadtest.run --spawn          # quick local load + cost simulation
k6 run -e URL=http://localhost:8080 loadtest/k6.js   # real throughput test (SLO thresholds)
```

Kubernetes manifests with per-plane autoscaling (HPA for gateways; KEDA on embedding queue time,
vLLM queue depth / KV-cache usage, and metering stream lag) are in [deploy/k8s](deploy/k8s).
