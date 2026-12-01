# High-Throughput LLM Gateway & Semantic Caching Proxy

An enterprise gateway that sits between application microservices and LLM providers
(OpenAI, Anthropic, self-hosted vLLM). It reduces redundant LLM spend, hides provider rate limits and
outages, and routes each query to the cheapest model that can answer it well.

**Read the full design:** [ARCHITECTURE.md](ARCHITECTURE.md)
**Backend split into 5 buildable parts:** [docs/BACKEND_PARTS.md](docs/BACKEND_PARTS.md)

## Highlights

- **Per-tenant token-bucket rate limiting** (requests/min and tokens/min) enforced atomically in Redis Lua.
- **Circuit breaking** per provider/model with exponential backoff, jitter, and automatic fallback to secondary providers.
- **Unified SSE streaming:** OpenAI, Anthropic, and vLLM streams normalized to one OpenAI-compatible format.
- **Semantic cache** on Redis Vector Search (HNSW): queries with cosine similarity ≥ 0.94 are served from cache in ≤ 10 ms.
- **Semantic router:** a lightweight classifier on the cache embedding sends simple queries to an 8B model and complex reasoning to frontier models.
- **Built for compute-heavy scale:** separate I/O, AI-compute, and generation planes; GPU dynamic batching; vLLM continuous batching with prefix-aware load balancing; KEDA autoscaling on queue depth; adaptive admission control and load shedding.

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

### Response headers worth knowing

| Header | Meaning |
|---|---|
| `x-gateway-cache` | `hit-exact`, `hit-semantic`, `miss`, `bypass`, or `skip:<reason>` |
| `x-gateway-cache-similarity` | cosine similarity of the best cached match |
| `x-gateway-target` | which provider/model actually answered |
| `x-gateway-attempts` | the retry / fallback path, when there was more than one attempt |
| `x-ratelimit-remaining-requests` / `-tokens` | the tenant's remaining quota |

Send `Cache-Control: no-store` (or `x-gateway-cache: off`) to skip the cache for one request.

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
set** (see [metrics.json](gateway/router/models/metrics.json)), which is far easier than real traffic.
Retrain with labeled production prompts (`--data labels.jsonl`) before relying on it, and with
`--embedding-url` when the gateway uses a real embedding model (models are tied to their embedder).

## Status

| Part | Status |
|---|---|
| 1 — Core Gateway & Providers | ✅ Done |
| 2 — Traffic Control & Resilience | ✅ Done |
| 3 — Semantic Cache | ✅ Done |
| 4 — Semantic Router | ✅ Done |
| 5 — Control Plane, Metering & Observability | ⏳ Next |
