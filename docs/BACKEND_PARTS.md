# Backend Breakdown — 5 Parts

The backend is split into five parts. Each one has its own folder, its own responsibility, and a
small Python interface that the others call. This means each part can be built, tested, and
replaced on its own. See [ARCHITECTURE.md](../ARCHITECTURE.md) for the full design.

| # | Part | One-line job | Folder |
|---|------|--------------|--------|
| 1 | **Core Gateway & Providers** | Accept OpenAI-style requests, call OpenAI / Anthropic / vLLM, stream back one unified SSE format | `gateway/app/{api,providers,streaming}` |
| 2 | **Traffic Control & Resilience** | Authenticate tenants, rate-limit them, and keep requests flowing when providers fail | `gateway/app/{auth,ratelimit,resilience}` |
| 3 | **Semantic Cache** | Answer repeated or similar questions from Redis in ≤ 10 ms | `gateway/app/cache` + `inference/embedding` |
| 4 | **Semantic Router** | Send simple prompts to a cheap 8B model and hard ones to frontier models | `gateway/app/router` + `inference/vllm` |
| 5 | **Control Plane, Metering & Observability** | Store tenants/policies, record usage and cost, expose metrics, dashboards, and load tests | `control_plane/`, `workers/`, `observability/`, `loadtest/` |

## How the parts fit in one request

```mermaid
flowchart LR
    REQ[Client request] --> P2A[Part 2<br/>auth + rate limit]
    P2A --> P3[Part 3<br/>semantic cache]
    P3 -- hit --> RESP[SSE response]
    P3 -- miss --> P4[Part 4<br/>router picks tier]
    P4 --> P2B[Part 2<br/>circuit breaker + fallback]
    P2B --> P1[Part 1<br/>provider adapter + SSE normalization]
    P1 --> RESP
    RESP -. usage event .-> P5[Part 5<br/>metering, cost, metrics]
    P5 -. tenants, limits, routing rules .-> P2A
```

## Interfaces between parts

These are the only connection points between parts. Code inside a part can change freely as long as
these stay the same.

```python
# Part 1 — providers/base.py
class ProviderAdapter(Protocol):
    name: str
    async def complete(self, req: UnifiedRequest, deadline: float) -> UnifiedResponse: ...
    def stream(self, req: UnifiedRequest, deadline: float) -> AsyncIterator[UnifiedChunk]: ...

# Part 2 — ratelimit/base.py, resilience/base.py
class RateLimiter(Protocol):
    async def acquire(self, tenant: Tenant, est_tokens: int) -> Decision: ...   # allowed / retry_after
    async def reconcile(self, tenant: Tenant, est_tokens: int, actual_tokens: int) -> None: ...

class ResilientCaller(Protocol):
    def stream(self, chain: list[Target], req: UnifiedRequest) -> AsyncIterator[UnifiedChunk]: ...

# Part 3 — cache/base.py
class SemanticCache(Protocol):
    async def lookup(self, tenant: Tenant, req: UnifiedRequest) -> CacheResult: ...  # hit/miss + embedding
    async def store(self, tenant: Tenant, req: UnifiedRequest, resp: UnifiedResponse,
                    embedding: Vector | None) -> None: ...

# Part 4 — router/base.py
class Router(Protocol):
    def route(self, tenant: Tenant, req: UnifiedRequest, embedding: Vector | None) -> RouteDecision: ...
    # RouteDecision = tier + ordered fallback chain of Targets

# Part 5 — metering/base.py, config/base.py
class UsageSink(Protocol):
    async def emit(self, event: UsageEvent) -> None: ...      # fire-and-forget
class ConfigStore(Protocol):
    def tenant_by_key_hash(self, key_hash: bytes) -> Tenant | None: ...
    def routing_rules(self, tenant_id: UUID) -> RoutingRules: ...
```

The shared types (`UnifiedRequest`, `UnifiedChunk`, `Tenant`, `UsageEvent`, …) live in
`gateway/app/schemas/` and belong to Part 1.

---

## Part 1 — Core Gateway & Providers

**Responsibility:** the HTTP server and everything needed to talk to LLM providers.

**Scope**
- FastAPI app factory, startup/shutdown (`lifespan`), shared `httpx.AsyncClient` per provider (HTTP/2, pooled).
- Endpoints: `POST /v1/chat/completions`, `POST /v1/embeddings`, `GET /v1/models`, `/healthz`, `/readyz`.
- Shared request/response schemas (Pydantic v2), OpenAI-compatible.
- Provider adapters: `openai.py`, `anthropic.py`, `vllm.py` (and a `mock.py` that simulates latency, 429s, and outages for tests).
- SSE normalization: converts each provider's stream events into OpenAI chunk format, sends `: ping` keep-alives, ends with `data: [DONE]`.
- Cancels the upstream call when the client disconnects.

**Key files**
```text
gateway/app/main.py
gateway/app/api/chat.py, embeddings.py, health.py
gateway/app/schemas/unified.py
gateway/app/providers/base.py, openai.py, anthropic.py, vllm.py, mock.py
gateway/app/streaming/sse.py
```

**Tech:** FastAPI, Uvicorn (uvloop, httptools), Pydantic v2, httpx, orjson.

**Done when**
- The official OpenAI Python SDK works against the gateway just by changing `base_url`, both streaming and non-streaming.
- The same prompt through each of the 3 providers produces the same chunk format.
- Gateway overhead p99 < 5 ms against the mock provider.

---

## Part 2 — Traffic Control & Resilience

**Responsibility:** decide *whether* a request may run, and keep it running when a provider fails.

**Scope**
- **Auth:** API key → SHA-256 → tenant lookup (in-memory LRU with 60 s TTL, loaded from Part 5's config store).
- **Rate limiting:** token buckets for requests/min and tokens/min per tenant (and per key), in a single
  atomic Redis Lua script; reconcile estimated vs. actual tokens after the response.
  Fallback to per-pod local buckets if Redis is down.
- **Circuit breaker** per `(provider, model)`: closed → open → half-open, exponential cool-down with jitter,
  state shared across pods through Redis pub/sub.
- **Retries and fallback chains:** at most 2 attempts, exponential backoff with full jitter, respect
  `Retry-After`, only fall back before the first token has been streamed, cap retries at 10% of traffic.
- **Admission control:** priority queues (interactive / batch), adaptive concurrency limit (AIMD) per
  upstream pool, early `503 + Retry-After` when a deadline can't be met.

**Key files**
```text
gateway/app/auth/keys.py, tenant_cache.py
gateway/app/ratelimit/token_bucket.lua, redis_limiter.py, local_limiter.py
gateway/app/resilience/circuit_breaker.py, retry.py, fallback.py, admission.py
```

**Tech:** Redis (Lua scripts, pub/sub), `redis.asyncio` + hiredis, asyncio.

**Done when**
- A tenant over its limit gets `429` with a correct `Retry-After`; other tenants are unaffected.
- Chaos test: kill the primary provider mid-load → zero client errors, traffic moves to the fallback,
  then returns once the breaker closes.
- 2 gateway pods together never exceed a tenant's limit by more than ~1%.

---

## Part 3 — Semantic Cache

**Responsibility:** avoid paying for the same answer twice.

**Scope**
- **Cacheability check:** `temperature ≤ 0.3`, no tool calls, no `Cache-Control: no-store`.
- **Namespace:** hash of model tier + system prompt + tool schemas + response format + temperature bucket
  (these must match exactly; only the user's text is matched by similarity).
- **Exact cache:** canonical request → SHA-256 → in-process LRU, then Redis.
- **Embedding client:** calls the embedding service (TEI) with a timeout of 8 ms; skips the semantic cache if it's slow.
- **Vector cache:** Redis Stack HNSW index, KNN 1 filtered by tenant and namespace, hit if cosine ≥ 0.94.
- **Write-behind store** after the response, with TTL; replays cached answers as SSE for streaming clients.
- **Embedding service:** TEI or Triton with dynamic batching (≤ 2 ms wait, batch ≤ 64), `bge-small-en-v1.5`.
- Returns the embedding to the caller so **Part 4 can reuse it** without computing it again.

**Key files**
```text
gateway/app/cache/canonical.py, namespace.py, exact.py, vector.py, semantic_cache.py
gateway/app/cache/embedding_client.py
inference/embedding/  (TEI/Triton config, ONNX export script)
workers/cache_eviction.py
```

**Tech:** Redis Stack (RediSearch vectors), Hugging Face TEI, sentence-transformers / ONNX Runtime, NumPy.

**Done when**
- Semantic hits are served in ≤ 10 ms p95.
- On a labeled set of paraphrase / non-paraphrase pairs, false-hit rate < 1% at the chosen threshold.
- Tenant A can never receive Tenant B's cached answer (tested).
- Embedding service down → requests still succeed (cache skipped).

---

## Part 4 — Semantic Router

**Responsibility:** pick the cheapest model that can answer the prompt well.

**Scope**
- **Classifier:** logistic regression or small MLP on the 384-d embedding from Part 3, plus cheap features
  (prompt length, code blocks, math, number of turns, multi-step wording). Runs in-process, < 0.3 ms.
- **Tiers:** `small` (< 0.35) → vLLM 8B · `medium` (0.35–0.70) → 70B / mid-tier hosted · `frontier` (≥ 0.70) → Anthropic / OpenAI.
- **Overrides:** client-pinned model, `model: "auto:<tier>"`, per-tenant minimum tier, context-length guard.
- Builds the ordered **fallback chain** that Part 2 executes, skipping targets with an open breaker.
- **vLLM pools:** launch configs for 8B and 70B, load balancing by fewest outstanding tokens with prefix affinity.
- **Training pipeline:** script that labels prompts by "did the 8B answer match the frontier answer?",
  trains the classifier, saves a versioned model file; shadow → canary rollout.

**Key files**
```text
gateway/app/router/features.py, classifier.py, tiers.py, router.py
gateway/app/router/models/router-v1.joblib
inference/vllm/  (launch args per GPU, docker-compose service)
workers/router_training/build_dataset.py, train.py, evaluate.py
```

**Tech:** scikit-learn, joblib, NumPy, vLLM (or Ollama without a GPU).

**Done when**
- On an evaluation set, routing keeps answer quality within the agreed margin of all-frontier while
  sending ≥ 30% of cache misses to the 8B tier.
- Combined with Part 3, simulated cost reduction ≥ 40% (measured by Part 5).
- Routing adds < 0.5 ms p99.

---

## Part 5 — Control Plane, Metering & Observability

**Responsibility:** configuration, accounting, and proof that the system meets its targets.

**Scope**
- **PostgreSQL schema + Alembic migrations:** tenants, API keys, rate policies, provider models & prices,
  routing rules, usage events (partitioned by day), hourly rollups.
- **Admin API** (separate FastAPI app): CRUD for tenants, keys, policies, routing rules, cache settings;
  purge a tenant's cache namespace.
- **Config distribution:** gateway pods load a snapshot at start, then get updates through Redis pub/sub.
- **Metering:** gateway `XADD`s usage events to Redis Streams; a worker reads them in batches and `COPY`s
  them into Postgres, idempotent on `request_id`. Records both actual and **counterfactual** (all-frontier) cost.
- **Observability:** Prometheus metrics, OpenTelemetry traces, Grafana dashboards (SLO, cost savings,
  providers, compute), alert rules.
- **Load testing & deployment:** k6/Locust scenarios, Docker Compose for local, Helm charts + KEDA
  autoscalers for Kubernetes.

**Key files**
```text
control_plane/app/main.py, routers/tenants.py, keys.py, policies.py
control_plane/migrations/
gateway/app/metering/stream_sink.py
gateway/app/config/snapshot.py
gateway/app/telemetry/metrics.py, tracing.py
workers/metering_consumer.py
observability/grafana/*.json, prometheus/alerts.yml
loadtest/k6/*.js
deploy/docker-compose.yml, deploy/helm/, deploy/keda/
```

**Tech:** PostgreSQL, SQLAlchemy 2.0 + asyncpg, Alembic, Redis Streams, prometheus-client,
OpenTelemetry, Grafana, k6, Docker Compose, Helm, KEDA.

**Done when**
- A new tenant and key created through the admin API work on the gateway within 1 s, without a restart.
- Usage rows in Postgres match the number of requests sent (no loss, no duplicates).
- The Grafana cost panel shows the real savings %.
- Load test reaches 2,500+ RPS with p99 overhead < 15 ms.

---

## Build order

```mermaid
flowchart LR
    P1[Part 1<br/>Core gateway] --> P2[Part 2<br/>Traffic control]
    P2 --> P3[Part 3<br/>Semantic cache]
    P3 --> P4[Part 4<br/>Router]
    P1 -.-> P5a[Part 5a<br/>metrics + compose<br/>start early]
    P4 --> P5b[Part 5b<br/>admin API, metering,<br/>load tests]
```

1. **Part 1** first: everything else plugs into it. Add Prometheus metrics and Docker Compose (the start of Part 5) right away so you can measure from day one.
2. **Part 2** next. Until the admin API exists, load tenants and limits from a seed YAML file behind the `ConfigStore` interface.
3. **Part 3**, then **Part 4**: the router depends on the embedding the cache computes.
4. **Finish Part 5**: admin API, metering worker, cost dashboard, and the load tests that produce your resume numbers.

| Part | Rough effort (one developer) |
|---|---|
| 1 — Core Gateway & Providers | 1–1.5 weeks |
| 2 — Traffic Control & Resilience | 1–1.5 weeks |
| 3 — Semantic Cache | 1.5 weeks |
| 4 — Semantic Router | 1–1.5 weeks |
| 5 — Control Plane, Metering & Observability | 1.5–2 weeks (spread across the project) |
