# System Architecture — High-Throughput LLM Gateway & Semantic Caching Proxy

> An enterprise gateway that sits between application microservices and LLM providers
> (OpenAI, Anthropic, self-hosted vLLM). It cuts redundant spend with semantic caching,
> routes each query to the cheapest model that can answer it, and keeps traffic flowing
> through provider outages and rate limits.

| | |
|---|---|
| **Status** | Design v1.0 |
| **Backend** | FastAPI (async, uvloop) · Go (optional hot-path rewrite) · Redis Stack · PostgreSQL · Prometheus |
| **AI** | vLLM · embedding models (bge-small / e5-small) · Redis Vector Search (HNSW, cosine) · lightweight query classifier |
| **Targets** | ≥ 2,500 RPS per region · p99 gateway overhead < 15 ms · cache hit served in ≤ 10 ms · ≥ 40% token-cost reduction |

---

## Table of contents

1. [Goals and non-goals](#1-goals-and-non-goals)
2. [High-level architecture](#2-high-level-architecture)
3. [Request lifecycle](#3-request-lifecycle)
4. [Latency budget](#4-latency-budget)
5. [Component design](#5-component-design)
6. [Scaling for compute-intensive workloads](#6-scaling-for-compute-intensive-workloads)
7. [Capacity planning](#7-capacity-planning)
8. [Cost model](#8-cost-model)
9. [Data model](#9-data-model)
10. [Resilience and failure modes](#10-resilience-and-failure-modes)
11. [Security and multi-tenancy](#11-security-and-multi-tenancy)
12. [Observability](#12-observability)
13. [Deployment topology](#13-deployment-topology)
14. [Key design decisions](#14-key-design-decisions)
15. [Repository layout](#15-repository-layout)
16. [Roadmap](#16-roadmap)

---

## 1. Goals and non-goals

### Goals

| # | Goal | Measured by |
|---|------|-------------|
| G1 | **Throughput:** sustain ≥ 2,500 RPS per region, scale linearly by adding pods/nodes | `gateway_requests_total` rate under load test (k6/Locust) |
| G2 | **Low overhead:** p99 added latency < 15 ms on a cache miss (excluding provider time) | `gateway_overhead_seconds` histogram |
| G3 | **Fast cache hits:** semantic cache hits returned in ≤ 10 ms p95 | `cache_hit_latency_seconds` |
| G4 | **Cost:** ≥ 40% reduction in token spend vs. "send everything to the frontier model" | `cost_usd_total{path="baseline"}` vs. `{path="actual"}` |
| G5 | **Availability:** 99.95% gateway availability; no single provider outage causes client errors | Error-rate SLO, circuit-breaker fallback count |
| G6 | **Fairness:** one tenant cannot starve others (per-tenant RPM + TPM limits) | 429s by tenant, p99 latency by tenant |
| G7 | **Drop-in:** OpenAI-compatible API (`/v1/chat/completions`, `/v1/embeddings`) so clients only change a base URL | Integration tests against official SDKs |

### Non-goals (v1)

- Training or fine-tuning models (the gateway only *serves* and *routes*).
- Prompt management UI / prompt versioning (control-plane API only).
- Guaranteed bit-identical responses across providers.

---

## 2. High-level architecture

The system is split into **four planes**. Separating them is the core scaling decision:
each plane is bound by a different resource (network I/O, CPU/GPU for small models, GPU memory for
LLMs, disk/memory for state), so each scales on its own signal.

| Plane | What it does | Bound by | Scales on |
|---|---|---|---|
| **Edge / I/O plane** | TLS, auth, rate limiting, routing, streaming, fallbacks | Network I/O, event-loop concurrency | Concurrent connections, CPU |
| **AI compute plane** | Query embedding, complexity classification, (optional) reranking | GPU/CPU FLOPs | Inference queue depth, GPU util |
| **Generation plane** | Self-hosted LLMs on vLLM (8B tier, optional 70B tier) | GPU memory (KV cache) & bandwidth | `num_requests_waiting`, KV-cache usage |
| **State & control plane** | Redis (limits, cache, vectors), Postgres (tenants, usage), config | Memory, IOPS | Shards / replicas |

```mermaid
flowchart LR
    subgraph Clients["Client microservices"]
        C1[Service A]
        C2[Service B]
        C3[Batch jobs]
    end

    subgraph Edge["Edge / I/O plane (stateless, HPA)"]
        LB[Envoy / L7 LB<br/>TLS · HTTP/2 · least-request]
        GW1[Gateway pod<br/>FastAPI + uvloop]
        GW2[Gateway pod]
        GWN[Gateway pod ...]
    end

    subgraph Compute["AI compute plane (GPU/CPU pool, KEDA)"]
        EMB[Embedding service<br/>Triton / TEI<br/>dynamic batching]
        CLS[Complexity classifier<br/>runs on the same embedding]
    end

    subgraph State["State plane"]
        RL[(Redis Cluster A<br/>rate limits · breaker state<br/>no persistence)]
        VC[(Redis Stack Cluster B<br/>exact cache + HNSW vector index)]
        PG[(PostgreSQL<br/>+ PgBouncer + replicas)]
        RS[[Redis Streams<br/>usage events]]
    end

    subgraph Gen["Generation plane"]
        V8[vLLM pool — 8B tier<br/>continuous batching]
        V70[vLLM pool — 70B tier<br/>tensor parallel]
    end

    subgraph Providers["External providers"]
        OAI[OpenAI]
        ANT[Anthropic]
    end

    subgraph Ctrl["Control plane & async workers"]
        API[Admin API<br/>tenants · keys · policies]
        MET[Metering worker]
        CW[Cache warm/evict worker]
    end

    subgraph Obs["Observability"]
        PROM[Prometheus]
        OTEL[OpenTelemetry Collector]
        GRAF[Grafana]
    end

    C1 & C2 & C3 --> LB --> GW1 & GW2 & GWN
    GW1 <--> RL
    GW1 <--> VC
    GW1 <--> EMB
    EMB --> CLS
    GW1 --> V8 & V70
    GW1 --> OAI & ANT
    GW1 -- XADD --> RS --> MET --> PG
    API --> PG
    PG -. config snapshot + pub/sub .-> GW1
    CW --> VC
    GW1 & EMB & V8 & V70 -. metrics .-> PROM --> GRAF
    GW1 -. traces .-> OTEL
```

**Hot path rule:** the request path touches only in-process memory, Redis, and the compute plane.
PostgreSQL is **never** on the synchronous path — config is snapshotted into memory, and usage is
written asynchronously through Redis Streams.

---

## 3. Request lifecycle

### 3.1 Sequence (chat completion, streaming)

```mermaid
sequenceDiagram
    autonumber
    participant App as Client service
    participant GW as Gateway pod
    participant RL as Redis A (limits)
    participant VC as Redis B (cache)
    participant EMB as Embedding svc
    participant P as Provider / vLLM
    participant RS as Redis Streams

    App->>GW: POST /v1/chat/completions (stream=true, x-api-key)
    GW->>GW: Auth: key hash → tenant (in-memory LRU, 60s TTL)
    GW->>RL: EVALSHA token_bucket(tenant, rpm, est_tokens)
    RL-->>GW: allowed / retry_after
    alt rate limited
        GW-->>App: 429 + Retry-After
    end
    GW->>GW: Normalize + check cacheability (temp, tools, nocache header)
    GW->>VC: GET exact:{tenant}:{sha256(normalized request)}
    alt exact hit
        VC-->>GW: cached response
        GW-->>App: replay as SSE (≈2–4 ms)
    else miss
        GW->>EMB: embed(last user turn + context digest)  [batched]
        EMB-->>GW: 384-d vector (+ complexity score)
        GW->>VC: FT.SEARCH KNN 1 in tenant/namespace partition
        alt cosine ≥ 0.94
            VC-->>GW: cached response
            GW-->>App: replay as SSE (≤10 ms)
        else miss
            GW->>GW: Router: score → tier (8B / frontier) + breaker-aware fallback chain
            GW->>P: upstream request (HTTP/2 pooled, deadline propagated)
            P-->>GW: provider-native stream
            GW-->>App: normalized SSE chunks (OpenAI schema)
            GW->>VC: async store (exact + vector) if cacheable
        end
    end
    GW->>RS: XADD usage event (tokens, cost, cache, route, latency)
    GW->>RL: reconcile token bucket with actual tokens
```

### 3.2 Decision pipeline

```mermaid
flowchart TD
    A[Request] --> B{Authenticated?}
    B -- no --> X1[401]
    B -- yes --> C{Token bucket allows?}
    C -- no --> X2[429 Retry-After]
    C -- yes --> D{Cacheable?<br/>temp ≤ 0.3, no tool calls,<br/>no Cache-Control: no-store}
    D -- no --> R
    D -- yes --> E{Exact hash hit?}
    E -- yes --> H[Serve from cache]
    E -- no --> F[Embed query]
    F --> G{KNN cosine ≥ 0.94<br/>in tenant namespace?}
    G -- yes --> H
    G -- no --> R[Semantic router]
    R --> S{Complexity score}
    S -- simple --> T1[8B tier: local vLLM]
    S -- complex --> T2[Frontier tier: OpenAI / Anthropic / 70B]
    T1 & T2 --> CB{Circuit closed?}
    CB -- open --> FB[Next provider in fallback chain]
    CB -- closed --> U[Upstream call + SSE normalization]
    FB --> U
    U --> W[Write-behind: cache + usage event]
```

---

## 4. Latency budget

Budget for **gateway overhead** (everything except time spent inside the upstream model).

| Step | p50 | p99 budget | How it stays fast |
|---|---:|---:|---|
| L7 LB + TLS (keep-alive, HTTP/2) | 0.3 ms | 1.0 ms | Connection reuse; TLS terminated once at Envoy |
| Parse + auth (in-memory key cache) | 0.1 ms | 0.3 ms | `orjson`, SHA-256 key hash, LRU |
| Rate limit (1 Redis round trip, Lua) | 0.4 ms | 1.5 ms | Single `EVALSHA`, same-AZ Redis, pipelined |
| Exact-match cache lookup | 0.3 ms | 1.0 ms | In-process L1 LRU → Redis L2 |
| Query embedding (batched) | 3.0 ms | 5.0 ms | Small model, 2 ms max batch wait, GPU/ONNX |
| Vector KNN (HNSW, per-tenant partition) | 1.0 ms | 2.5 ms | `EF_RUNTIME` tuned, 384-d float32/float16 |
| Complexity classification | 0.1 ms | 0.3 ms | Head on top of the *same* embedding — no second model call |
| Routing + breaker check | <0.1 ms | 0.2 ms | In-process state, Redis pub/sub sync |
| **Total (cache miss)** | **≈ 5.3 ms** | **< 12 ms** | 3 ms headroom under the 15 ms target |
| **Total (semantic hit, served)** | **≈ 6 ms** | **≤ 10 ms** | Replay from cache, no upstream call |

Rules that protect the budget:

- **Every step has a timeout.** Embedding > 8 ms or KNN > 5 ms → skip the semantic cache for that request
  (fail-open to the router). The cache is an optimization, never a dependency.
- **Deadlines propagate.** A client `x-request-timeout` becomes an upstream deadline minus elapsed time.
- **Write-behind everything.** Cache writes, usage events, and bucket reconciliation run after the
  response starts streaming.

---

## 5. Component design

### 5.1 Gateway service (edge / I/O plane)

- **Runtime:** FastAPI on Uvicorn with `uvloop` + `httptools`, `orjson` responses, one worker per vCPU.
  Each pod is stateless; everything shared lives in Redis.
- **Upstream clients:** one `httpx.AsyncClient` per provider with HTTP/2, keep-alive pools sized to
  the provider's concurrency limit, and per-request deadlines.
- **Why FastAPI first, Go later:** the hot path is dominated by network waits, which asyncio handles well.
  If profiling shows the event loop saturating (JSON parse, SSE re-framing at very high RPS),
  the data plane can be rewritten in Go behind the same API contract while the control plane stays in Python.
- **Endpoints:** `POST /v1/chat/completions`, `POST /v1/embeddings`, `GET /v1/models`, `GET /healthz`,
  `GET /readyz`, `GET /metrics`.

### 5.2 Token-bucket rate limiting (per tenant)

Two buckets per tenant, both enforced atomically in one Lua script:

| Bucket | Capacity | Refill | Charge |
|---|---|---|---|
| **RPM** | `burst_requests` | `rpm / 60` per second | 1 per request |
| **TPM** | `burst_tokens` | `tpm / 60` per second | *estimated* prompt + `max_tokens`, reconciled after completion |

```lua
-- KEYS[1] = rl:{tenant}:rpm   KEYS[2] = rl:{tenant}:tpm
-- ARGV = now_ms, rpm_rate, rpm_cap, tpm_rate, tpm_cap, est_tokens
local function take(key, rate, cap, cost, now)
  local b = redis.call('HMGET', key, 'tokens', 'ts')
  local tokens = tonumber(b[1]) or cap
  local ts = tonumber(b[2]) or now
  tokens = math.min(cap, tokens + (now - ts) / 1000 * rate)
  if tokens < cost then return {0, math.ceil((cost - tokens) / rate * 1000)} end
  redis.call('HSET', key, 'tokens', tokens - cost, 'ts', now)
  redis.call('PEXPIRE', key, math.ceil(cap / rate * 1000) + 1000)
  return {1, 0}
end
-- check both before charging either (all-or-nothing), then charge
```

- The `{tenant}` hash tag keeps both keys on the same Redis Cluster slot, so the script stays atomic.
- **Reconciliation:** after the response, the gateway credits or debits the difference between estimated
  and actual tokens, so long `max_tokens` values don't permanently over-charge.
- **Hierarchy:** limits can be set per tenant, per API key, and per model tier; the strictest wins.
- **Local pre-check:** for very hot tenants, each pod holds a small local lease of tokens (e.g. 5% of
  the bucket) and refreshes it from Redis, trading a little precision for fewer round trips.
- **Fail mode:** if Redis A is unreachable, fall back to a conservative **per-pod** local bucket
  (`limit / pod_count`) rather than failing open or closed.

### 5.3 Semantic cache

Two layers, checked in order of cost:

1. **Exact cache** — key `exact:{tenant}:{ns}:{sha256(canonical_request)}`. Canonicalization sorts JSON
   keys, strips whitespace, and drops non-semantic fields (`user`, `stream`). In-process L1 LRU (~10k
   entries) in front of Redis L2.
2. **Semantic cache** — Redis Stack vector index (HNSW, `DISTANCE_METRIC COSINE`).

**Namespace (`ns`)** = hash of everything that must match *exactly* for a cached answer to be valid:
requested model, system prompt, **all earlier turns of the conversation**, tool/function schemas,
tool choice, response format, stop sequences, temperature bucket. Only the *final user message* is
matched by similarity. This prevents serving an answer generated under a different system prompt or
a different conversation ("and what about Rome?" means different things after different histories).

**What gets embedded:** only the final user message (normalized whitespace). Embedding inputs stay
short and bounded regardless of how long the conversation is, which keeps embedding cost flat.

```text
FT.CREATE idx:semcache ON HASH PREFIX 1 sc:
  SCHEMA tenant TAG ns TAG created NUMERIC
         vec VECTOR HNSW 10 TYPE FLOAT32 DIM 384 DISTANCE_METRIC COSINE M 16 EF_CONSTRUCTION 200

FT.SEARCH idx:semcache "(@tenant:{t_123} @ns:{9f2c})=>[KNN 1 @vec $q EF_RUNTIME 64 AS dist]"
  PARAMS 2 q <blob> RETURN 2 dist resp_key DIALECT 2
```

| Policy | Value | Reason |
|---|---|---|
| Similarity threshold | cosine ≥ **0.94** (distance ≤ 0.06), tunable per tenant | Balances hit rate against wrong answers; tuned offline on labeled paraphrase pairs |
| Cacheable requests | `temperature ≤ 0.3`, no tool calls in the response, no `Cache-Control: no-store` | Creative / agentic outputs shouldn't be reused |
| TTL | 24 h default, per-tenant override | Freshness |
| Eviction | Redis `maxmemory-policy volatile-lfu` + nightly worker removes low-hit entries | Keeps the index within the memory budget |
| Isolation | `tenant` TAG filter is mandatory on every query | No cross-tenant leakage |
| Replay | Cached responses are re-chunked into SSE so streaming clients see the same wire format | Transparent to clients |

**Quality guardrails:** a sample of semantic hits (e.g. 1%) is shadow-sent to the real model and scored
by an LLM judge / embedding similarity of answers. If the false-hit rate for a tenant rises above a target,
its threshold is raised automatically.

### 5.4 Semantic router

- **Model:** a small classification head (logistic regression or a 2-layer MLP) that takes the
  **same 384-d embedding** produced for the cache, plus cheap features (prompt length, presence of code,
  math, multi-step instructions, number of turns). Inference is in-process, < 0.3 ms.
- **Output:** a complexity score in [0, 1] mapped to tiers:

| Tier | Score | Targets (in fallback order) | Typical traffic |
|---|---|---|---|
| `small` | < 0.35 | local vLLM 8B → hosted small model | Classification, extraction, short Q&A, rewrite |
| `medium` | 0.35–0.70 | local vLLM 70B → mid-tier hosted model | Summaries, moderate reasoning |
| `frontier` | ≥ 0.70 | Anthropic / OpenAI frontier → other frontier | Multi-step reasoning, code, long context |

- **Overrides:** clients can pin a model (`model: "gpt-x"`) or a tier (`model: "auto:frontier"`);
  tenants can set a minimum tier per route.
- **Training loop:** usage events record the route and (sampled) quality scores. A weekly job retrains the
  head on prompts labeled by "did the small model's answer match the frontier answer?". The model is
  versioned and rolled out by shadow → canary → full.
- **Context-length guard:** requests whose prompt exceeds a tier's context window skip that tier.

### 5.5 Provider adapters and SSE normalization

Every provider sits behind an adapter interface:

```python
class ProviderAdapter(Protocol):
    name: str
    async def complete(self, req: UnifiedRequest, deadline: float) -> UnifiedResponse: ...
    def stream(self, req: UnifiedRequest, deadline: float) -> AsyncIterator[UnifiedChunk]: ...
    def count_tokens(self, req: UnifiedRequest) -> int: ...
    def price(self, usage: Usage) -> Decimal: ...
```

The gateway always emits the **OpenAI chat-completions chunk format** to clients:

| Concept | OpenAI upstream | Anthropic upstream | vLLM (OpenAI-compatible) | Emitted to client |
|---|---|---|---|---|
| Start | first chunk with `role` | `message_start` | first chunk | `{"choices":[{"delta":{"role":"assistant"}}]}` |
| Text delta | `delta.content` | `content_block_delta` (`text_delta`) | `delta.content` | `delta.content` |
| Tool call delta | `delta.tool_calls` | `content_block_delta` (`input_json_delta`) | `delta.tool_calls` | `delta.tool_calls` |
| Stop reason | `finish_reason` | `message_delta.stop_reason` | `finish_reason` | `finish_reason` (`stop`/`length`/`tool_calls`) |
| Usage | final chunk (`stream_options`) | `message_delta.usage` | final chunk | final chunk `usage` |
| Keep-alive | — | `ping` | — | SSE comment `: ping` |
| End | `data: [DONE]` | `message_stop` | `data: [DONE]` | `data: [DONE]` |

- **Mid-stream failure:** if the upstream fails *before* the first token, the gateway transparently falls
  back. After the first token it cannot retry without duplicating output, so it emits a terminal
  error event and closes the stream.
- **Backpressure:** chunks are forwarded as they arrive; if the client reads slowly, the gateway's
  bounded buffer fills and the upstream read pauses (no unbounded memory growth).
- **Client disconnect:** cancels the upstream request immediately so no tokens are wasted.

### 5.6 Circuit breaking and fallback

One breaker per `(provider, model)` pair.

```mermaid
stateDiagram-v2
    [*] --> Closed
    Closed --> Open: error rate ≥ 50% over ≥ 20 reqs in 30 s<br/>or 5 consecutive timeouts / 429s
    Open --> HalfOpen: cool-down elapsed<br/>(exponential: 5s → 10s → 20s … max 5 min, ± jitter)
    HalfOpen --> Closed: 3 probe requests succeed
    HalfOpen --> Open: any probe fails (cool-down doubles)
```

- **Retries:** at most 2 attempts per request across the chain, exponential backoff with full jitter
  (`sleep = random(0, base * 2^attempt)`), only on retryable errors (connect errors, 429, 5xx, timeouts).
  `Retry-After` from the provider is respected.
- **Fallback chain:** defined per tier, e.g. `frontier: [anthropic/sonnet, openai/gpt, vllm/70b]`.
  An open breaker skips its target immediately (no wasted timeout).
- **Shared state:** breaker transitions are published on Redis pub/sub so all pods converge within
  ~100 ms; each pod also keeps its own local view, so the breaker keeps working if Redis is degraded.
- **Retry budget:** retries are capped at 10% of total traffic per provider to avoid retry storms
  amplifying an outage.

### 5.7 Usage metering and cost accounting

- The gateway does `XADD usage-events` (≈ 0.2 ms, fire-and-forget) with tenant, key, route, provider,
  model, prompt/completion tokens, cache status (`exact`/`semantic`/`miss`), latency, cost, and
  **counterfactual cost** (what the request would have cost on the default frontier model).
- **Metering workers** read with consumer groups (`XREADGROUP`), batch 500–1000 events, and
  `COPY` them into Postgres. At-least-once delivery + an idempotency key (`request_id`) prevent double counting.
- Counterfactual cost is what makes the **cost-reduction KPI** measurable rather than estimated.

### 5.8 Control plane

- Admin API (FastAPI) for tenants, API keys (stored as SHA-256 hashes), rate-limit policies, routing
  rules, fallback chains, model pricing, and cache settings.
- Gateway pods load a **config snapshot** at start, then subscribe to `config-updates` on Redis pub/sub
  and refresh changed entries; a 60 s periodic full reload covers missed messages.

---

## 6. Scaling for compute-intensive workloads

The gateway itself is cheap. What gets expensive at scale is **compute**: embedding every request,
running self-hosted LLMs, and searching a growing vector index. The design keeps compute off the
I/O plane and gives each compute workload its own pool, batching strategy, and autoscaling signal.

### 6.1 Principle: never do heavy compute on the event loop

| Anti-pattern | Why it breaks | What we do instead |
|---|---|---|
| Running the embedding model inside the FastAPI process | A 3 ms forward pass blocks the event loop and every concurrent request on it; Python GIL limits parallelism | Separate embedding service over gRPC; gateway only awaits |
| One request = one GPU forward pass | GPU sits mostly idle; throughput collapses | **Dynamic batching** (Triton / TEI): collect requests for ≤ 2 ms or up to 64 items, run one batch |
| Scaling the gateway on GPU metrics, or GPUs on RPS | Wrong signal → over- or under-provisioning | Each plane autoscales on its own saturation signal (§ 6.5) |
| Tokenizing large prompts in the gateway | CPU-heavy on long contexts | Cheap estimate (`len(bytes)/4`) for admission; exact counts come back in provider usage |

### 6.2 Embedding service (AI compute plane)

- **Model:** `bge-small-en-v1.5` / `e5-small-v2` (384-d, ~33M params). Exported to ONNX/TensorRT,
  FP16 on GPU, INT8 on CPU.
- **Serving:** NVIDIA Triton or Hugging Face TEI with dynamic batching:
  `max_batch_size=64`, `max_queue_delay=2ms`, 2 model instances per GPU to overlap copy and compute.
- **Hardware tiers:**
  - GPU pool (L4 / T4 / A10G): the default for production volume.
  - CPU pool (ONNX Runtime, INT8, AVX-512): overflow and fallback. Slower per item but always available.
- **Truncation:** inputs capped at 256 tokens (last user turn + digest), which bounds the cost per item
  regardless of how big the client's prompt is.
- **Fail-open:** if the embedding queue is past its latency SLO, the gateway skips semantic cache and
  routes by heuristics. Correctness is unaffected; only cost savings drop for that window.

### 6.3 Generation plane (self-hosted vLLM)

- **Separate pools per model** (8B pool, 70B pool), each a Kubernetes Deployment behind its own service.
  Never mix models on one pool; they have different memory profiles and autoscaling needs.
- **vLLM features used:**
  - Continuous batching + PagedAttention — high GPU utilization with many concurrent streams.
  - **Automatic prefix caching** — shared system prompts are computed once and reused across requests.
  - Tensor parallelism for 70B (`--tensor-parallel-size 4` on 4×A100/H100, or 2× on H100 with FP8).
  - FP8 / AWQ quantization for the 8B tier to fit more KV cache per GPU.
  - `--max-num-seqs` and `--max-num-batched-tokens` tuned per GPU type from load tests.
- **Load balancing into vLLM:** not round-robin. The gateway picks the replica with the
  **fewest outstanding tokens** (prompt + expected completion) from scraped vLLM metrics, and prefers
  **prefix affinity** (consistent hash on the system-prompt hash) so prefix-cache hits stay high.
- **Optional at large scale:** disaggregated prefill/decode (separate prefill and decode workers) for
  long-prompt workloads, so prefills don't stall decode-heavy streams.
- **Cost controls:** 8B tier runs on spot/preemptible GPUs with an on-demand floor; the frontier tier
  falls back to hosted APIs when GPU capacity is exhausted, so a spot reclaim costs money, not uptime.

### 6.4 Admission control and backpressure

Compute is finite; the system must degrade gracefully instead of queueing forever.

```mermaid
flowchart LR
    R[Request] --> PQ{Priority class<br/>from API key}
    PQ -- interactive --> Q1[Queue: interactive<br/>max wait 2 s]
    PQ -- batch --> Q2[Queue: batch<br/>max wait 60 s]
    Q1 & Q2 --> CL{Concurrency limiter<br/>per upstream pool<br/>adaptive AIMD}
    CL -- capacity --> UP[Upstream]
    CL -- queue past deadline --> SHED[503 + Retry-After<br/>or spill to hosted provider]
```

- **Adaptive concurrency (AIMD):** each upstream pool has a concurrency limit that increases additively
  while latency is healthy and halves when p95 latency or errors spike, instead of a fixed number.
- **Priority classes:** interactive traffic always goes before batch traffic. Batch jobs absorb idle
  capacity overnight.
- **Spillover:** when self-hosted GPU queues are full, `small`/`medium` tier requests can spill to a
  hosted model. This costs more but keeps latency in SLO.
- **Load shedding:** requests whose deadline can no longer be met are rejected early with `503` and
  `Retry-After` rather than consuming GPU time for an answer nobody will read.

### 6.5 Autoscaling signals per plane

| Workload | Scaler | Scale-out signal | Scale-in guard |
|---|---|---|---|
| Gateway pods | HPA | CPU > 60% **or** in-flight requests per pod > 400 | 5 min stabilization |
| Embedding (GPU) | KEDA | Triton queue time p95 > 2 ms or GPU util > 70% | Keep ≥ 2 replicas across AZs |
| Embedding (CPU overflow) | HPA | CPU > 70% | Scale to 1 |
| vLLM 8B | KEDA (Prometheus) | `vllm:num_requests_waiting` > 5 per replica or KV-cache usage > 85% | 10 min (model load is slow) |
| vLLM 70B | KEDA | same, stricter thresholds | Scheduled floors for business hours |
| Metering workers | KEDA (Redis Streams) | Consumer-group lag > 10k events | Scale to 1 |
| GPU nodes | Cluster Autoscaler / Karpenter | Pending GPU pods | Node TTL after empty |

**Cold-start mitigation for GPU pools:** model weights are pre-pulled onto node-local NVMe
(or a shared read-only volume), container images are pre-cached on GPU nodes, and a small pool of warm
standby replicas is kept during business hours. vLLM pods only become `Ready` after a warm-up request.

### 6.6 State-plane scaling

| Store | Scaling approach |
|---|---|
| **Redis A** (rate limits, breaker state) | Redis Cluster, 3+ shards, no persistence (state is rebuildable), sized for ops/sec rather than memory. Keys hash-tagged by tenant. |
| **Redis B** (exact + vector cache) | Redis Stack cluster, memory-sized (§ 7.3). Large tenants can get a dedicated index; HNSW `M`/`EF` tuned for recall vs. latency. Vectors stored as FLOAT16 to halve memory if recall stays within target. |
| **Redis Streams** | Separate from cache memory so cache eviction can never drop usage events; `MAXLEN ~` cap with alerting on consumer lag. |
| **PostgreSQL** | Writes are batched by workers (no hot-path writes). `usage_events` partitioned by day (`pg_partman`), aggregated into hourly rollups; old partitions moved to object storage. PgBouncer in transaction mode; read replicas for dashboards. |
| **Beyond one Redis vector cluster** | If the semantic cache outgrows Redis memory economics (~100M+ vectors), move the vector tier to a dedicated engine (Qdrant / Milvus) behind the same `SemanticCache` interface. |

### 6.7 Multi-region

- Each region runs a full, independent stack (gateway + compute + Redis). Tenants are homed to a region
  for data residency.
- Rate limits are regional with a global budget divided between regions (and periodically rebalanced),
  avoiding a cross-region round trip on every request.
- The semantic cache is regional (no cross-region replication); warming jobs can copy hot entries.

---

## 7. Capacity planning

> All numbers below are planning estimates to be replaced by load-test results.

### 7.1 Gateway pods

- A FastAPI/uvloop worker handles roughly **800–1,500 RPS** of proxy traffic when upstream calls are
  async and responses are small; streaming connections are cheap but long-lived.
- For **2,500 RPS** with 2× headroom: ~5,000 RPS capacity → **6–8 pods × 2 vCPU**, spread over 3 AZs.
- Concurrent connections: 2,500 RPS × ~4 s average stream duration ≈ **10,000 open streams**, i.e.
  ~1,500 per pod. Size file descriptors and upstream pools accordingly.

### 7.2 Embedding throughput

- Every request that misses the exact cache needs one embedding: assume ~2,300 embeddings/s at peak.
- A small 384-d model with batch 64 at ≤ 256 tokens processes several thousand items/s on one L4-class GPU.
- Plan: **2 GPU replicas** (one per AZ for HA, each able to carry the full load alone) + a CPU overflow pool.

### 7.3 Vector cache memory

```text
per entry ≈ vector (384 × 4 B = 1.5 KB) + HNSW graph (~M × 2 × 8 B ≈ 0.25 KB)
          + metadata (~0.2 KB) + cached response (~2 KB compressed)
          ≈ 4 KB

10M entries × 4 KB ≈ 40 GB  →  3 shards × 16–20 GB  (+ replicas)
FLOAT16 vectors save ~7.5 GB per 10M entries
```

### 7.4 vLLM pools

- 8B model on one L4/A10G (FP8/AWQ): typically hundreds of tokens/s per stream across dozens of concurrent
  streams; sizing is driven by **target concurrent sequences**, not RPS.
- Size from load tests: `replicas = peak_concurrent_sequences / max_stable_seqs_per_replica × 1.3`.

---

## 8. Cost model

The cost-reduction target comes from two independent levers that multiply:

```text
baseline cost                                  = 1.00   (everything → frontier model)
semantic + exact cache hit rate   h            = 0.20
share of misses routed to 8B tier r            = 0.30
relative cost of 8B tier vs frontier  c        ≈ 0.05   (self-hosted, amortized GPU)

actual cost = (1 − h) × [(1 − r) × 1.0 + r × c]
            = 0.80 × [0.70 + 0.015]
            = 0.572   →  ≈ 43% reduction
```

| Cache hit rate | Routed to 8B | Cost reduction |
|---:|---:|---:|
| 10% | 20% | ~27% |
| 20% | 30% | **~43%** |
| 30% | 40% | ~57% |

Realized savings are measured, not assumed: every usage event stores the actual cost and the
counterfactual frontier cost, and a Grafana panel shows the ratio per tenant and per day.
Cost of the gateway itself (pods, embedding GPUs, Redis) is subtracted to report **net** savings.

---

## 9. Data model

PostgreSQL (control + accounting). Redis holds only hot, rebuildable state.

```mermaid
erDiagram
    TENANT ||--o{ API_KEY : has
    TENANT ||--o{ RATE_POLICY : has
    TENANT ||--o{ ROUTING_RULE : has
    TENANT ||--o{ USAGE_EVENT : generates
    PROVIDER_MODEL ||--o{ USAGE_EVENT : serves
    PROVIDER_MODEL ||--o{ ROUTING_RULE : targets

    TENANT {
        uuid id PK
        text name
        text home_region
        float cache_threshold
        int cache_ttl_s
        bool cache_enabled
        timestamptz created_at
    }
    API_KEY {
        uuid id PK
        uuid tenant_id FK
        bytea key_hash
        text priority_class
        timestamptz revoked_at
    }
    RATE_POLICY {
        uuid id PK
        uuid tenant_id FK
        text scope
        int rpm
        int tpm
        int burst_requests
        int burst_tokens
    }
    PROVIDER_MODEL {
        text id PK
        text provider
        text tier
        int context_window
        numeric price_in_per_mtok
        numeric price_out_per_mtok
    }
    ROUTING_RULE {
        uuid id PK
        uuid tenant_id FK
        text tier
        text_array fallback_chain
        text min_tier
    }
    USAGE_EVENT {
        uuid request_id PK
        uuid tenant_id FK
        text model_id FK
        text cache_status
        text route_tier
        int prompt_tokens
        int completion_tokens
        numeric cost_usd
        numeric counterfactual_cost_usd
        int overhead_ms
        int total_ms
        timestamptz ts
    }
```

Redis key layout:

| Key / structure | Store | Purpose |
|---|---|---|
| `rl:{tenant}:rpm`, `rl:{tenant}:tpm` (hash) | Redis A | Token buckets |
| `cb:{provider}:{model}` (hash) + channel `cb-events` | Redis A | Breaker state & broadcasts |
| `exact:{tenant}:{ns}:{sha256}` (string, TTL) | Redis B | Exact-match cache |
| `sc:{tenant}:{id}` (hash with `vec`) + `idx:semcache` | Redis B | Semantic cache entries + HNSW index |
| `usage-events` (stream) | Redis Streams | Async metering |
| channel `config-updates` | Redis A | Control-plane push |

---

## 10. Resilience and failure modes

| Failure | Detection | Behavior | User impact |
|---|---|---|---|
| Provider outage / 5xx storm | Breaker error-rate threshold | Breaker opens; traffic moves to next provider in chain | Slightly different model; no errors |
| Provider 429 (their rate limit) | 429 + `Retry-After` | Back off that provider; spill to fallback | None / small latency increase |
| Embedding service slow or down | Per-call timeout (8 ms) | Skip semantic cache; heuristic routing | Lower savings, same correctness |
| Redis B (cache) down | Connection errors | Bypass cache entirely | Higher cost, same correctness |
| Redis A (limits) down | Connection errors | Per-pod local buckets (`limit / pods`) | Limits approximate |
| Postgres down | Health check | Gateway keeps serving from config snapshot; usage events buffer in Redis Streams | None on request path |
| vLLM pool saturated | Queue depth, AIMD limiter | Spill to hosted provider or shed batch traffic | Higher cost or 503 for batch |
| Gateway pod crash | Readiness probe | LB drains; in-flight streams fail and client SDKs retry | Single request retry |
| Bad router model rollout | Canary quality metric drops | Automatic rollback to previous version | Minimal (canary %) |
| Cache poisoning / bad answer cached | Shadow-evaluation false-hit rate | Raise threshold, purge namespace via admin API | Bounded by sampling window |

**Graceful shutdown:** on `SIGTERM`, pods stop accepting new requests, let active streams finish
(up to `terminationGracePeriodSeconds = 120`), then exit.

---

## 11. Security and multi-tenancy

- **AuthN:** API keys (`sk-gw-…`) stored as SHA-256 hashes; optional mTLS / JWT for service-to-service.
  Provider credentials live in a secrets manager (Vault / cloud KMS) and are never exposed to tenants.
- **Tenant isolation:** every cache key and every vector query is scoped by tenant; the `tenant` filter
  is added by the gateway, never taken from the request. Opt-in "shared cache" is only allowed for
  public, non-PII namespaces.
- **PII controls:** optional redaction pass (regex + NER) before caching; tenants can disable caching
  entirely; cached payloads encrypted at rest (Redis TLS + disk encryption).
- **Prompt logging:** off by default; when enabled, prompts are stored with per-tenant retention policies.
- **Network:** providers reached via egress gateways with allow-listed hosts; vLLM pools are internal only.
- **Abuse protection:** request size limits, max `max_tokens` per tier, and per-key limits in addition to
  per-tenant limits.

---

## 12. Observability

**Metrics (Prometheus):**

| Metric | Type | Labels |
|---|---|---|
| `gateway_requests_total` | counter | tenant, route_tier, provider, model, status, cache_status |
| `gateway_overhead_seconds` | histogram | cache_status |
| `upstream_latency_seconds` / `upstream_ttft_seconds` | histogram | provider, model |
| `cache_lookups_total` | counter | layer (`exact`/`semantic`), result |
| `cache_similarity_score` | histogram | tenant |
| `ratelimit_decisions_total` | counter | tenant, bucket, decision |
| `circuit_breaker_state` | gauge | provider, model |
| `tokens_total` | counter | tenant, model, direction |
| `cost_usd_total` | counter | tenant, path (`actual`/`counterfactual`) |
| `embedding_batch_size` / `embedding_queue_seconds` | histogram | — |
| vLLM: `num_requests_running/waiting`, `gpu_cache_usage_perc` | gauge | replica |

Tenant labels are limited to the top-N tenants plus `other` to keep metric cardinality bounded.

**Tracing:** OpenTelemetry spans for `auth`, `ratelimit`, `cache.exact`, `embed`, `cache.semantic`,
`route`, `upstream`, `stream`, with exemplars linking histogram outliers to traces.

**Dashboards and alerts:**

- *Gateway SLO:* RPS, error rate, p50/p95/p99 overhead, TTFT.
- *Cost:* actual vs. counterfactual spend, savings %, cache hit rate, routing mix.
- *Providers:* breaker states, 429s, latency per provider.
- *Compute:* embedding queue time, GPU util, vLLM waiting requests, KV-cache usage.
- Alerts on SLO burn rate (multi-window), breaker open > 5 min, stream consumer lag, cache false-hit rate.

---

## 13. Deployment topology

```mermaid
flowchart TB
    subgraph Region["Region (3 availability zones)"]
        subgraph K8s["Kubernetes cluster"]
            subgraph NP1["Node pool: general (CPU, on-demand)"]
                ENV[Envoy ingress]
                GWS[Gateway Deployment<br/>HPA 6–40 pods]
                CTRL[Admin API]
                WRK[Metering / cache workers]
                EMBC[Embedding CPU overflow]
            end
            subgraph NP2["Node pool: inference-small (L4/T4 GPU)"]
                EMBG[Embedding Triton/TEI<br/>KEDA 2–8]
            end
            subgraph NP3["Node pool: llm (A100/H100, spot + on-demand floor)"]
                V8S[vLLM 8B<br/>KEDA 2–20]
                V70S[vLLM 70B TP=4<br/>KEDA 1–6]
            end
            subgraph NP4["Node pool: observability"]
                PR[Prometheus / Thanos]
                GF[Grafana]
                OC[OTel Collector]
            end
        end
        RA[(Managed Redis A)]
        RB[(Managed Redis Stack B)]
        PGM[(Managed Postgres<br/>primary + replicas)]
    end
    NP1 --> RA & RB & PGM
```

- **GitOps:** Helm charts + Argo CD; one values file per environment.
- **Releases:** gateway uses rolling updates with surge; router/classifier models use shadow → canary;
  vLLM model upgrades use blue/green pools.
- **Local development:** `docker compose` with gateway, Redis Stack, Postgres, Prometheus, Grafana,
  a CPU embedding server, and a mock provider that simulates latency, 429s, and outages.

---

## 14. Key design decisions

| Decision | Chosen | Alternatives | Why |
|---|---|---|---|
| Gateway runtime | FastAPI + uvloop (Go-ready contract) | Go from day one, Node | Fastest to build; I/O-bound path suits asyncio; Go swap possible behind the same API |
| Where embeddings run | Separate batched inference service | In-process in gateway | Protects event loop; GPU batching gives far higher throughput per dollar |
| Router model input | Reuse the cache embedding | Separate BERT classifier | Removes a second model call (~3 ms) from the hot path |
| Vector store | Redis Stack HNSW | pgvector, Qdrant, Milvus | Same infra as rate limiting, sub-ms KNN at our scale; interface allows migration |
| Rate limit algorithm | Token bucket (RPM + TPM) in Lua | Sliding window log, GCRA | Allows bursts, O(1) memory per tenant, atomic in one round trip |
| Usage writes | Redis Streams → batched `COPY` | Direct Postgres inserts | Keeps Postgres off the hot path; absorbs spikes |
| Wire format | OpenAI-compatible | Custom schema | Drop-in for existing SDKs and tooling |
| Cache match | Namespace exact + content similarity | Similarity on full prompt | Prevents reuse across different system prompts/tools |
| vLLM load balancing | Least outstanding tokens + prefix affinity | Round robin | Better GPU utilization and prefix-cache hit rate |

---

## 15. Repository layout

```text
.
├── ARCHITECTURE.md              # this document
├── README.md
├── pyproject.toml               # one uv-managed project for all Python services
├── gateway/                     # FastAPI data plane
│   ├── main.py                  # app factory, error handlers, lifespan
│   ├── service.py               # request pipeline (order of stages)
│   ├── schemas.py               # OpenAI-compatible wire models
│   ├── api/                     # /v1/chat/completions, /v1/models, health
│   ├── auth/                    # key hashing, tenant resolution
│   ├── ratelimit/               # token bucket + Lua scripts
│   ├── cache/                   # exact + semantic cache
│   ├── router/                  # complexity classifier + tier mapping
│   ├── providers/               # openai_compat.py, anthropic.py, mock.py adapters
│   ├── streaming/               # SSE parsing, normalization, keep-alive
│   ├── resilience/              # circuit breaker, retries, AIMD limiter
│   ├── metering/                # usage events → Redis Streams
│   └── telemetry/               # Prometheus + OTel
├── tests/
├── control_plane/               # admin API + migrations (Alembic)
├── workers/                     # metering, cache eviction/warming, router retraining
├── inference/
│   ├── embedding/               # Triton/TEI config, ONNX export
│   └── vllm/                    # model configs, launch args per GPU type
├── deploy/
│   ├── docker-compose.yml       # local stack
│   ├── helm/                    # charts for every component
│   └── keda/                    # ScaledObjects
├── observability/               # Grafana dashboards, alert rules
├── loadtest/                    # k6 / Locust scenarios, mock provider
└── docs/adr/                    # architecture decision records
```

---

## 16. Roadmap

| Phase | Scope | Exit criteria |
|---|---|---|
| **1 — Core proxy** | OpenAI-compatible API, OpenAI + Anthropic + vLLM adapters, SSE normalization, Prometheus metrics | Streams work with official SDKs; overhead p99 < 5 ms on mock provider |
| **2 — Protection** | Token-bucket limits (RPM + TPM), circuit breakers, fallback chains, retry budget | Chaos test: provider outage → 0 client errors |
| **3 — Semantic cache** | Exact + vector cache, embedding service with batching, namespace scoping, TTL/eviction | Hit served ≤ 10 ms p95; false-hit rate < 1% on eval set |
| **4 — Semantic router** | Classifier head on embeddings, tier mapping, overrides, shadow evaluation | ≥ 40% simulated cost reduction at equal quality on eval set |
| **5 — Scale** | KEDA autoscaling for compute pools, AIMD admission control, Helm/Argo deploy, load tests | 2,500+ RPS sustained, p99 overhead < 15 ms |
| **6 — Enterprise** | Multi-region, PII redaction, per-tenant dashboards, Go data-plane evaluation | Regional failover drill passes |
