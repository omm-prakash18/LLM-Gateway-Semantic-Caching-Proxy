-- Control plane + usage accounting schema.
-- The gateway never touches these tables on the request path: config is snapshotted into
-- memory and refreshed via pub/sub; usage arrives asynchronously through the metering worker.

CREATE TABLE tenants (
    id               text PRIMARY KEY CHECK (id ~ '^[A-Za-z0-9_-]{1,64}$'),
    name             text NOT NULL DEFAULT '',
    priority         text NOT NULL DEFAULT 'interactive' CHECK (priority IN ('interactive', 'batch')),
    enabled          boolean NOT NULL DEFAULT true,
    rpm              integer NOT NULL DEFAULT 600 CHECK (rpm > 0),
    tpm              integer NOT NULL DEFAULT 1000000 CHECK (tpm > 0),
    burst_requests   integer CHECK (burst_requests > 0),
    burst_tokens     integer CHECK (burst_tokens > 0),
    cache_enabled    boolean NOT NULL DEFAULT true,
    cache_threshold  real CHECK (cache_threshold BETWEEN 0 AND 1),
    min_tier         text CHECK (min_tier IN ('small', 'medium', 'frontier')),
    created_at       timestamptz NOT NULL DEFAULT now(),
    updated_at       timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE api_keys (
    id          uuid PRIMARY KEY,
    tenant_id   text NOT NULL REFERENCES tenants (id) ON DELETE CASCADE,
    key_hash    text NOT NULL UNIQUE,          -- SHA-256 hex; the plaintext key is never stored
    key_prefix  text NOT NULL,                 -- first characters, to recognize a key in UIs/logs
    created_at  timestamptz NOT NULL DEFAULT now(),
    revoked_at  timestamptz
);
CREATE INDEX api_keys_tenant ON api_keys (tenant_id);

-- Small JSON documents: "routing" (tiers/thresholds) and "fallbacks" (model -> chain).
CREATE TABLE gateway_config (
    key         text PRIMARY KEY,
    value       jsonb NOT NULL,
    updated_at  timestamptz NOT NULL DEFAULT now()
);

-- One row per request. Append-only time series: a BRIN index on ts is tiny and fast for range
-- scans. At high volume, partition by day (pg_partman) and drop/archive old partitions.
CREATE TABLE usage_events (
    event_id                 text PRIMARY KEY,     -- idempotency key (gateway-generated)
    request_id               text NOT NULL,
    ts                       timestamptz NOT NULL,
    tenant_id                text NOT NULL,
    requested_model          text NOT NULL,
    served_by                text NOT NULL,
    route_tier               text,
    cache_status             text NOT NULL,
    status                   text NOT NULL,
    prompt_tokens            integer NOT NULL,
    completion_tokens        integer NOT NULL,
    cost_usd                 numeric(16, 8) NOT NULL,
    counterfactual_cost_usd  numeric(16, 8) NOT NULL,
    overhead_ms              real NOT NULL,
    total_ms                 real NOT NULL,
    attempts                 smallint NOT NULL
);
CREATE INDEX usage_events_ts_brin ON usage_events USING brin (ts);
CREATE INDEX usage_events_tenant_ts ON usage_events (tenant_id, ts);

-- Hourly rollup maintained by the metering worker (dashboards read this, not raw events).
CREATE TABLE usage_hourly (
    tenant_id                text NOT NULL,
    hour                     timestamptz NOT NULL,
    served_by                text NOT NULL,
    requests                 bigint NOT NULL,
    cache_hits               bigint NOT NULL,
    errors                   bigint NOT NULL,
    prompt_tokens            bigint NOT NULL,
    completion_tokens        bigint NOT NULL,
    cost_usd                 numeric(20, 8) NOT NULL,
    counterfactual_cost_usd  numeric(20, 8) NOT NULL,
    PRIMARY KEY (tenant_id, hour, served_by)
);
