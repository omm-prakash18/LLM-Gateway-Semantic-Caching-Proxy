// Typed clients for the gateway (/v1) and the admin API (/admin). Same origin as the page.
import { SSEParser } from "./sse";

// ------------------------------------------------------------------ gateway

export interface GatewayMeta {
  status: number;
  cache?: string;
  similarity?: number;
  target?: string;
  route?: string;
  attempts?: string;
  overheadMs?: number;
  traceId?: string;
  requestId?: string;
  pii?: string;
  remainingRequests?: number;
  remainingTokens?: number;
  latencyMs: number;
  firstTokenMs?: number;
}

export interface ChatResult {
  meta: GatewayMeta;
  text: string;
  usage?: { prompt: number; completion: number };
  finishReason?: string;
  error?: string;
}

export interface ChatOptions {
  apiKey: string;
  model: string;
  prompt: string;
  system?: string;
  stream: boolean;
  bypassCache: boolean;
  timeoutS?: number;
  signal?: AbortSignal;
  onText?: (text: string) => void;
}

export const NO_GATEWAY =
  "No gateway is connected to this site, so the request had nowhere to go. Run the local stack (localhost:8080) or connect a gateway to this deployment.";

const num = (v: string | null) => (v === null || v === "" ? undefined : Number(v));

function metaFrom(res: Response, started: number): GatewayMeta {
  const h = res.headers;
  return {
    status: res.status,
    cache: h.get("x-gateway-cache") ?? undefined,
    similarity: num(h.get("x-gateway-cache-similarity")),
    target: h.get("x-gateway-target") ?? undefined,
    route: h.get("x-gateway-route") ?? undefined,
    attempts: h.get("x-gateway-attempts") ?? undefined,
    overheadMs: num(h.get("x-gateway-overhead-ms")),
    traceId: h.get("x-trace-id") ?? undefined,
    requestId: h.get("x-request-id") ?? undefined,
    pii: h.get("x-gateway-pii") ?? undefined,
    remainingRequests: num(h.get("x-ratelimit-remaining-requests")),
    remainingTokens: num(h.get("x-ratelimit-remaining-tokens")),
    latencyMs: performance.now() - started,
  };
}

export async function chat(opts: ChatOptions): Promise<ChatResult> {
  const headers: Record<string, string> = {
    "content-type": "application/json",
    authorization: `Bearer ${opts.apiKey}`,
  };
  if (opts.bypassCache) headers["cache-control"] = "no-store";
  if (opts.timeoutS) headers["x-request-timeout"] = String(opts.timeoutS);
  const messages = [
    ...(opts.system ? [{ role: "system", content: opts.system }] : []),
    { role: "user", content: opts.prompt },
  ];
  const body = {
    model: opts.model,
    messages,
    stream: opts.stream,
    ...(opts.stream ? { stream_options: { include_usage: true } } : {}),
  };

  const started = performance.now();
  const res = await fetch("/v1/chat/completions", {
    method: "POST",
    headers,
    body: JSON.stringify(body),
    signal: opts.signal,
  });
  const meta = metaFrom(res, started);

  if (!res.ok) {
    meta.latencyMs = performance.now() - started;
    // A gateway always answers in JSON. Anything else (an HTML 404 from a static host such as
    // Vercel) means this site has no gateway behind /v1.
    if (!(res.headers.get("content-type") ?? "").includes("application/json")) {
      return { meta, text: "", error: NO_GATEWAY };
    }
    const err = await res.json().catch(() => ({}));
    return { meta, text: "", error: err?.error?.message ?? `HTTP ${res.status}` };
  }

  if (!opts.stream) {
    const data = await res.json();
    meta.latencyMs = performance.now() - started;
    meta.firstTokenMs = meta.latencyMs;
    const text = data.choices?.[0]?.message?.content ?? "";
    opts.onText?.(text);
    return {
      meta,
      text,
      finishReason: data.choices?.[0]?.finish_reason,
      usage: data.usage && { prompt: data.usage.prompt_tokens, completion: data.usage.completion_tokens },
    };
  }

  const result: ChatResult = { meta, text: "" };
  const reader = res.body!.getReader();
  const decoder = new TextDecoder();
  const parser = new SSEParser();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    for (const ev of parser.push(decoder.decode(value, { stream: true }))) {
      if (ev.kind === "delta") {
        if (meta.firstTokenMs === undefined) meta.firstTokenMs = performance.now() - started;
        result.text += ev.text;
        opts.onText?.(result.text);
      } else if (ev.kind === "usage") result.usage = { prompt: ev.prompt, completion: ev.completion };
      else if (ev.kind === "finish") result.finishReason = ev.reason;
      else if (ev.kind === "error") result.error = ev.message;
    }
  }
  meta.latencyMs = performance.now() - started;
  return result;
}

export interface ModelInfo {
  id: string;
  owned_by: string;
}

export async function listModels(): Promise<ModelInfo[]> {
  const res = await fetch("/v1/models");
  if (!res.ok) throw new Error(`models: HTTP ${res.status}`);
  return (await res.json()).data;
}

// ------------------------------------------------------------------ admin API

export class AdminError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

export interface Tenant {
  id: string;
  name: string;
  priority: "interactive" | "batch";
  enabled: boolean;
  rpm: number;
  tpm: number;
  cache_enabled: boolean;
  cache_threshold: number | null;
  min_tier: "small" | "medium" | "frontier" | null;
  pii_mode: "off" | "no_cache" | "redact" | null;
  created_at: string;
}

export interface ApiKeyInfo {
  id: string;
  key_prefix: string;
  created_at: string;
  revoked_at: string | null;
}

export interface UsageReport {
  requests: number;
  cache_hit_rate: number;
  cost_usd: number;
  counterfactual_cost_usd: number;
  savings_pct: number;
  by_target: {
    served_by: string;
    requests: number;
    cache_hits: number;
    errors: number;
    prompt_tokens: number;
    completion_tokens: number;
    cost_usd: number;
    counterfactual_cost_usd: number;
  }[];
}

export class AdminClient {
  constructor(private token: string) {}

  private async call<T>(method: string, path: string, body?: unknown): Promise<T> {
    const res = await fetch(`/admin${path}`, {
      method,
      headers: {
        authorization: `Bearer ${this.token}`,
        ...(body !== undefined ? { "content-type": "application/json" } : {}),
      },
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      const detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail ?? data);
      throw new AdminError(res.status, detail || `HTTP ${res.status}`);
    }
    return res.json();
  }

  tenants = () => this.call<Tenant[]>("GET", "/tenants");
  createTenant = (t: Partial<Tenant> & { id: string }) => this.call<Tenant>("POST", "/tenants", t);
  updateTenant = (id: string, patch: Partial<Tenant>) => this.call<Tenant>("PATCH", `/tenants/${encodeURIComponent(id)}`, patch);
  keys = (tenantId: string) => this.call<ApiKeyInfo[]>("GET", `/tenants/${encodeURIComponent(tenantId)}/keys`);
  createKey = (tenantId: string) =>
    this.call<{ id: string; key: string; prefix: string }>("POST", `/tenants/${encodeURIComponent(tenantId)}/keys`);
  revokeKey = (keyId: string) => this.call<{ revoked: string }>("DELETE", `/keys/${encodeURIComponent(keyId)}`);
  purgeCache = (tenantId: string) =>
    this.call<{ deleted_keys: number }>("POST", `/tenants/${encodeURIComponent(tenantId)}/cache/purge`);
  usage = (tenantId: string | null, hours: number) =>
    this.call<UsageReport>(
      "GET",
      `/usage?hours=${hours}${tenantId ? `&tenant_id=${encodeURIComponent(tenantId)}` : ""}`,
    );
}
