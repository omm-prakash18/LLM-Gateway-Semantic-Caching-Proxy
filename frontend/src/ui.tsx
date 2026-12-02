import type { ReactNode } from "react";

export type Tone = "neutral" | "good" | "warn" | "bad" | "accent";

export function Chip({ tone = "neutral", children }: { tone?: Tone; children: ReactNode }) {
  return <span className={`chip ${tone}`}>{children}</span>;
}

export function cacheTone(cache: string): Tone {
  if (cache.startsWith("hit")) return "good";
  if (cache.startsWith("skip") || cache === "bypass") return "warn";
  return "neutral";
}

export const fmtMs = (ms: number) => (ms < 10 ? `${ms.toFixed(2)} ms` : ms < 1000 ? `${ms.toFixed(0)} ms` : `${(ms / 1000).toFixed(2)} s`);
export const fmtUsd = (v: number) => (v < 0.01 ? `$${v.toFixed(5)}` : `$${v.toFixed(2)}`);

export function AdminTokenBar({ token, onToken, error }: { token: string; onToken: (t: string) => void; error?: string }) {
  return (
    <div className="panel token-bar">
      <label className="field inline">
        <span>Admin token</span>
        <input id="admin-token" type="password" className="mono" value={token} onChange={(e) => onToken(e.target.value.trim())} />
      </label>
      <small className={error ? "error-text" : "muted"}>
        {error ?? "Sent as a bearer token to the admin API. Docker dev default: dev-admin-token."}
      </small>
    </div>
  );
}
