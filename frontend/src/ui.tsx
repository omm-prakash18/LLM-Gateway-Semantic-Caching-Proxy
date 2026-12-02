import type { CSSProperties, ReactNode } from "react";

/** Text that rises in word by word. Screen readers get the plain text once. */
export function AnimatedText({ text, className, delay = 0 }: { text: string; className?: string; delay?: number }) {
  const words = text.split(" ");
  return (
    <span className={className ? `anim-text ${className}` : "anim-text"}>
      <span className="sr-only">{text}</span>
      <span aria-hidden="true">
        {words.map((w, i) => (
          <span key={i} className="anim-word" style={{ "--i": i + delay } as CSSProperties}>
            {w}
            {i < words.length - 1 ? " " : ""}
          </span>
        ))}
      </span>
    </span>
  );
}

/** The heading block every view starts with: eyebrow, animated title, one-line description. */
export function PageHeader({ eyebrow, title, description, aside }: {
  eyebrow: string; title: string; description: string; aside?: ReactNode;
}) {
  return (
    <header className="page-header">
      <div className="page-header-text">
        <p className="eyebrow fade-up">{eyebrow}</p>
        <h1 className="page-title"><AnimatedText text={title} /></h1>
        <p className="page-desc fade-up" style={{ "--d": "220ms" } as CSSProperties}>{description}</p>
      </div>
      {aside && <div className="page-header-aside fade-up">{aside}</div>}
    </header>
  );
}

/** A titled group inside a panel, numbered so a long form reads as steps. */
export function FormSection({ step, title, children }: { step: number; title: string; children: ReactNode }) {
  return (
    <fieldset className="form-section">
      <legend className="section-title"><span className="section-step">{step}</span>{title}</legend>
      <div className="section-body">{children}</div>
    </fieldset>
  );
}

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
    <div className={error ? "panel token-bar has-error" : "panel token-bar"}>
      <span className="token-icon" aria-hidden="true">
        <svg width="16" height="16" viewBox="0 0 16 16" fill="none"><rect x="3" y="7" width="10" height="7" rx="1.5" stroke="currentColor" strokeWidth="1.5" /><path d="M5.5 7V5a2.5 2.5 0 0 1 5 0v2" stroke="currentColor" strokeWidth="1.5" /></svg>
      </span>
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
