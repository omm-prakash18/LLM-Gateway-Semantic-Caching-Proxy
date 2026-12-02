import { createContext, useCallback, useContext, useEffect, useId, useRef, useState, type CSSProperties, type ReactNode } from "react";

// ------------------------------------------------------------------ toasts

type ToastTone = "good" | "bad" | "neutral";
interface ToastItem { id: number; text: string; tone: ToastTone }
const ToastCtx = createContext<(text: string, tone?: ToastTone) => void>(() => undefined);

/** Short confirmations ("Saved", "Copied") in the corner, announced to screen readers. */
export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<ToastItem[]>([]);
  const next = useRef(1);
  const push = useCallback((text: string, tone: ToastTone = "good") => {
    const id = next.current++;
    setItems((xs) => [...xs.slice(-2), { id, text, tone }]);
    setTimeout(() => setItems((xs) => xs.filter((x) => x.id !== id)), 3200);
  }, []);
  return (
    <ToastCtx.Provider value={push}>
      {children}
      <div className="toasts" role="status" aria-live="polite">
        {items.map((t) => (
          <div key={t.id} className={`toast ${t.tone}`}>
            <span className="toast-dot" aria-hidden="true" />
            {t.text}
          </div>
        ))}
      </div>
    </ToastCtx.Provider>
  );
}
export const useToast = () => useContext(ToastCtx);

// ------------------------------------------------------------------ hints

/** A small "?" that explains a term on hover, focus or tap. */
export function Hint({ children, label = "What is this?" }: { children: ReactNode; label?: string }) {
  const id = useId();
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (e: Event) => { if (!ref.current?.contains(e.target as Node)) setOpen(false); };
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("pointerdown", close);
    document.addEventListener("keydown", esc);
    return () => { document.removeEventListener("pointerdown", close); document.removeEventListener("keydown", esc); };
  }, [open]);
  return (
    <span className="hint" ref={ref} onMouseEnter={() => setOpen(true)} onMouseLeave={() => setOpen(false)}>
      <button type="button" className="hint-btn" aria-label={label} aria-describedby={open ? id : undefined}
              aria-expanded={open} onClick={() => setOpen((o) => !o)} onFocus={() => setOpen(true)} onBlur={() => setOpen(false)}>?</button>
      {open && <span role="tooltip" id={id} className="hint-pop">{children}</span>}
    </span>
  );
}

// ------------------------------------------------------------------ buttons with feedback

/** Copies text and shows "Copied" on the button itself. */
export function CopyButton({ text, label = "Copy", className = "ghost small-btn" }: { text: string; label?: string; className?: string }) {
  const [state, setState] = useState<"idle" | "done" | "fail">("idle");
  const toast = useToast();
  return (
    <button type="button" className={className} onClick={async () => {
      try {
        await navigator.clipboard.writeText(text);
        setState("done");
        toast("Copied to the clipboard");
      } catch {
        setState("fail");
        toast("The browser blocked clipboard access. Select the text and copy it instead.", "bad");
      }
      setTimeout(() => setState("idle"), 1600);
    }}>
      {state === "done" ? "Copied ✓" : state === "fail" ? "Copy blocked" : label}
    </button>
  );
}

/** A destructive action that asks once, inline ("Revoke? Yes / Cancel"), instead of a browser dialog. */
export function ConfirmButton({ label, question, confirmLabel = "Yes", onConfirm, className = "ghost danger" }: {
  label: string; question: string; confirmLabel?: string; onConfirm: () => void | Promise<void>; className?: string;
}) {
  const [asking, setAsking] = useState(false);
  const [busy, setBusy] = useState(false);
  if (!asking) {
    return <button type="button" className={className} onClick={() => setAsking(true)}>{label}</button>;
  }
  return (
    <span className="confirm" role="group" aria-label={question}>
      <span className="confirm-q">{question}</span>
      <button type="button" className="danger-solid" disabled={busy} autoFocus onClick={async () => {
        setBusy(true);
        try { await onConfirm(); } finally { setBusy(false); setAsking(false); }
      }}>{busy ? "Working…" : confirmLabel}</button>
      <button type="button" className="ghost" onClick={() => setAsking(false)}>Cancel</button>
    </span>
  );
}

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

const prefersReducedMotion = () => {
  try { return window.matchMedia("(prefers-reduced-motion: reduce)").matches; } catch { return false; }
};

/** Three depth layers behind the page header. Scrolling moves each at its own speed and the
 *  pointer tilts them slightly, so the header reads as having depth. Transforms only (GPU), one
 *  rAF per frame, and nothing at all under "reduce motion". */
function ParallaxBackdrop() {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const root = ref.current;
    if (!root || prefersReducedMotion()) return;
    const layers = Array.from(root.querySelectorAll<HTMLElement>("[data-depth]"));
    let px = 0, py = 0, tx = 0, ty = 0, frame = 0;
    const paint = () => {
      frame = 0;
      px += (tx - px) * 0.12;
      py += (ty - py) * 0.12;
      const y = window.scrollY;
      for (const el of layers) {
        const d = Number(el.dataset.depth);
        el.style.transform = `translate3d(${(px * d * 18).toFixed(2)}px, ${(y * d * 0.35 + py * d * 12).toFixed(2)}px, 0)`;
      }
      if (Math.abs(tx - px) > 0.001 || Math.abs(ty - py) > 0.001) frame = requestAnimationFrame(paint);
    };
    const kick = () => { if (!frame) frame = requestAnimationFrame(paint); };
    const onMove = (e: PointerEvent) => {
      tx = (e.clientX / window.innerWidth) * 2 - 1;
      ty = (e.clientY / window.innerHeight) * 2 - 1;
      kick();
    };
    window.addEventListener("scroll", kick, { passive: true });
    window.addEventListener("pointermove", onMove, { passive: true });
    kick();
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("scroll", kick);
      window.removeEventListener("pointermove", onMove);
    };
  }, []);
  return (
    <div className="parallax" ref={ref} aria-hidden="true">
      <div className="px-layer px-grid" data-depth="0.15" />
      <div className="px-layer px-glow" data-depth="0.45" />
      <div className="px-layer px-mark" data-depth="0.8">
        <svg viewBox="0 0 24 24" fill="none"><path d="M2 12h7M9 12c4.5 0 5-7 13-7M9 12h13M9 12c4.5 0 5 7 13 7" stroke="currentColor" strokeWidth="0.6" strokeLinecap="round" /></svg>
      </div>
    </div>
  );
}

/** The heading block every view starts with: eyebrow, animated title, one-line description. */
export function PageHeader({ eyebrow, title, description, aside }: {
  eyebrow: string; title: string; description: string; aside?: ReactNode;
}) {
  return (
    <header className="page-header">
      <ParallaxBackdrop />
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
