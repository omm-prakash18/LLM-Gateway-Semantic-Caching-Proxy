import { devDefaults } from "./settings";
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

/** A LiDAR-style point cloud: a terrain of points drawn in perspective (2.5D) with a scan line
 *  sweeping through it. Points the scan has passed light up in the signal colour and fade back to the
 *  cloud colour. The pointer turns the terrain a little; scrolling tilts it and lifts it away.
 *  Canvas 2D only (no WebGL), paused off-screen, one still frame under "reduce motion". */
function ScanField({ index }: { index?: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const still = prefersReducedMotion();
    const css = getComputedStyle(document.documentElement);
    const rgb = (name: string, fallback: [number, number, number]): [number, number, number] => {
      const v = css.getPropertyValue(name).trim();
      const m = /^#([0-9a-f]{6})$/i.exec(v);
      if (!m) return fallback;
      const n = parseInt(m[1], 16);
      return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
    };
    const cloud = rgb("--cloud", [111, 135, 145]);
    const signal = rgb("--accent", [255, 181, 71]);

    // deterministic terrain: a few octaves of smooth value noise, so every load draws the same land
    const hash = (x: number, z: number) => {
      const h = Math.sin(x * 127.1 + z * 311.7) * 43758.5453;
      return h - Math.floor(h);
    };
    const smooth = (x: number, z: number) => {
      const xi = Math.floor(x), zi = Math.floor(z), xf = x - xi, zf = z - zi;
      const u = xf * xf * (3 - 2 * xf), v = zf * zf * (3 - 2 * zf);
      const a = hash(xi, zi), b = hash(xi + 1, zi), c = hash(xi, zi + 1), d = hash(xi + 1, zi + 1);
      return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
    };
    const height = (x: number, z: number) =>
      smooth(x * 2.2, z * 2.2) * 0.55 + smooth(x * 5.1 + 7, z * 5.1) * 0.25 + smooth(x * 11 + 3, z * 11 + 9) * 0.08;

    const COLS = 96, ROWS = 46;
    const pts: { x: number; y: number; z: number; lit: number }[] = [];
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const x = (c / (COLS - 1)) * 2 - 1;
        const z = r / (ROWS - 1);
        pts.push({ x, y: height(x * 1.6 + 2, z * 1.6), z, lit: 0 });
      }
    }

    let w = 0, h = 0, dpr = 1, frame = 0, last = 0, t = 0, visible = true;
    let px = 0, tx = 0;
    const resize = () => {
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      w = canvas.clientWidth; h = canvas.clientHeight;
      canvas.width = Math.max(1, Math.round(w * dpr));
      canvas.height = Math.max(1, Math.round(h * dpr));
    };

    const draw = (dt: number) => {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const scroll = Math.min(1, window.scrollY / Math.max(1, h));
      px += (tx - px) * Math.min(1, dt * 3);
      const yaw = -0.32 + px * 0.18;                    // pointer turns the terrain
      const tilt = 0.62 + scroll * 0.3;                 // scroll tilts it down...
      const lift = scroll * h * 0.25;                   // ...and lifts it away (parallax)
      const cy = Math.cos(yaw), sy = Math.sin(yaw), ct = Math.cos(tilt), st = Math.sin(tilt);
      const f = Math.max(w, 600) * 0.62;
      const cx = w * 0.7, cyScr = h * 0.86 - lift;       // low, on the 61.8% side, under the text
      const sweep = (t * 0.16) % 1.35 - 0.15;            // scan plane position along depth

      for (const p of pts) {
        // scan: points the plane passes light up, then decay
        if (Math.abs(p.z - sweep) < 0.018) p.lit = 1;
        else p.lit = Math.max(0, p.lit - dt * 0.55);
        // world -> camera: centre, yaw around Y, tilt around X, push back
        const X = p.x * 1.2, Y = (p.y - 0.4) * 0.34, Z = (p.z - 0.5) * 1.5;
        const x1 = X * cy - Z * sy, z1 = X * sy + Z * cy;
        const y2 = Y * ct - z1 * st, z2 = Y * st + z1 * ct + 3.1;
        if (z2 <= 0.2) continue;
        const sx = cx + (x1 * f) / z2, syy = cyScr - (y2 * f) / z2;
        if (sx < -4 || sx > w + 4 || syy < -4 || syy > h + 4) continue;
        const depth = Math.max(0, Math.min(1, (z2 - 2) / 2.4));
        const a = (0.16 + (1 - depth) * 0.42) * (1 - p.lit) + p.lit * 0.95;
        const col = p.lit > 0.02 ? signal : cloud;
        const size = 1 + (1 - depth) * 1.1 + p.lit * 0.8;
        ctx.fillStyle = `rgba(${col[0]},${col[1]},${col[2]},${a.toFixed(3)})`;
        ctx.fillRect(sx, syy, size, size);
      }
    };

    const tick = (now: number) => {
      frame = 0;
      const dt = last ? Math.min(0.05, (now - last) / 1000) : 0.016;
      last = now;
      t += dt;
      draw(dt);
      if (visible && !still) frame = requestAnimationFrame(tick);
    };
    const start = () => { if (!frame) { last = 0; frame = requestAnimationFrame(tick); } };

    resize();
    if (still) {
      t = 2.5;                                          // a frame mid-scan
      for (let i = 0; i < 40; i++) draw(0.05);
    } else start();

    const ro = new ResizeObserver(() => { resize(); if (still) draw(0); });
    ro.observe(canvas);
    const io = new IntersectionObserver(([e]) => {
      visible = e.isIntersecting;
      if (visible && !still) start();
    });
    io.observe(canvas);
    const onMove = (e: PointerEvent) => { tx = (e.clientX / window.innerWidth) * 2 - 1; };
    window.addEventListener("pointermove", onMove, { passive: true });
    return () => {
      cancelAnimationFrame(frame);
      ro.disconnect();
      io.disconnect();
      window.removeEventListener("pointermove", onMove);
    };
  }, []);
  return (
    <div className="scanfield" aria-hidden="true">
      <canvas ref={ref} />
      {index && <span className="scan-index">[ SCAN {index} · φ 1.618 ]</span>}
    </div>
  );
}

/** The heading block every view starts with: eyebrow, animated title, one-line description. */
export function PageHeader({ eyebrow, title, description, aside, index }: {
  eyebrow: string; title: string; description: string; aside?: ReactNode; index?: string;
}) {
  // Golden split: the title takes 61.8% of the row, the description the other 38.2%,
  // its baseline aligned with the title's last line.
  return (
    <header className="page-header">
      <ScanField index={index} />
      <div className="page-header-text">
        <p className="eyebrow fade-up"><span className="eyebrow-index">{index}</span>{eyebrow}</p>
        <h1 className="page-title"><AnimatedText text={title} /></h1>
      </div>
      <div className="page-header-side">
        <p className="page-desc fade-up" style={{ "--d": "260ms" } as CSSProperties}>{description}</p>
        {aside && <div className="page-header-aside fade-up">{aside}</div>}
      </div>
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
        {error ?? (devDefaults ? "Sent as a bearer token to the admin API. Docker dev default: dev-admin-token." : "Sent as a bearer token to the admin API. Ask your operator for it.")}
      </small>
    </div>
  );
}
