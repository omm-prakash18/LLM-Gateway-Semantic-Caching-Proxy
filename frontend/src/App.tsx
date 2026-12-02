import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties } from "react";
import Playground from "./pages/Playground";
import Tenants from "./pages/Tenants";
import Usage from "./pages/Usage";
import { DEFAULT_ADMIN_TOKEN, DEFAULT_API_KEY, load, save } from "./settings";
import { PageHeader } from "./ui";

type View = "playground" | "tenants" | "usage";
const VIEWS: { id: View; label: string; eyebrow: string; title: string; description: string }[] = [
  {
    id: "playground", label: "Playground", eyebrow: "Playground",
    title: "Send a request through the gateway",
    description: "See whether it came from the cache, which tier answered, and how much time the gateway itself added.",
  },
  {
    id: "tenants", label: "Tenants & keys", eyebrow: "Access",
    title: "Decide who can call the gateway",
    description: "Limits, priority, routing floor and PII policy per tenant. Changes reach every gateway pod within a second.",
  },
  {
    id: "usage", label: "Usage & savings", eyebrow: "Spend",
    title: "What the traffic cost, and what it saved",
    description: "Metered from every request, compared with sending the same traffic to a frontier model with no cache.",
  },
];

/** Moves a single highlight under the active tab instead of repainting each tab. */
function useTabIndicator(active: string) {
  const navRef = useRef<HTMLElement>(null);
  const [style, setStyle] = useState<CSSProperties>({ opacity: 0 });
  useLayoutEffect(() => {
    const place = () => {
      const el = navRef.current?.querySelector<HTMLElement>(`[data-tab="${active}"]`);
      if (el) setStyle({ width: el.offsetWidth, transform: `translateX(${el.offsetLeft}px)`, opacity: 1 });
    };
    place();
    window.addEventListener("resize", place);
    document.fonts?.ready.then(place).catch(() => undefined);
    return () => window.removeEventListener("resize", place);
  }, [active]);
  return { navRef, style };
}

function viewFromHash(): View {
  const v = window.location.hash.slice(1);
  return VIEWS.some((x) => x.id === v) ? (v as View) : "playground";
}

interface SignedIn { email: string; user?: string }

/** Who is signed in through oauth2-proxy (SSO mode). Without SSO /oauth2/userinfo doesn't exist and
 *  the account menu stays hidden. A session that ends while the page is open shows a banner. */
function useSession() {
  const [session, setSession] = useState<SignedIn | null>(null);
  const [expired, setExpired] = useState(false);
  useEffect(() => {
    let alive = true;
    let known = false;
    const check = async () => {
      try {
        const r = await fetch("/oauth2/userinfo", { headers: { accept: "application/json" } });
        if (!alive) return;
        if (r.ok) {
          const body = await r.json();
          known = true;
          setSession({ email: body.email, user: body.user });
          setExpired(false);
        } else if (r.status === 401 && known) {
          setExpired(true);
        }
      } catch { /* offline: try again next tick */ }
    };
    check();
    const id = setInterval(check, 60_000);
    return () => { alive = false; clearInterval(id); };
  }, []);
  return { session, expired };
}

export default function App() {
  const [view, setView] = useState<View>(viewFromHash);
  const [apiKey, setApiKey] = useState(() => load("apiKey", DEFAULT_API_KEY));
  const [adminToken, setAdminToken] = useState(() => load("adminToken", DEFAULT_ADMIN_TOKEN));
  const [health, setHealth] = useState<"up" | "down" | "checking">("checking");

  useEffect(() => {
    const onHash = () => setView(viewFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    let alive = true;
    const check = () =>
      fetch("/readyz")
        .then((r) => alive && setHealth(r.ok ? "up" : "down"))
        .catch(() => alive && setHealth("down"));
    check();
    const id = setInterval(check, 5000);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, []);

  const updateKey = (k: string) => {
    setApiKey(k);
    save("apiKey", k);
  };
  const updateAdminToken = (t: string) => {
    setAdminToken(t);
    save("adminToken", t);
  };

  const { navRef, style: indicator } = useTabIndicator(view);
  const { session, expired } = useSession();
  // scroll-edge effect: the glass bar gets its hairline only once content is underneath it
  const [scrolled, setScrolled] = useState(false);
  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 4);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);
  const here = encodeURIComponent(window.location.pathname + window.location.hash);
  const meta = VIEWS.find((v) => v.id === view)!;

  return (
    <div className="shell">
      <header className={scrolled ? "topbar is-scrolled" : "topbar"}>
        <div className="topbar-inner">
          <a className="brand" href="#playground">
            <span className="brand-mark" aria-hidden="true">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none"><path d="M2 12h7M9 12c4.5 0 5-7 13-7M9 12h13M9 12c4.5 0 5 7 13 7" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" /></svg>
            </span>
            <span className="brand-name">LLM Gateway</span>
            <span className="brand-sub">console</span>
          </a>
          <nav className="tabs" aria-label="Sections" ref={navRef}>
            <span className="tab-indicator" style={indicator} aria-hidden="true" />
            {VIEWS.map((v) => (
              <a key={v.id} href={`#${v.id}`} data-tab={v.id} className={view === v.id ? "tab active" : "tab"}
                 aria-current={view === v.id ? "page" : undefined}>
                {v.label}
              </a>
            ))}
          </nav>
          <div className="topbar-end">
            <div className={`health ${health}`} title="Gateway readiness (/readyz)" role="status">
              <span className="dot" />
              {health === "up" ? "Gateway ready" : health === "down" ? "Gateway unreachable" : "Checking…"}
            </div>
            {session && (
              <div className="account">
                <span className="account-avatar" aria-hidden="true">{session.email.slice(0, 1).toUpperCase()}</span>
                <span className="account-email" title={`Signed in with Google as ${session.email}`}>{session.email}</span>
                <a className="account-out" href={`/oauth2/sign_out?rd=${encodeURIComponent("/")}`}>Sign out</a>
              </div>
            )}
          </div>
        </div>
        {expired && (
          <div className="session-banner" role="alert">
            Your sign-in has expired. <a href={`/oauth2/start?rd=${here}`}>Sign in again</a> to keep using the console.
          </div>
        )}
      </header>

      <main className="content" key={view}>
        <PageHeader eyebrow={meta.eyebrow} title={meta.title} description={meta.description} />
        {view === "playground" && <Playground apiKey={apiKey} onApiKey={updateKey} />}
        {view === "tenants" && (
          <Tenants
            adminToken={adminToken}
            onAdminToken={updateAdminToken}
            onUseKey={(k) => {
              updateKey(k);
              window.location.hash = "playground";
            }}
          />
        )}
        {view === "usage" && <Usage adminToken={adminToken} onAdminToken={updateAdminToken} />}
      </main>
    </div>
  );
}
