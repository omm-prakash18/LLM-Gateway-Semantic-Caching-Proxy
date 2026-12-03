import { useEffect, useState } from "react";
import Playground from "./pages/Playground";
import Tenants from "./pages/Tenants";
import Usage from "./pages/Usage";
import { DEFAULT_ADMIN_TOKEN, DEFAULT_API_KEY, load, save } from "./settings";
import { PageHeader } from "./ui";

type View = "playground" | "tenants" | "usage";
const VIEWS: { id: View; label: string; eyebrow: string; num: string; hint: string; title: string; description: string }[] = [
  {
    id: "playground", label: "Playground", eyebrow: "Playground", num: "01", hint: "Send and inspect requests",
    title: "Send a request through the gateway",
    description: "See whether it came from the cache, which tier answered, and how much time the gateway itself added.",
  },
  {
    id: "tenants", label: "Tenants & keys", eyebrow: "Access", num: "02", hint: "Limits, keys and policy",
    title: "Decide who can call the gateway",
    description: "Limits, priority, routing floor and PII policy per tenant. Changes reach every gateway pod within a second.",
  },
  {
    id: "usage", label: "Usage & savings", eyebrow: "Spend", num: "03", hint: "Cost against all-frontier",
    title: "What the traffic cost, and what it saved",
    description: "Metered from every request, compared with sending the same traffic to a frontier model with no cache.",
  },
];

/** HH:MM:SS in UTC, ticking once a second. */
function useUtcClock() {
  const fmt = () => new Date().toISOString().slice(11, 19);
  const [now, setNow] = useState(fmt);
  useEffect(() => {
    const id = setInterval(() => setNow(fmt()), 1000);
    return () => clearInterval(id);
  }, []);
  return now;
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
  const [providers, setProviders] = useState<string[]>([]);
  const clock = useUtcClock();

  useEffect(() => {
    const onHash = () => setView(viewFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    let alive = true;
    const check = () =>
      fetch("/readyz")
        .then(async (r) => {
          if (!alive) return;
          setHealth(r.ok ? "up" : "down");
          const body = await r.json().catch(() => ({}));
          if (alive) setProviders(Array.isArray(body.providers) ? body.providers : []);
        })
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

  const { session, expired } = useSession();
  const here = encodeURIComponent(window.location.pathname + window.location.hash);
  const meta = VIEWS.find((v) => v.id === view)!;

  return (
    <div className="shell">
      <aside className="sidebar">
        <a className="brand" href="#playground">
          <span className="brand-mark" aria-hidden="true">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none"><path d="M2 12h7M9 12c4.5 0 5-7 13-7M9 12h13M9 12c4.5 0 5 7 13 7" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" /></svg>
          </span>
          <span className="brand-text">
            <span className="brand-name">LLM Gateway</span>
            <span className="brand-sub">Console</span>
          </span>
        </a>

        <nav className="side-nav" aria-label="Sections">
          {VIEWS.map((v) => (
            <a key={v.id} href={`#${v.id}`} className={view === v.id ? "side-link active" : "side-link"}
               aria-current={view === v.id ? "page" : undefined}>
              <span className="side-num">{v.num}</span>
              <span className="side-label">{v.label}<small>{v.hint}</small></span>
            </a>
          ))}
        </nav>

        <div className="sidebar-foot">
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
      </aside>

      <div className="main-col">
        {expired && (
          <div className="session-banner" role="alert">
            Your sign-in has expired. <a href={`/oauth2/start?rd=${here}`}>Sign in again</a> to keep using the console.
          </div>
        )}
      <main className="content" key={view}>
        <PageHeader eyebrow={meta.eyebrow} title={meta.title} description={meta.description} index={meta.num}
          aside={
            <p className="telemetry" aria-label="Gateway telemetry">
              <span>[ GW <b className={health === "up" ? "is-up" : health === "down" ? "is-down" : ""}>{health === "up" ? "READY" : health === "down" ? "DOWN" : "…"}</b> ]</span>
              <span>[ PROVIDERS <b>{providers.length ? providers.join(" · ") : "—"}</b> ]</span>
              <span>[ UTC <b>{clock}</b> ]</span>
            </p>
          } />
        {view === "playground" && <Playground apiKey={apiKey} onApiKey={updateKey} gatewayUp={health !== "down"} />}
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
    </div>
  );
}
