import { useEffect, useState } from "react";
import Playground from "./pages/Playground";
import Tenants from "./pages/Tenants";
import Usage from "./pages/Usage";
import { DEFAULT_ADMIN_TOKEN, DEFAULT_API_KEY, load, save } from "./settings";

type View = "playground" | "tenants" | "usage";
const VIEWS: { id: View; label: string }[] = [
  { id: "playground", label: "Playground" },
  { id: "tenants", label: "Tenants & keys" },
  { id: "usage", label: "Usage & savings" },
];

function viewFromHash(): View {
  const v = window.location.hash.slice(1);
  return VIEWS.some((x) => x.id === v) ? (v as View) : "playground";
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

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">⟁</span>
          <span>LLM Gateway</span>
          <span className="brand-sub">console</span>
        </div>
        <nav className="tabs" aria-label="Sections">
          {VIEWS.map((v) => (
            <a key={v.id} href={`#${v.id}`} className={view === v.id ? "tab active" : "tab"}>
              {v.label}
            </a>
          ))}
        </nav>
        <div className={`health ${health}`} title="Gateway readiness (/readyz)">
          <span className="dot" />
          {health === "up" ? "Gateway ready" : health === "down" ? "Gateway unreachable" : "Checking…"}
        </div>
      </header>

      <main className="content">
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
