import { useEffect, useMemo, useState } from "react";
import { AdminClient, type Tenant, type UsageReport } from "../api";
import { AdminTokenBar, Hint, fmtUsd } from "../ui";

const WINDOWS = [1, 24, 168];

export default function Usage({ adminToken, onAdminToken }: { adminToken: string; onAdminToken: (t: string) => void }) {
  const client = useMemo(() => new AdminClient(adminToken), [adminToken]);
  const [tenants, setTenants] = useState<Tenant[]>([]);
  const [tenant, setTenant] = useState<string>("");
  const [hours, setHours] = useState(24);
  const [report, setReport] = useState<UsageReport>();
  const [error, setError] = useState<string>();
  const [updated, setUpdated] = useState<Date>();

  useEffect(() => {
    client.tenants().then(setTenants).catch(() => setTenants([]));
  }, [client]);

  useEffect(() => {
    let alive = true;
    const load = () =>
      client.usage(tenant || null, hours)
        .then((r) => { if (alive) { setReport(r); setError(undefined); setUpdated(new Date()); } })
        .catch((e) => alive && setError(e.message));
    load();
    const id = setInterval(load, 5000);
    return () => { alive = false; clearInterval(id); };
  }, [client, tenant, hours]);

  const maxCf = Math.max(1e-12, ...(report?.by_target.map((t) => t.counterfactual_cost_usd) ?? [0]));

  return (
    <div className="stack">
      <AdminTokenBar token={adminToken} onToken={onAdminToken} error={error} />

      <section className="panel">
        <div className="panel-head">
          <h2>Report</h2>
          <div className="row">
            <select id="usage-tenant" value={tenant} onChange={(e) => setTenant(e.target.value)} aria-label="Tenant">
              <option value="">All tenants</option>
              {tenants.map((t) => <option key={t.id} value={t.id}>{t.id}</option>)}
            </select>
            <div className="seg" role="group" aria-label="Time window">
              {WINDOWS.map((h) => (
                <button key={h} type="button" className={h === hours ? "seg-btn active" : "seg-btn"} onClick={() => setHours(h)}>
                  {h === 1 ? "1 h" : h === 24 ? "24 h" : "7 d"}
                </button>
              ))}
            </div>
          </div>
        </div>
        <p className="muted small">
          Recorded by the metering worker (Redis stream → Postgres), refreshed every 5 s
          {updated && `, last ${updated.toLocaleTimeString()}`}. “All-frontier cost” is what the same traffic would
          have cost if every request went to the baseline frontier model with no cache.
        </p>

        {report && (
          <>
            <div className="tiles">
              <Tile label="Saved" value={`${report.savings_pct.toFixed(1)}%`} emphasis
                    caption={`${fmtUsd(report.counterfactual_cost_usd - report.cost_usd)} less than sending every request to the frontier model`}
                    hint="1 − actual ÷ all-frontier. The architecture target is at least 40%." />
              <Tile label="Requests" value={report.requests.toLocaleString()}
                    hint="Every request the gateway answered in this window, including errors and cache hits." />
              <Tile label="Cache hit rate" value={`${(report.cache_hit_rate * 100).toFixed(1)}%`}
                    hint="Share of requests answered from the cache, with no model call and no token cost." />
              <Tile label="Actual cost" value={fmtUsd(report.cost_usd)}
                    hint="What the traffic cost at each model's list price, after caching and routing." />
              <Tile label="All-frontier cost" value={fmtUsd(report.counterfactual_cost_usd)}
                    hint="What the same traffic would have cost if every request went to the frontier model with no cache." />
            </div>

            <table className="table">
              <thead>
                <tr><th>Served by</th><th className="num">Requests</th><th className="num">Cache hits</th>
                  <th className="num">Errors</th><th className="num">Actual</th><th>vs all-frontier</th></tr>
              </thead>
              <tbody>
                {report.by_target.map((t) => (
                  <tr key={t.served_by}>
                    <td className="mono">{t.served_by}</td>
                    <td className="num">{t.requests.toLocaleString()}</td>
                    <td className="num">{t.cache_hits.toLocaleString()}</td>
                    <td className="num">{t.errors.toLocaleString()}</td>
                    <td className="num">{fmtUsd(t.cost_usd)}</td>
                    <td>
                      <div className="bar" title={`${fmtUsd(t.cost_usd)} of ${fmtUsd(t.counterfactual_cost_usd)}`}>
                        <span className="bar-cf" style={{ width: `${(t.counterfactual_cost_usd / maxCf) * 100}%` }} />
                        <span className="bar-actual" style={{ width: `${(t.cost_usd / maxCf) * 100}%` }} />
                      </div>
                    </td>
                  </tr>
                ))}
                {report.by_target.length === 0 && (
                  <tr><td colSpan={6} className="muted">No traffic in this window yet. Send a few requests from the Playground.</td></tr>
                )}
              </tbody>
            </table>
            <p className="legend small muted">
              <span className="sw sw-actual" /> actual cost <span className="sw sw-cf" /> all-frontier cost
            </p>
          </>
        )}
      </section>
    </div>
  );
}

function Tile({ label, value, emphasis, hint, caption }: { label: string; value: string; emphasis?: boolean; hint?: string; caption?: string }) {
  return (
    <div className={emphasis ? "tile emphasis" : "tile"}>
      <span className="tile-label">{label}{hint && <Hint>{hint}</Hint>}</span>
      <span className="tile-value">{value}</span>
      {caption && <span className="tile-caption">{caption}</span>}
    </div>
  );
}
