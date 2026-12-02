import { useCallback, useEffect, useMemo, useState } from "react";
import { AdminClient, AdminError, type ApiKeyInfo, type Tenant } from "../api";
import { AdminTokenBar, Chip, ConfirmButton, CopyButton, Hint, useToast } from "../ui";

interface Props {
  adminToken: string;
  onAdminToken: (t: string) => void;
  onUseKey: (key: string) => void;
}

export default function Tenants({ adminToken, onAdminToken, onUseKey }: Props) {
  const client = useMemo(() => new AdminClient(adminToken), [adminToken]);
  const [tenants, setTenants] = useState<Tenant[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [error, setError] = useState<string>();
  const [loading, setLoading] = useState(true);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const list = await client.tenants();
      setTenants(list);
      setError(undefined);
      setSelected((s) => s ?? list[0]?.id ?? null);
    } catch (e) {
      setError(e instanceof AdminError && e.status === 401 ? "The admin token was rejected." : String((e as Error).message));
    } finally {
      setLoading(false);
    }
  }, [client]);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const current = tenants.find((t) => t.id === selected);

  return (
    <div className="stack">
      <AdminTokenBar token={adminToken} onToken={onAdminToken} error={error} />
      <div className="tenants">
        <section className="panel" aria-label="Tenants">
          <div className="panel-head">
            <h2>Tenants <span className="count-badge">{tenants.length}</span></h2>
            <button type="button" className="ghost" onClick={refresh}>{loading ? "Loading…" : "Refresh"}</button>
          </div>
          <ul className="tenant-list">
            {tenants.map((t) => (
              <li key={t.id}>
                <button type="button" className={t.id === selected ? "tenant-row selected" : "tenant-row"}
                        onClick={() => setSelected(t.id)}>
                  <span className="tenant-avatar" aria-hidden="true">{t.id.slice(0, 1).toUpperCase()}</span>
                  <span className="tenant-meta">
                    <span className="mono tenant-id">{t.id}</span>
                    <span className="tenant-rpm">{t.rpm.toLocaleString()} req/min</span>
                  </span>
                  {!t.enabled && <Chip tone="bad">disabled</Chip>}
                </button>
              </li>
            ))}
            {!loading && tenants.length === 0 && !error && <li className="muted">No tenants yet.</li>}
          </ul>
          <NewTenant client={client} onCreated={async (id) => { await refresh(); setSelected(id); }} />
        </section>

        {current ? (
          <TenantDetail key={current.id} client={client} tenant={current} onChanged={refresh} onUseKey={onUseKey} />
        ) : (
          <section className="panel empty"><p>Select a tenant to edit its limits and keys.</p></section>
        )}
      </div>
    </div>
  );
}

function NewTenant({ client, onCreated }: { client: AdminClient; onCreated: (id: string) => void }) {
  const [id, setId] = useState("");
  const [rpm, setRpm] = useState("600");
  const [msg, setMsg] = useState<string>();
  const toast = useToast();
  return (
    <form className="new-tenant" onSubmit={async (e) => {
      e.preventDefault();
      try {
        await client.createTenant({ id, rpm: Number(rpm), tpm: Number(rpm) * 2000 });
        setMsg(`Created ${id}. Create a key for it on the right.`);
        toast(`Tenant ${id} created`);
        setId("");
        onCreated(id);
      } catch (err) {
        setMsg((err as Error).message);
        toast(`Couldn't create the tenant: ${(err as Error).message}`, "bad");
      }
    }}>
      <h3>New tenant <Hint>A tenant is one team or service that calls the gateway. It gets its own limits and API keys. Ids use letters, digits, - and _.</Hint></h3>
      <div className="row">
        <input id="new-tenant-id" placeholder="tenant id, e.g. acme" pattern="[A-Za-z0-9_-]{1,64}" required
               value={id} onChange={(e) => setId(e.target.value)} />
        <input id="new-tenant-rpm" type="number" min="1" aria-label="Requests per minute" value={rpm}
               onChange={(e) => setRpm(e.target.value)} />
        <button type="submit" className="primary">Create</button>
      </div>
      {msg && <small className="muted">{msg}</small>}
    </form>
  );
}

function TenantDetail({ client, tenant, onChanged, onUseKey }: {
  client: AdminClient; tenant: Tenant; onChanged: () => void; onUseKey: (k: string) => void;
}) {
  const [form, setForm] = useState({
    rpm: String(tenant.rpm), tpm: String(tenant.tpm), priority: tenant.priority, enabled: tenant.enabled,
    min_tier: tenant.min_tier ?? "", pii_mode: tenant.pii_mode ?? "",
  });
  const [keys, setKeys] = useState<ApiKeyInfo[]>([]);
  const [newKey, setNewKey] = useState<string>();
  const [status, setStatus] = useState<string>();

  const loadKeys = useCallback(() => client.keys(tenant.id).then(setKeys).catch(() => setKeys([])), [client, tenant.id]);
  useEffect(() => { loadKeys(); }, [loadKeys]);

  const toast = useToast();
  const act = async (label: string, fn: () => Promise<unknown>) => {
    try {
      await fn();
      setStatus(`${label}. Gateways pick this up within a second.`);
      toast(label);
      onChanged();
    } catch (e) {
      setStatus(`${label} failed: ${(e as Error).message}`);
      toast(`${label} failed: ${(e as Error).message}`, "bad");
    }
  };

  return (
    <section className="panel tenant-detail" aria-label={`Tenant ${tenant.id}`}>
      <div className="panel-head">
        <h2 className="mono">{tenant.id}</h2>
        {tenant.name && <span className="muted">{tenant.name}</span>}
      </div>

      <form className="grid-form" onSubmit={(e) => {
        e.preventDefault();
        act("Saved", () => client.updateTenant(tenant.id, {
          rpm: Number(form.rpm), tpm: Number(form.tpm), priority: form.priority, enabled: form.enabled,
          min_tier: (form.min_tier || null) as Tenant["min_tier"], pii_mode: (form.pii_mode || null) as Tenant["pii_mode"],
        }));
      }}>
        <label className="field"><span>Requests / min <Hint>How many requests this tenant may send per minute across all gateway pods. Beyond it the gateway answers 429.</Hint></span>
          <input id="t-rpm" type="number" min="1" value={form.rpm} onChange={(e) => setForm({ ...form, rpm: e.target.value })} /></label>
        <label className="field"><span>Tokens / min <Hint>Prompt plus answer tokens per minute. Cache hits don't count.</Hint></span>
          <input id="t-tpm" type="number" min="1" value={form.tpm} onChange={(e) => setForm({ ...form, tpm: e.target.value })} /></label>
        <label className="field"><span>Priority <Hint>Interactive traffic is served first. Batch traffic waits longer when the gateway is busy.</Hint></span>
          <select id="t-priority" value={form.priority} onChange={(e) => setForm({ ...form, priority: e.target.value as Tenant["priority"] })}>
            <option value="interactive">interactive</option><option value="batch">batch</option>
          </select></label>
        <label className="field"><span>Lowest model tier <Hint>With model "auto", the router never picks a tier below this one for this tenant.</Hint></span>
          <select id="t-tier" value={form.min_tier} onChange={(e) => setForm({ ...form, min_tier: e.target.value })}>
            <option value="">any (router decides)</option><option value="small">small</option>
            <option value="medium">medium</option><option value="frontier">frontier</option>
          </select></label>
        <label className="field"><span>PII handling <Hint>What to do with emails, card numbers and similar: keep those prompts out of the cache, redact them before they reach a provider, or do nothing.</Hint></span>
          <select id="t-pii" value={form.pii_mode} onChange={(e) => setForm({ ...form, pii_mode: e.target.value })}>
            <option value="">gateway default (don't cache)</option><option value="no_cache">don't cache</option>
            <option value="redact">redact before sending</option><option value="off">off</option>
          </select></label>
        <label className="check"><input id="t-enabled" type="checkbox" checked={form.enabled}
               onChange={(e) => setForm({ ...form, enabled: e.target.checked })} /> Enabled</label>
        <div className="actions">
          <button type="submit" className="primary">Save changes</button>
          <ConfirmButton label="Purge this tenant's cache" question="Delete every cached answer for this tenant?"
                         confirmLabel="Purge" className="ghost"
                         onConfirm={() => act("Cache purged", () => client.purgeCache(tenant.id))} />
        </div>
      </form>
      {status && <p className="muted status-line">{status}</p>}

      <div className="panel-head keys-head">
        <h3>API keys</h3>
        <button type="button" onClick={async () => {
          try {
            const k = await client.createKey(tenant.id);
            setNewKey(k.key);
            toast("Key created. Copy it now: it is shown only once.");
            loadKeys();
          } catch (e) {
            setStatus(`Create key failed: ${(e as Error).message}`);
            toast(`Create key failed: ${(e as Error).message}`, "bad");
          }
        }}>Create key</button>
      </div>

      {newKey && (
        <div className="new-key">
          <p>Copy this key now. It is shown once and stored only as a hash.</p>
          <code className="mono">{newKey}</code>
          <div className="actions">
            <CopyButton text={newKey} className="" />
            <button type="button" className="primary" onClick={() => onUseKey(newKey)}>Use in Playground</button>
          </div>
        </div>
      )}

      <table className="table">
        <thead><tr><th>Key</th><th>Created</th><th>Status</th><th /></tr></thead>
        <tbody>
          {keys.map((k) => (
            <tr key={k.id}>
              <td className="mono">{k.key_prefix}…</td>
              <td>{new Date(k.created_at).toLocaleString()}</td>
              <td>{k.revoked_at ? <Chip tone="bad">revoked</Chip> : <Chip tone="good">active</Chip>}</td>
              <td>{!k.revoked_at && (
                <ConfirmButton label="Revoke" question="Revoke this key? Calls using it fail at once."
                               confirmLabel="Revoke" onConfirm={() => act("Key revoked", async () => {
                                 await client.revokeKey(k.id);
                                 await loadKeys();
                               })} />
              )}</td>
            </tr>
          ))}
          {keys.length === 0 && <tr><td colSpan={4} className="muted">No keys.</td></tr>}
        </tbody>
      </table>
    </section>
  );
}
