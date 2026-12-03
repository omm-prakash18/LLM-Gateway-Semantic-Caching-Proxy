// Helpers for the gateway API key field.

/** "sk-gw-dev-demo" -> "sk-gw-de…demo": enough to spot a wrong or stale key, not enough to reuse it. */
export function maskKey(key: string): string {
  if (!key) return "(none)";
  return key.length <= 12 ? `${key.slice(0, 4)}…` : `${key.slice(0, 8)}…${key.slice(-4)}`;
}

/** A warning for keys that can't be right, shown before anything is sent. */
export function keyProblem(key: string): string | null {
  if (!key) return null;
  if (key.includes("…") || key.endsWith("...")) {
    return "This is the shortened key shown in the keys table, not the key itself. A full key is shown only once, when it is created: create a new one in Tenants & keys and copy it from there.";
  }
  if (/\s/.test(key)) return "The key contains spaces. Paste it again without them.";
  if (!key.startsWith("sk-")) {
    return 'Gateway keys start with "sk-gw-". Check that this is a gateway key and not the admin token or a provider key.';
  }
  return null;
}
