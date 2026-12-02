// Per-browser conveniences (remembered key and admin token). Storage can be unavailable
// (private windows, blocked site data), so every access is guarded and has a default.
// These are dev credentials; in production the console should sit behind real SSO.

export const DEFAULT_API_KEY = "sk-gw-dev-demo"; // config/seed.toml dev tenant
export const DEFAULT_ADMIN_TOKEN = "dev-admin-token"; // docker compose CP_ADMIN_TOKEN

export function load(key: string, fallback: string): string {
  try {
    return localStorage.getItem(`gw-console:${key}`) ?? fallback;
  } catch {
    return fallback;
  }
}

export function save(key: string, value: string): void {
  try {
    localStorage.setItem(`gw-console:${key}`, value);
  } catch {
    /* storage unavailable: the value just isn't remembered */
  }
}
