# Google sign-in for the console (oauth2-proxy)

With SSO on, the web console (`/`) and the admin API (`/admin/*`) sit behind
[oauth2-proxy](https://oauth2-proxy.github.io/oauth2-proxy/), which signs people in with Google and
lets through **only the email addresses listed in `allowed-emails.txt`**. The data plane is
unchanged: `/v1/*`, `/ui/`, `/healthz` and `/readyz` still go straight to the gateway, and API
clients keep authenticating with gateway keys.

```
browser ──► Envoy :8080 ──► /v1/*, /ui/, /healthz, /readyz ──► gateway replicas
                        └─► /, /admin/*, /oauth2/* ──► oauth2-proxy ──► console / admin API
                                                         │
                                                         └─ Google OIDC (PKCE), session in Redis
```

The admin API still checks its own bearer token after sign-in (two independent checks).

## One-time setup

1. **Create a Google OAuth client** at <https://console.cloud.google.com/apis/credentials>:
   - Configure the OAuth consent screen (User type *External* for Gmail accounts; add yourself
     as a test user while the app is in testing).
   - *Create credentials → OAuth client ID → Web application*.
   - *Authorized redirect URIs*: `http://localhost:8080/oauth2/callback` for local use, and
     `https://<your-domain>/oauth2/callback` for production.
2. **Secrets**: copy `.env.example` to `.env` in this folder and fill in the client ID, client
   secret, a fresh cookie secret and the redirect URL. `.env` is git-ignored.
3. **Who may sign in**: copy `allowed-emails.example.txt` to `allowed-emails.txt` and list one
   email per line. It is git-ignored. Removing an address locks that person out at their next
   request after oauth2-proxy reloads the file (it watches it).

## Run

From the repository root:

```bash
ENVOY_CONFIG=envoy-sso.yaml docker compose -f deploy/docker-compose.yml --profile sso up -d
```

PowerShell:

```powershell
$env:ENVOY_CONFIG = "envoy-sso.yaml"; docker compose -f deploy/docker-compose.yml --profile sso up -d
```

Open <http://localhost:8080/>: you are sent to Google, and back to the console once signed in.
The console's top bar shows who is signed in, with a *Sign out* link.

Without `ENVOY_CONFIG` and `--profile sso` the stack runs exactly as before (no sign-in), which
is what the tests and `scripts/e2e_check.py` use.

## Production checklist

- Serve over **HTTPS** only (terminate TLS at Envoy or your load balancer) and use the https
  redirect URL. Session cookies are `Secure`, `HttpOnly`, `SameSite=Lax` and `__Host-` prefixed.
- Do **not** publish the admin API's own port (`8090` in `docker-compose.yml`) or Envoy's admin
  port (`9901`): everything public must go through Envoy `:8080`/`:443` so sign-in can't be skipped.
- Replace the dev admin token (`CP_ADMIN_TOKEN`) and the dev gateway keys in `config/seed.toml`.
- Keep the Google client secret and cookie secret in your secret manager, not in files on hosts.
- Publish the Google consent screen (move it out of *Testing*) before people outside the test-user
  list need access.
