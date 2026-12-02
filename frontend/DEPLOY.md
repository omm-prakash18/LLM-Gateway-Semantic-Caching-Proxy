# Deploying the console on Vercel

The console is a static Vite build. In the Docker stack Envoy serves it on the same origin as the
API; on Vercel the API calls (`/v1/*`, `/admin/*`, `/readyz`, `/healthz`, `/oauth2/*`) must be
forwarded to your gateway, so the page still talks to its own origin (no CORS, every
`x-gateway-*` header stays readable).

## Connect the gateway

Once the gateway (Envoy) has a public **https** address, replace `"rewrites": []` in
`vercel.json` with (put your URL in place of `https://gateway.example.com`):

```json
"rewrites": [
  { "source": "/v1/:path*",     "destination": "https://gateway.example.com/v1/:path*" },
  { "source": "/admin/:path*",  "destination": "https://gateway.example.com/admin/:path*" },
  { "source": "/oauth2/:path*", "destination": "https://gateway.example.com/oauth2/:path*" },
  { "source": "/readyz",        "destination": "https://gateway.example.com/readyz" },
  { "source": "/healthz",       "destination": "https://gateway.example.com/healthz" }
]
```

and redeploy (`npx vercel deploy --prod`). Until then the console loads but shows
"Gateway unreachable".

## Notes

- Public builds contain no credentials: the dev key and admin token are prefilled only in
  `vite dev` and in the Docker image (`VITE_DEV_DEFAULTS=1`, set in `Dockerfile`).
- On Vercel the console is not behind oauth2-proxy. The admin API still requires its admin
  token, but anyone with the link can open the UI. Turn on Vercel Deployment Protection
  (password or Vercel SSO) for the project if that matters.
- Streaming (`stream: true`) passes through Vercel rewrites, but very long streams can hit the
  platform's proxy timeouts; API clients should call the gateway directly.
