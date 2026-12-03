# Production on one VM

Runs the published images (`ghcr.io/omm-prakash18/llm-gateway`, `...-console`) on a single
Ubuntu 24.04 VM, behind Caddy with automatic HTTPS.

```
internet ──► Caddy :443 (TLS) ──► Envoy ──► gateway ×2, admin API, console
                                              │
                         Redis, Redis-cache, Postgres, embeddings, metering (private network)
```

## Install

1. Create an Ubuntu 24.04 VM (DigitalOcean Basic, 2 vCPU / 4 GB is comfortable) with your SSH key.
2. Copy `deploy/envoy` and `deploy/prod` to the VM, keeping the folder layout, then:

   ```bash
   cd deploy/prod && bash install.sh
   ```

   It installs Docker and a firewall (SSH, 80, 443 only), generates secrets into `.env`, starts the
   stack on `https://api.<ip-with-dashes>.sslip.io`, and creates a first tenant `demo` whose key is
   in `first-key.txt`. The dev tenants and their published keys are never imported.

## Operate

- Update: change `VERSION` in `.env`, then `docker compose pull && docker compose up -d`.
- Real providers: add `GW_ANTHROPIC_API_KEY=...` (or OpenAI / vLLM settings) to `providers.env`,
  then `docker compose up -d gateway`.
- Logs: `docker compose logs -f gateway`. Data lives in Docker volumes (`pg_data`, `redis_data`).
- Back up Postgres: `docker compose exec postgres pg_dump -U gateway gateway > backup.sql`.

## Connect the Vercel console

Point the rewrites in `frontend/vercel.json` at `https://api.<ip>.sslip.io` and redeploy
(see `frontend/DEPLOY.md`).
