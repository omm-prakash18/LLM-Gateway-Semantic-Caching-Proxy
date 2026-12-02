/// <reference types="vitest" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development the console runs on Vite (:5173) and proxies API calls to Envoy (:8080), which
// routes /v1 to the gateway and /admin to the admin API. The browser therefore talks to ONE
// origin, exactly as in the Docker setup where Envoy also serves the built console: no CORS, and
// every x-gateway-* response header is readable by the page.
const target = process.env.GATEWAY_URL ?? "http://localhost:8080";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/v1": { target, changeOrigin: true },
      "/admin": { target, changeOrigin: true },
      "/readyz": { target, changeOrigin: true },
      "/healthz": { target, changeOrigin: true },
      "/ui": { target, changeOrigin: true },
    },
  },
  test: { environment: "node" },
});
