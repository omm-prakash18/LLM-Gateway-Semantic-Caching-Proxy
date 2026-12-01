// Throughput benchmark with k6 (https://k6.io). Use this, not the Python tool, to measure RPS:
// a Python/httpx client saturates long before the gateway does.
//
//   k6 run -e URL=http://localhost:8080 -e KEY=sk-gw-dev-loadtest loadtest/k6.js
//
// Thresholds encode the SLOs from ARCHITECTURE.md: the run fails if gateway overhead p99 >= 15 ms
// or more than 0.1% of requests error.
import http from "k6/http";
import { check } from "k6";
import { Trend, Rate } from "k6/metrics";

const URL = __ENV.URL || "http://localhost:8080";
const KEY = __ENV.KEY || "sk-gw-dev-loadtest";
const overhead = new Trend("gateway_overhead_ms", true);
const cacheHit = new Rate("cache_hit");

// Popular prompts repeat (cache hits); the long tail is unique (misses).
const POPULAR = [
  "What is the capital of France?", "Define latency.", "Translate 'thank you' into Spanish.",
  "Is this review positive or negative: \"Great value for the price.\"", "Convert 10 km to miles.",
];

export const options = {
  scenarios: {
    ramp: {
      executor: "ramping-arrival-rate",
      startRate: 200, timeUnit: "1s", preAllocatedVUs: 400, maxVUs: 2000,
      stages: [
        { target: 1000, duration: "30s" },
        { target: 2500, duration: "60s" },
        { target: 2500, duration: "60s" },
      ],
    },
  },
  thresholds: {
    gateway_overhead_ms: ["p(99)<15"],
    http_req_failed: ["rate<0.001"],
  },
};

export default function () {
  const prompt = Math.random() < 0.6
    ? POPULAR[Math.floor(Math.random() * POPULAR.length)]
    : `Explain step by step how to design system #${Math.floor(Math.random() * 1e6)} with trade-offs.`;
  const res = http.post(`${URL}/v1/chat/completions`,
    JSON.stringify({ model: "auto", messages: [{ role: "user", content: prompt }] }),
    { headers: { "content-type": "application/json", authorization: `Bearer ${KEY}` } });
  check(res, { "status 200": (r) => r.status === 200 });
  const oh = res.headers["X-Gateway-Overhead-Ms"];
  if (oh) overhead.add(parseFloat(oh));
  cacheHit.add((res.headers["X-Gateway-Cache"] || "").startsWith("hit"));
}
