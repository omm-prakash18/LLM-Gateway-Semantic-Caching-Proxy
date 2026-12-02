// Capacity test: how many requests/second can the gateway serve before it saturates?
// Closed model: VUS virtual users send requests back to back for DURATION.
//
//   k6 run -e URLS=http://gateway:8080 -e KEY=... -e MODE=mixed -e VUS=64 loadtest/k6_capacity.js
//
// URLS  comma-separated gateway URLs, used round-robin (one per pod to measure scaling)
// MODE  hit    - the same prompt every time (pure cache-hit path)
//       miss   - unique prompts with Cache-Control: no-store (rate limit + routing + upstream path)
//       unique - unique prompts with the cache on (adds embedding, vector search and cache write)
//       mixed  - 60% popular repeated prompts, 40% unique (default)
import http from "k6/http";
import { check } from "k6";
import { Trend, Rate } from "k6/metrics";

const URLS = (__ENV.URLS || "http://gateway:8080").split(",");
const KEY = __ENV.KEY;
const MODE = __ENV.MODE || "mixed";
const overhead = new Trend("gateway_overhead_ms", true);
const cacheHit = new Rate("cache_hit");

const POPULAR = [
  "What is the capital of France?", "Define latency.", "Translate 'thank you' into Spanish.",
  "Is this review positive or negative: \"Great value for the price.\"", "Convert 10 km to miles.",
];

// RATE set: open model at a fixed arrival rate (latency at a sustainable load, where SLOs apply).
// RATE unset: closed model with VUS users back to back (finds the saturation point).
const RATE = Number(__ENV.RATE || 0);
const scenario = RATE
  ? { executor: "constant-arrival-rate", rate: RATE, timeUnit: "1s", duration: __ENV.DURATION || "30s",
      preAllocatedVUs: Math.max(50, RATE / 5), maxVUs: RATE * 2 }
  : { executor: "constant-vus", vus: Number(__ENV.VUS || 64), duration: __ENV.DURATION || "30s" };

export const options = {
  scenarios: { load: scenario },
  summaryTrendStats: ["avg", "p(50)", "p(95)", "p(99)", "max"],
};

export default function () {
  let prompt;
  const headers = { "content-type": "application/json", authorization: `Bearer ${KEY}` };
  if (MODE === "hit") {
    prompt = POPULAR[0];
  } else if (MODE === "miss" || MODE === "unique" || Math.random() >= 0.6) {
    prompt = `Explain step by step how to design system #${__VU}-${__ITER}-${Math.random()} with trade-offs.`;
    if (MODE === "miss") headers["cache-control"] = "no-store";
  } else {
    prompt = POPULAR[Math.floor(Math.random() * POPULAR.length)];
  }
  const url = URLS[(__VU + __ITER) % URLS.length];
  const res = http.post(`${url}/v1/chat/completions`,
    JSON.stringify({ model: "auto", messages: [{ role: "user", content: prompt }] }), { headers });
  check(res, { "status 200": (r) => r.status === 200 });
  const oh = res.headers["X-Gateway-Overhead-Ms"];
  if (oh) overhead.add(parseFloat(oh));
  cacheHit.add((res.headers["X-Gateway-Cache"] || "").startsWith("hit"));
}
