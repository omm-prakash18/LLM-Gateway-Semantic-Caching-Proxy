/* Switchyard web UI: live router panel (POST /v1/explain), gateway status, 3D hero, scroll effects.
   Plain script, no build step. Everything the page shows from the gateway is set with textContent. */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  let reducedMotion = false;
  try {
    reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  } catch (_) { /* old browsers */ }

  // ------------------------------------------------------------------ gateway status

  async function checkReady() {
    const chip = $("#gw-ready");
    if (!chip) return;
    const text = $(".status-text", chip);
    try {
      const res = await fetch("/readyz", { cache: "no-store" });
      const body = await res.json().catch(() => ({}));
      if (res.ok) {
        chip.classList.add("is-live");
        const providers = Array.isArray(body.providers) ? body.providers : [];
        text.textContent = providers.length ? "Live · " + providers.join(" · ") : "Live";
      } else {
        chip.classList.add("is-down");
        text.textContent = "Gateway not ready: " + (body.status || res.status);
      }
    } catch (_) {
      chip.classList.add("is-down");
      text.textContent = "Gateway unreachable";
    }
  }

  // ------------------------------------------------------------------ live router

  const KEY_STORE = "switchyard.gatewayKey";
  const keyStore = {
    get() {
      try { return window.sessionStorage.getItem(KEY_STORE) || ""; } catch (_) { return ""; }
    },
    set(value) {
      try {
        if (value) window.sessionStorage.setItem(KEY_STORE, value);
        else window.sessionStorage.removeItem(KEY_STORE);
      } catch (_) { /* storage blocked: the key just isn't remembered */ }
    },
  };

  const REASONS = { context_length: "prompt too long for a smaller tier", tenant_min_tier: "tenant minimum tier" };
  const TIERS = ["small", "medium", "frontier"];

  function initRouter() {
    const form = $("#gw-form");
    if (!form) return;
    const el = {
      prompt: $("#gw-prompt"),
      key: $("#gw-key"),
      send: $("#gw-send"),
      status: $("#gw-status"),
      cachePill: $("#gw-cache-pill"),
      simFill: $("#gw-sim-fill"),
      simMark: $("#gw-sim-mark"),
      simText: $("#gw-sim-text"),
      thresholdText: $("#gw-threshold-text"),
      scoreStage: $("#gw-score-stage"),
      scoreText: $("#gw-score-text"),
      marker: $("#gw-score-marker"),
      reasons: $("#gw-reasons"),
      hit: $("#gw-hit"),
      tiers: $("#gw-tiers"),
      headers: $("#gw-headers"),
      answer: $("#gw-answer"),
      answerText: $("#gw-answer-text"),
      answerMeta: $("#gw-answer-meta"),
      chips: $$(".chip[data-prompt]"),
      zones: { small: $("#gw-zone-small"), medium: $("#gw-zone-medium"), frontier: $("#gw-zone-frontier") },
      legend: { small: $("#gw-zl-small"), medium: $("#gw-zl-medium"), frontier: $("#gw-zl-frontier") },
    };
    let inflight = null;
    let timer = 0;
    let needsKey = false; // the gateway said 401 and no key has been typed since: stop calling it
    el.summary = $("#gw-summary");

    el.key.value = keyStore.get();

    const authHeaders = () => {
      const key = el.key.value.trim();
      return key ? { authorization: "Bearer " + key } : {};
    };
    const requestBody = (text, extra) =>
      JSON.stringify(Object.assign({ model: "auto", messages: [{ role: "user", content: text }] }, extra || {}));

    function setStatus(message, isError) {
      el.status.textContent = message;
      el.status.classList.toggle("is-error", Boolean(isError));
    }

    function syncChips() {
      const current = el.prompt.value.trim();
      el.chips.forEach((chip) => chip.setAttribute("aria-pressed", String(chip.dataset.prompt === current)));
    }

    async function errorMessage(res) {
      el.key.classList.toggle("needs-key", res.status === 401);
      if (res.status === 401) return "Add a valid gateway key to use the live router.";
      if (res.status === 429) {
        const after = res.headers.get("retry-after");
        return "Rate limited" + (after ? ", try again in " + after + " s." : ".");
      }
      let message = "";
      try {
        const body = await res.json();
        message = (body && body.error && body.error.message) || "";
      } catch (_) { /* not JSON */ }
      return message || "The gateway answered " + res.status + ".";
    }

    function setZone(tier, fraction) {
      const grow = String(Math.max(0.5, fraction * 100));
      el.zones[tier].style.flexGrow = grow;
      el.legend[tier].style.flexGrow = grow;
    }

    function renderHeaders(headers, res) {
      el.headers.replaceChildren();
      const rows = Object.entries(headers || {});
      const remaining = res.headers.get("x-ratelimit-remaining-requests");
      if (remaining !== null) rows.push(["x-ratelimit-remaining-requests", remaining]);
      rows.forEach(([name, value]) => {
        const row = document.createElement("div");
        const k = document.createElement("span");
        const v = document.createElement("span");
        k.className = "hdr-k";
        v.className = "hdr-v" + (name === "x-gateway-cache" || name === "x-gateway-route" ? " is-key" : "");
        k.textContent = name + ":";
        v.textContent = String(value);
        row.append(k, " ", v);
        el.headers.append(row);
      });
    }

    function render(data, res) {
      const cache = data.cache;
      const route = data.route;
      const routing = data.routing;
      const hit = Boolean(cache && cache.status === "hit");
      const headers = data.headers || {};

      // 1. cache
      el.cachePill.textContent = cache ? headers["x-gateway-cache"] || cache.status : "cache off";
      el.cachePill.classList.toggle("is-hit", hit);
      const hasSim = Boolean(cache && typeof cache.similarity === "number");
      const sim = hasSim ? Math.max(0, Math.min(1, cache.similarity)) : 0;
      el.simFill.style.width = (sim * 100).toFixed(1) + "%";
      el.simFill.classList.toggle("is-hit", hit);
      const threshold = cache && typeof cache.threshold === "number" ? cache.threshold : null;
      el.simMark.hidden = threshold === null;
      if (threshold !== null) el.simMark.style.left = (threshold * 100).toFixed(1) + "%";
      el.simText.textContent =
        "similarity " + (hasSim ? cache.similarity.toFixed(2) : "—") +
        (cache && typeof cache.lookup_ms === "number" ? " · " + cache.lookup_ms.toFixed(1) + " ms" : "");
      el.thresholdText.textContent = threshold !== null ? "hit at " + threshold.toFixed(2) : "no semantic layer";

      // 2. complexity
      if (routing) {
        const small = routing.small_threshold;
        const frontier = routing.frontier_threshold;
        setZone("small", small);
        setZone("medium", frontier - small);
        setZone("frontier", 1 - frontier);
        el.legend.medium.textContent = "medium · " + small.toFixed(2);
        el.legend.frontier.textContent = "frontier · " + frontier.toFixed(2);
      }
      el.scoreStage.classList.toggle("is-dim", hit || !route);
      if (route && typeof route.score === "number") {
        el.marker.hidden = false;
        el.marker.style.left = (Math.max(0, Math.min(1, route.score)) * 100).toFixed(1) + "%";
        el.scoreText.textContent = route.score.toFixed(2) + " · " + route.source;
      } else {
        el.marker.hidden = true;
        el.scoreText.textContent = hit ? "skipped" : route ? route.source : "not routed";
      }

      // 3. decision
      el.hit.hidden = !hit;
      el.tiers.hidden = hit;
      $$(".tier", el.tiers).forEach((tile) => {
        const tier = tile.dataset.tier;
        const targets = (routing && routing.tiers && routing.tiers[tier]) || [];
        $(".tier-model", tile).textContent = targets.length
          ? targets[0] + (targets.length > 1 ? "  +" + (targets.length - 1) : "")
          : "not configured";
        tile.classList.toggle("is-active", !hit && Boolean(route) && route.tier === tier);
      });
      el.reasons.textContent =
        route && route.reasons && route.reasons.length
          ? "moved up: " + route.reasons.map((r) => REASONS[r] || r).join(", ")
          : "";

      renderHeaders(headers, res);

      // One sentence first, so the meters and headers read as detail.
      let sentence;
      if (hit) {
        sentence = "Answered from the cache " +
          (cache.layer === "exact" ? "(the same prompt was asked before)" : "(a prompt with the same meaning was asked before)") +
          ". No model would be called and it costs no tokens.";
      } else if (route) {
        const target = (data.chain && data.chain[0]) || "the first model in that tier";
        const why = route.reasons && route.reasons.length ? ", moved up because of the " + route.reasons.map((r) => REASONS[r] || r).join(" and ") : "";
        sentence = (typeof route.score === "number" ? "Complexity " + route.score.toFixed(2) + ": " : "") +
          "goes to the " + route.tier + " tier" + why + ", answered by " + target + ".";
      } else if (data.chain && data.chain.length) {
        sentence = "Sent straight to " + data.chain[0] + ".";
      }
      el.summary.hidden = !sentence;
      el.summary.textContent = sentence || "";
      el.summary.classList.toggle("is-hit", hit);
    }

    async function explain() {
      syncChips();
      const text = el.prompt.value.trim();
      if (!text) {
        setStatus("Type a prompt to see where it goes.");
        return;
      }
      if (needsKey && !el.key.value.trim()) {
        setStatus("Add a gateway key to use the live router.", true);
        return;
      }
      if (inflight) inflight.abort();
      const ctrl = new AbortController();
      inflight = ctrl;
      const started = performance.now();
      try {
        const res = await fetch("/v1/explain", {
          method: "POST",
          headers: Object.assign({ "content-type": "application/json" }, authHeaders()),
          body: requestBody(text),
          signal: ctrl.signal,
          // No `cache` option on purpose: fetch's no-store/no-cache modes add a Cache-Control
          // request header, which the gateway reads as "bypass the cache" (POSTs aren't cached anyway).
        });
        if (!res.ok) {
          needsKey = res.status === 401;
          el.summary.hidden = true;
          setStatus(await errorMessage(res), true);
          return;
        }
        needsKey = false;
        el.key.classList.remove("needs-key");
        render(await res.json(), res);
        const ms = Math.round(performance.now() - started);
        setStatus("Live · explained in " + ms + " ms · no model was called");
      } catch (err) {
        if (err && err.name === "AbortError") return;
        setStatus("Could not reach the gateway.", true);
      } finally {
        if (inflight === ctrl) inflight = null;
      }
    }

    function schedule() {
      clearTimeout(timer);
      timer = setTimeout(explain, 320);
    }

    async function send(event) {
      event.preventDefault();
      const text = el.prompt.value.trim();
      if (!text) return;
      el.send.disabled = true;
      setStatus("Sending to the model…");
      try {
        const res = await fetch("/v1/chat/completions", {
          method: "POST",
          headers: Object.assign({ "content-type": "application/json" }, authHeaders()),
          body: requestBody(text, { stream: false }),
        });
        if (!res.ok) {
          setStatus(await errorMessage(res), true);
          return;
        }
        const data = await res.json();
        const choice = data && data.choices && data.choices[0];
        el.answer.hidden = false;
        el.answerText.textContent = (choice && choice.message && choice.message.content) || "(empty answer)";
        const parts = [];
        const cacheHeader = res.headers.get("x-gateway-cache");
        const target = res.headers.get("x-gateway-target");
        const overhead = res.headers.get("x-gateway-overhead-ms");
        if (cacheHeader) parts.push("cache " + cacheHeader);
        if (target) parts.push("served by " + target);
        if (overhead) parts.push("gateway overhead " + overhead + " ms");
        el.answerMeta.textContent = parts.join(" · ");
        // The answer is stored in the background; ask again so the panel shows the cache hit.
        setTimeout(explain, 400);
      } catch (_) {
        setStatus("Could not reach the gateway.", true);
      } finally {
        el.send.disabled = false;
      }
    }

    el.prompt.addEventListener("input", schedule);
    el.prompt.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        form.requestSubmit ? form.requestSubmit() : send(e);
      }
    });
    el.key.addEventListener("input", () => {
      keyStore.set(el.key.value.trim());
      schedule();
    });
    el.chips.forEach((chip) =>
      chip.addEventListener("click", () => {
        el.prompt.value = chip.dataset.prompt;
        el.answer.hidden = true;
        explain();
      })
    );
    form.addEventListener("submit", send);
    explain();
  }

  // ------------------------------------------------------------------ 3D hero

  function initScene() {
    const T = window.THREE;
    const canvas = $("[data-stage-canvas]");
    if (!T || !T.WebGLRenderer || !canvas) return null;
    const box = canvas.parentElement;
    const hero = canvas.closest("[data-hero]") || box;

    let renderer;
    try {
      renderer = new T.WebGLRenderer({ canvas, antialias: true, alpha: true });
    } catch (_) {
      return null; // no WebGL: the CSS rings stay
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0x000000, 0);

    const scene = new T.Scene();
    const camera = new T.PerspectiveCamera(30, 1, 0.1, 100);
    camera.position.set(0, 0, 13);

    // Studio environment for the metal: a dark room with soft light panels.
    const pmrem = new T.PMREMGenerator(renderer);
    const envScene = new T.Scene();
    envScene.add(new T.Mesh(new T.BoxGeometry(14, 14, 14), new T.MeshBasicMaterial({ color: 0x0b0c0f, side: T.BackSide })));
    const panel = (w, h, x, y, z, k) => {
      const m = new T.Mesh(new T.PlaneGeometry(w, h), new T.MeshBasicMaterial({ color: new T.Color(k, k, k), side: T.DoubleSide }));
      m.position.set(x, y, z);
      m.lookAt(0, 0, 0);
      envScene.add(m);
    };
    panel(9, 2.2, 0, 6, 1.5, 3.4);
    panel(2.2, 8, -6, 0.5, 2.5, 1.8);
    panel(2.2, 8, 6, -0.5, -1.5, 1.1);
    panel(7, 1.2, 0, -6, 2, 0.5);
    panel(3, 3, 0, 0.5, 6.5, 0.7);
    const envRT = pmrem.fromScene(envScene, 0.04);
    scene.environment = envRT.texture;
    pmrem.dispose();

    scene.add(new T.AmbientLight(0xffffff, 0.08));
    const key = new T.DirectionalLight(0xffffff, 0.9);
    key.position.set(3, 5, 6);
    scene.add(key);

    // Three.js can't parse the oklch() token, so the scene uses the accent's sRGB hex.
    const accent = new T.Color(0xff6b2c);

    const spr = document.createElement("canvas");
    spr.width = spr.height = 64;
    const g = spr.getContext("2d");
    const grd = g.createRadialGradient(32, 32, 0, 32, 32, 32);
    grd.addColorStop(0, "rgba(255,255,255,1)");
    grd.addColorStop(0.3, "rgba(255,255,255,0.7)");
    grd.addColorStop(1, "rgba(255,255,255,0)");
    g.fillStyle = grd;
    g.fillRect(0, 0, 64, 64);
    const sprite = new T.CanvasTexture(spr);

    // Three nested gimbal rings around a polished core.
    const obj = new T.Group();
    const gOuter = new T.Group();
    const gMid = new T.Group();
    const gIn = new T.Group();
    scene.add(obj);
    obj.add(gOuter);
    gOuter.add(gMid);
    gMid.add(gIn);
    gOuter.add(new T.Mesh(new T.TorusGeometry(2.3, 0.16, 48, 240), new T.MeshStandardMaterial({ color: 0x2e3036, metalness: 1, roughness: 0.3 })));
    gMid.add(new T.Mesh(new T.TorusGeometry(1.72, 0.095, 40, 220), new T.MeshStandardMaterial({ color: 0xb9bcc4, metalness: 1, roughness: 0.18 })));
    const glowMat = new T.MeshStandardMaterial({ color: 0x140805, emissive: accent.clone(), emissiveIntensity: 0.8, metalness: 0.2, roughness: 0.45 });
    gIn.add(new T.Mesh(new T.TorusGeometry(1.2, 0.05, 32, 200), glowMat));
    const tickPts = [];
    for (let i = 0; i < 96; i++) {
      const a = (i / 96) * Math.PI * 2;
      const r1 = i % 8 === 0 ? 1.98 : 1.92;
      tickPts.push(new T.Vector3(Math.cos(a) * 1.86, Math.sin(a) * 1.86, 0));
      tickPts.push(new T.Vector3(Math.cos(a) * r1, Math.sin(a) * r1, 0));
    }
    gMid.add(new T.LineSegments(new T.BufferGeometry().setFromPoints(tickPts), new T.LineBasicMaterial({ color: 0x8e9097, transparent: true, opacity: 0.8 })));
    obj.add(new T.Mesh(new T.SphereGeometry(0.34, 48, 32), new T.MeshStandardMaterial({ color: 0x15161a, metalness: 1, roughness: 0.06 })));
    const haloMat = new T.SpriteMaterial({ map: sprite, color: accent.clone(), transparent: true, opacity: 0.5, depthWrite: false, blending: T.AdditiveBlending });
    const halo = new T.Sprite(haloMat);
    halo.scale.set(3, 3, 1);
    obj.add(halo);

    // Requests: lanes in from the left, tracks out to the tiers, cache hits loop back.
    const V = (x, y, z) => new T.Vector3(x, y, z);
    const lanes = [];
    for (let i = 0; i < 7; i++) {
      const y = -1.8 + i * 0.6;
      const z = (((i * 3) % 7) / 7) * 2.4 - 1.2;
      lanes.push(new T.QuadraticBezierCurve3(V(-12, y, z), V(-4, y * 0.15, z * 0.15), V(0, 0, 0)));
    }
    const curves = [
      new T.CatmullRomCurve3([V(0, 0, 0), V(2, -0.35, 0.3), V(5, -1.5, 0.8), V(9, -2.2, 1.2), V(13, -2.5, 1.4)]),
      new T.CatmullRomCurve3([V(0, 0, 0), V(2.4, 0.02, 0), V(5.5, 0.1, 0.1), V(9.5, 0.15, 0.2), V(13, 0.2, 0.2)]),
      new T.CatmullRomCurve3([V(0, 0, 0), V(2, 0.4, -0.3), V(5, 1.6, -0.9), V(9, 2.3, -1.4), V(13, 2.6, -1.6)]),
      new T.CatmullRomCurve3([V(0, 0, 0), V(-0.6, -0.9, 0.8), V(-2.6, -1.8, 1.5), V(-6.5, -2.3, 1.9), V(-13, -2.6, 2.2)]),
    ];
    const routeCols = [new T.Color(0xf5f5f3), new T.Color(0x9db6ff), new T.Color(0x4c7dff), accent];
    const speeds = [0.42, 0.34, 0.26, 0.6];
    const cIn = new T.Color(0xc9cbd1);
    const N = reducedMotion ? 90 : 200;
    const TRAIL = 3;
    const pos = new Float32Array(N * TRAIL * 3);
    const col = new Float32Array(N * TRAIL * 3);
    const pgeo = new T.BufferGeometry();
    const pa = new T.BufferAttribute(pos, 3);
    const ca = new T.BufferAttribute(col, 3);
    pa.setUsage(T.DynamicDrawUsage);
    ca.setUsage(T.DynamicDrawUsage);
    pgeo.setAttribute("position", pa);
    pgeo.setAttribute("color", ca);
    const points = new T.Points(pgeo, new T.PointsMaterial({ size: 0.1, map: sprite, vertexColors: true, transparent: true, depthWrite: false, blending: T.AdditiveBlending, sizeAttenuation: true }));
    points.frustumCulled = false;
    scene.add(points);

    const spawn = (p, initial) => {
      p.lane = Math.floor(Math.random() * lanes.length);
      const r = Math.random();
      p.route = r < 0.3 ? 3 : r < 0.62 ? 0 : r < 0.86 ? 1 : 2;
      p.jx = (Math.random() - 0.5) * 0.3;
      p.jy = (Math.random() - 0.5) * 0.3;
      p.jz = (Math.random() - 0.5) * 0.3;
      p.vin = 0.2 + Math.random() * 0.12;
      p.phase = 0;
      p.t = initial ? Math.random() : 0;
      if (initial && Math.random() < 0.45) p.phase = 1;
      return p;
    };
    const parts = Array.from({ length: N }, () => spawn({}, true));
    const v = new T.Vector3();
    const c = new T.Color();
    let pulse = 0;

    function simulate(dt) {
      for (let i = 0; i < parts.length; i++) {
        const p = parts[i];
        if (p.phase === 0) {
          p.t += dt * p.vin;
          if (p.t >= 1) { p.phase = 1; p.t = 0; pulse = Math.min(1, pulse + 0.08); }
        } else {
          p.t += dt * speeds[p.route];
          if (p.t >= 1) spawn(p, false);
        }
        for (let k = 0; k < TRAIL; k++) {
          const idx = (i * TRAIL + k) * 3;
          let phase = p.phase;
          let t = p.t - k * 0.012;
          if (t < 0) {
            if (phase === 1) { phase = 0; t += 1; } else { t = 0; }
          }
          let b = 1 - k / TRAIL;
          if (phase === 0) {
            lanes[p.lane].getPoint(t, v);
            const s = (1 - t) * 1.6;
            v.x += p.jx * s; v.y += p.jy * s; v.z += p.jz * s;
            c.copy(cIn);
            b *= 0.06 + 0.94 * Math.pow(t, 2.4);
          } else {
            curves[p.route].getPoint(t, v);
            const s = Math.min(1, t * 2.5) * 0.5;
            v.x += p.jx * s; v.y += p.jy * s; v.z += p.jz * s;
            c.copy(routeCols[p.route]);
            b *= p.route === 3 ? Math.pow(1 - t, 1.4) : Math.min(1, (1 - t) * 2.5);
          }
          pos[idx] = v.x; pos[idx + 1] = v.y; pos[idx + 2] = v.z;
          col[idx] = c.r * b; col[idx + 1] = c.g * b; col[idx + 2] = c.b * b;
        }
      }
      pa.needsUpdate = true;
      ca.needsUpdate = true;
    }

    const fallback = $("[data-stage-fallback]", box);
    if (fallback) fallback.hidden = true;

    const pointer = { x: 0, y: 0, tx: 0, ty: 0 };
    window.addEventListener("pointermove", (e) => {
      pointer.tx = Math.max(-1, Math.min(1, (e.clientX / (window.innerWidth || 1)) * 2 - 1));
      pointer.ty = Math.max(-1, Math.min(1, (e.clientY / (window.innerHeight || 1)) * 2 - 1));
    }, { passive: true });

    let w = 0;
    let h = 0;
    let baseZ = 13;
    let time = 0;
    let seeded = false;

    return function frame(dt) {
      const vh = window.innerHeight || 800;
      const br = box.getBoundingClientRect();
      if (br.bottom < 0 || br.top > vh) return; // off screen: skip the GPU work
      const cw = Math.max(1, canvas.clientWidth);
      const chh = Math.max(1, canvas.clientHeight);
      if (cw !== w || chh !== h) {
        w = cw;
        h = chh;
        renderer.setSize(w, h, false);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        baseZ = w / h < 1 ? 19 : 13;
      }
      const hr = hero.getBoundingClientRect();
      const prog = Math.max(0, Math.min(1, -hr.top / Math.max(1, hr.height * 0.85)));
      const settle = prog * prog * (3 - 2 * prog);
      const simDt = dt * (reducedMotion ? 0.3 : 1);
      if (simDt > 0 || !seeded) { simulate(simDt); seeded = true; }
      time += simDt;
      if (!reducedMotion) {
        const k = Math.min(1, dt * 2);
        pointer.x += (pointer.tx - pointer.x) * k;
        pointer.y += (pointer.ty - pointer.y) * k;
      }
      obj.rotation.y = -0.85 + 0.6 * settle + pointer.x * 0.16 + Math.sin(time * 0.25) * 0.05;
      obj.rotation.x = 0.16 - 0.16 * settle + pointer.y * 0.1;
      gOuter.rotation.z = time * 0.05;
      gMid.rotation.x = (1 - settle) * (0.55 + Math.sin(time * 0.4) * 0.12);
      gMid.rotation.y = (1 - settle) * 0.25;
      gIn.rotation.y = (1 - settle) * (-0.9 + Math.cos(time * 0.33) * 0.15);
      gIn.rotation.x = (1 - settle) * 0.3;
      const sc = 1 + settle * 0.08;
      obj.scale.set(sc, sc, sc);
      pulse *= Math.pow(0.1, dt);
      glowMat.emissiveIntensity = 0.72 + pulse * 0.25;
      haloMat.opacity = 0.42 + pulse * 0.3;
      camera.position.set(pointer.x * 0.6, -pointer.y * 0.4, baseZ - settle * 1.6);
      camera.lookAt(0, 0, 0);
      renderer.render(scene, camera);
    };
  }

  // ------------------------------------------------------------------ scroll effects

  function scrollEffects() {
    if (reducedMotion) return () => {};
    const layers = $$("[data-speed],[data-drift],[data-reveal],[data-hero-copy]");
    const groups = $$("[data-stagger]").map((g) => Array.from(g.children));
    const narrow = () => window.innerWidth < 640; // phones: no layer parallax, reveals only
    return function update() {
      const vh = window.innerHeight || 800;
      // Staggered reveal: each child trails the previous one by a little scroll progress.
      // Uses the `translate` property so it composes with the card tilt's `transform`.
      for (const children of groups) {
        children.forEach((child, i) => {
          const r = child.getBoundingClientRect();
          const p = Math.max(0, Math.min(1, (vh * 0.98 - r.top) / (vh * 0.28) - (i % 3) * 0.12));
          const e = 1 - Math.pow(1 - p, 3);
          child.style.opacity = e.toFixed(3);
          child.style.translate = "0 " + ((1 - e) * 20).toFixed(1) + "px";
        });
      }
      for (const el of layers) {
        if (narrow() && (el.hasAttribute("data-speed") || el.hasAttribute("data-drift"))) {
          el.style.transform = "";
          continue;
        }
        if (el.hasAttribute("data-hero-copy")) {
          const r = (el.parentElement || el).getBoundingClientRect();
          const p = Math.max(0, Math.min(1, -r.top / Math.max(1, r.height * 0.5)));
          el.style.transform = "translate3d(0," + (p * 90).toFixed(1) + "px,0)";
          el.style.opacity = Math.max(0, 1 - p * 1.25).toFixed(3);
          continue;
        }
        if (el.hasAttribute("data-reveal")) {
          const r = el.getBoundingClientRect();
          const p = Math.max(0, Math.min(1, (vh * 0.98 - r.top) / (vh * 0.3)));
          const e = 1 - Math.pow(1 - p, 3);
          el.style.opacity = e.toFixed(3);
          el.style.transform = "translate3d(0," + ((1 - e) * 36).toFixed(1) + "px,0)";
          continue;
        }
        const host = el.parentElement;
        if (!host) continue;
        const r = host.getBoundingClientRect();
        if (r.bottom < -300 || r.top > vh + 300) continue;
        const d = Math.max(-vh, Math.min(vh, r.top + r.height / 2 - vh / 2));
        const speed = el.getAttribute("data-speed");
        el.style.transform = speed !== null
          ? "translate3d(0," + (-d * parseFloat(speed)).toFixed(1) + "px,0)"
          : "translate3d(" + (d * parseFloat(el.getAttribute("data-drift"))).toFixed(1) + "px,0,0)";
      }
    };
  }

  // ------------------------------------------------------------------ request flowing through the stops

  /* While the "How it works" grid is on screen, a request walks the six stops: first a cache miss
     that goes all the way to stop 6, then a repeat that is answered at stop 3. Hovering the grid
     hands control to the visitor; leaving it resumes the loop. */
  function initStepsFlow() {
    const grid = $(".steps");
    const steps = $$(".steps .step");
    const legend = $("[data-flow-legend]");
    if (!grid || steps.length !== 6 || reducedMotion) return;
    const label = legend && $("[data-flow-label]", legend);
    const names = steps.map((s) => $(".h3", s).textContent);
    const RUNS = [
      { kind: "First request · cache miss", path: [0, 1, 2, 3, 4, 5], hitAt: -1 },
      { kind: "Same prompt again · cache hit", path: [0, 1, 2], hitAt: 2 },
    ];
    let run = 0;
    let pos = -1;
    let timer = 0;
    let visible = false;
    let hovering = false;

    const clear = () => steps.forEach((s) => s.classList.remove("is-active", "is-done", "is-hit"));

    function tick() {
      const r = RUNS[run];
      pos += 1;
      if (pos >= r.path.length) {
        // pause on the finished run, then start the next one
        run = (run + 1) % RUNS.length;
        pos = -1;
        timer = setTimeout(() => { clear(); tick(); }, 1600);
        return;
      }
      clear();
      r.path.slice(0, pos).forEach((i) => steps[i].classList.add("is-done"));
      const current = steps[r.path[pos]];
      current.classList.add("is-active");
      const exiting = r.hitAt === r.path[pos];
      if (exiting) current.classList.add("is-hit");
      if (label) {
        label.textContent = r.kind + " → stop " + (r.path[pos] + 1) + ", " + names[r.path[pos]] +
          (exiting ? " (answered from cache)" : "");
      }
      timer = setTimeout(tick, 950);
    }

    function sync() {
      clearTimeout(timer);
      if (visible && !hovering) {
        if (legend) legend.hidden = false;
        pos = -1;
        tick();
      } else {
        clear();
        if (legend && hovering) legend.hidden = true;
      }
    }

    grid.addEventListener("pointerenter", () => { hovering = true; sync(); });
    grid.addEventListener("pointerleave", () => { hovering = false; sync(); });
    if ("IntersectionObserver" in window) {
      new IntersectionObserver((entries) => {
        visible = entries.some((e) => e.isIntersecting);
        sync();
        // Any overlap with the middle band of the screen: works even when the stacked grid
        // (phones) is taller than the viewport, where a ratio threshold could never be met.
      }, { threshold: 0, rootMargin: "-25% 0px -25% 0px" }).observe(grid);
    } else {
      visible = true;
      sync();
    }
  }

  // ------------------------------------------------------------------ nav: show where you are

  function initScrollSpy() {
    const links = $$(".nav-links a[href^='#']");
    const sections = links.map((a) => $(a.getAttribute("href"))).filter(Boolean);
    if (!sections.length || !("IntersectionObserver" in window)) return;
    const visible = new Map();
    const update = () => {
      let best = null;
      sections.forEach((s) => { if (visible.get(s) && (!best || visible.get(s) > visible.get(best))) best = s; });
      links.forEach((a) => {
        const on = best !== null && a.getAttribute("href") === "#" + best.id;
        a.classList.toggle("is-current", on);
        if (on) a.setAttribute("aria-current", "location");
        else a.removeAttribute("aria-current");
      });
    };
    const io = new IntersectionObserver((entries) => {
      entries.forEach((e) => visible.set(e.target, e.isIntersecting ? e.intersectionRatio : 0));
      update();
    }, { threshold: [0, 0.15, 0.3, 0.5, 0.75], rootMargin: "-64px 0px -35% 0px" });
    sections.forEach((s) => io.observe(s));
  }

  // ------------------------------------------------------------------ copy the quickstart commands

  function initCopy() {
    const button = $("#gw-copy-terminal");
    const pre = $("#gw-terminal");
    if (!button || !pre) return;
    button.addEventListener("click", async () => {
      // Only the command lines (drop comments and the "$ " prompts) so it pastes straight into a shell.
      const commands = pre.textContent
        .split("\n")
        .filter((line) => line.trim() && !line.trim().startsWith("#"))
        .map((line) => line.replace(/^\$ /, ""))
        .join("\n");
      try {
        await navigator.clipboard.writeText(commands);
        button.textContent = "Copied ✓";
      } catch (_) {
        button.textContent = "Copy blocked: select the text";
      }
      setTimeout(() => { button.textContent = "Copy commands"; }, 1800);
    });
  }

  // ------------------------------------------------------------------ card tilt

  function initTilt() {
    let fine = false;
    try { fine = window.matchMedia("(hover: hover) and (pointer: fine)").matches; } catch (_) { /* old browsers */ }
    if (!fine || reducedMotion) return;
    const MAX = 5; // degrees: enough to feel physical, not enough to distract
    $$("[data-tilt]").forEach((card) => {
      let frame = 0;
      card.addEventListener("pointermove", (e) => {
        const r = card.getBoundingClientRect();
        const x = (e.clientX - r.left) / r.width - 0.5;
        const y = (e.clientY - r.top) / r.height - 0.5;
        cancelAnimationFrame(frame);
        frame = requestAnimationFrame(() => {
          card.classList.add("is-tilting");
          card.style.transform =
            "perspective(1000px) rotateX(" + (-y * MAX).toFixed(2) + "deg) rotateY(" + (x * MAX).toFixed(2) + "deg)";
        });
      });
      card.addEventListener("pointerleave", () => {
        cancelAnimationFrame(frame);
        card.classList.remove("is-tilting");
        card.style.transform = "";
      });
    });
  }

  // Skip the WebGL hero on low-power devices and data-saver connections; the CSS rings stay.
  function canAfford3D() {
    const cores = navigator.hardwareConcurrency || 8;
    const saveData = Boolean(navigator.connection && navigator.connection.saveData);
    return cores > 2 && !saveData;
  }

  // ------------------------------------------------------------------ boot

  function start() {
    checkReady();
    initRouter();
    initTilt();
    initStepsFlow();
    initScrollSpy();
    initCopy();
    let scene = null;
    if (canAfford3D()) {
      try { scene = initScene(); } catch (err) { console.warn("3D hero disabled:", err); }
    }
    const effects = scrollEffects();
    let last = 0;
    const tick = (now) => {
      requestAnimationFrame(tick);
      const dt = last ? Math.min(0.05, (now - last) / 1000) : 0.016;
      last = now;
      effects();
      if (scene) {
        try { scene(dt); } catch (err) { console.warn("3D hero stopped:", err); scene = null; }
      }
    };
    requestAnimationFrame(tick);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
