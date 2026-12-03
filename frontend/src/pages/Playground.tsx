import { useEffect, useRef, useState } from "react";
import { NO_GATEWAY, chat, listModels, type ChatResult, type ModelInfo } from "../api";
import { Chip, CopyButton, FormSection, Hint, cacheTone, fmtMs } from "../ui";
import { devDefaults } from "../settings";
import { keyProblem, maskKey } from "../keys";

interface Run {
  id: number;
  prompt: string;
  model: string;
  text: string;
  pending: boolean;
  result?: ChatResult;
  error?: string;
  keyUsed?: string; // masked, to show which key a rejected request carried
}


const PRESETS: { label: string; prompt: string }[] = [
  { label: "Simple question", prompt: "What is the capital of France?" },
  { label: "Paraphrase of it", prompt: "what is the capital of  France?" },
  { label: "Complex task", prompt: "Design a multi-region payment ledger with exactly-once semantics. Explain the failure modes and the trade-offs step by step." },
  { label: "Contains PII", prompt: "My email is jane.doe@example.com and my card is 4111 1111 1111 1111. Which plan am I on?" },
];

const JAEGER = "http://localhost:16686/trace/";

export default function Playground({ apiKey, onApiKey, gatewayUp = true }: { apiKey: string; onApiKey: (k: string) => void; gatewayUp?: boolean }) {
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [model, setModel] = useState("auto");
  const [prompt, setPrompt] = useState(PRESETS[0].prompt);
  const [system, setSystem] = useState("");
  const [stream, setStream] = useState(true);
  const [bypassCache, setBypassCache] = useState(false);
  const [timeoutS, setTimeoutS] = useState("");
  const [runs, setRuns] = useState<Run[]>([]);
  const [modelsError, setModelsError] = useState<string>();
  const nextId = useRef(1);

  useEffect(() => {
    listModels().then(setModels).catch((e) => setModelsError(String(e.message ?? e)));
  }, []);

  const patch = (id: number, p: Partial<Run>) =>
    setRuns((rs) => rs.map((r) => (r.id === id ? { ...r, ...p } : r)));

  async function send(times = 1, text = prompt, useModel = model, skipCache = bypassCache) {
    for (let i = 0; i < times; i++) {
      const id = nextId.current++;
      setRuns((rs) => [{ id, prompt: text, model: useModel, text: "", pending: true, keyUsed: maskKey(apiKey) }, ...rs]);
      try {
        const result = await chat({
          apiKey,
          model: useModel,
          prompt: text,
          system: system || undefined,
          stream,
          bypassCache: skipCache,
          timeoutS: timeoutS ? Number(timeoutS) : undefined,
          onText: (text) => patch(id, { text }),
        });
        patch(id, { pending: false, result, text: result.text, error: result.error });
      } catch (e: any) {
        patch(id, { pending: false, error: e?.message ?? String(e) });
      }
    }
  }

  /** One step of the guided tour: load a preset prompt, route with "auto", send it. Steps that show
   *  routing skip the cache, so they demonstrate the router even if the prompt was asked before. */
  const tour = (p: string, skipCache: boolean) => {
    setPrompt(p);
    setModel("auto");
    send(1, p, "auto", skipCache);
  };
  const canSend = Boolean(prompt.trim() && apiKey && gatewayUp);
  const busy = runs.some((r) => r.pending);

  const routed = models.filter((m) => m.owned_by === "gateway-router");
  const direct = models.filter((m) => m.owned_by !== "gateway-router");

  return (
    <div className="playground">
      <section className="panel controls" aria-label="Request">
        <div className="panel-head">
          <h2>Request</h2>
          <span className="panel-meta mono">POST /v1/chat/completions</span>
        </div>

        <FormSection step={1} title="Connection">
        <label className="field">
          <span>API key</span>
          <input id="api-key" className="mono" value={apiKey} onChange={(e) => onApiKey(e.target.value.trim())} />
          <small>{devDefaults
            ? "Dev keys: sk-gw-dev-demo (600/min), sk-gw-dev-batch, sk-gw-dev-loadtest"
            : "A gateway key from Tenants & keys. It stays in this browser."}</small>
          {keyProblem(apiKey) && <small className="warn-text" role="alert">{keyProblem(apiKey)}</small>}
        </label>
        </FormSection>

        <FormSection step={2} title="Model & options">
        <label className="field">
          <span>Model</span>
          <select id="model" value={model} onChange={(e) => setModel(e.target.value)}>
            <optgroup label="Routed by the gateway">
              {(routed.length ? routed : [{ id: "auto", owned_by: "gateway-router" }]).map((m) => (
                <option key={m.id} value={m.id}>{m.id}</option>
              ))}
            </optgroup>
            {direct.length > 0 && (
              <optgroup label="A specific provider model">
                {direct.map((m) => (
                  <option key={m.id} value={m.id}>{m.id}</option>
                ))}
              </optgroup>
            )}
          </select>
          {modelsError && <small className="warn-text">Couldn't load models: {modelsError}</small>}
        </label>

        <div className="toggles">
          <label className="check">
            <input id="stream" type="checkbox" checked={stream} onChange={(e) => setStream(e.target.checked)} />
            Stream the answer
          </label>
          <label className="check">
            <input id="bypass" type="checkbox" checked={bypassCache} onChange={(e) => setBypassCache(e.target.checked)} />
            Skip the cache
          </label>
          <label className="field inline">
            <span>Timeout (s)</span>
            <input id="timeout" type="number" min="0.05" step="0.05" placeholder="none" value={timeoutS}
                   onChange={(e) => setTimeoutS(e.target.value)} />
          </label>
        </div>

        </FormSection>

        <FormSection step={3} title="Prompt">
        <label className="field">
          <span>System prompt <em>(optional)</em></span>
          <input id="system" value={system} onChange={(e) => setSystem(e.target.value)} placeholder="You are a helpful assistant." />
        </label>

        <div className="presets" role="group" aria-label="Example prompts">
          {PRESETS.map((p) => (
            <button key={p.label} type="button" className={prompt === p.prompt ? "preset active" : "preset"}
                    aria-pressed={prompt === p.prompt} onClick={() => setPrompt(p.prompt)}>
              {p.label}
            </button>
          ))}
        </div>

        <label className="field">
          <span>Prompt</span>
          <textarea id="prompt" rows={5} value={prompt} onChange={(e) => setPrompt(e.target.value)}
                    aria-describedby="prompt-help"
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && canSend) {
                        e.preventDefault();
                        send(1);
                      }
                    }} />
          <small id="prompt-help">Press <kbd>Ctrl</kbd> + <kbd>Enter</kbd> to send.</small>
        </label>
        </FormSection>

        <div className="actions actions-bar">
          <button type="button" className="primary" disabled={!canSend} onClick={() => send(1)}>
            {busy ? "Sending…" : "Send"}
          </button>
          <button type="button" disabled={!canSend} onClick={() => send(2)}
                  title="Sends the same prompt twice: the second answer should come from the cache">
            Send twice
          </button>
          {runs.length > 0 && (
            <button type="button" className="ghost" onClick={() => setRuns([])}>Clear</button>
          )}
        </div>
        {!gatewayUp && (
          <div className="offline-note" role="status">
            <b>No gateway connected.</b> This copy of the console has no gateway behind it, so requests
            can't be sent from here. Run the stack locally and open <code>localhost:8080</code>, or connect a
            public gateway to this deployment.
          </div>
        )}
        {gatewayUp && !apiKey && <p className="warn-text small">Add an API key in step 1 to send requests.</p>}
      </section>

      <section className="runs" aria-label="Responses">
        <div className="runs-head">
          <h2>Responses</h2>
          <span className="count-badge">{runs.length}</span>
        </div>
        {runs.length === 0 && (
          <div className="empty panel">
            <div className="empty-art" aria-hidden="true">
              <svg width="40" height="40" viewBox="0 0 24 24" fill="none"><path d="M2 12h7M9 12c4.5 0 5-7 13-7M9 12h13M9 12c4.5 0 5 7 13 7" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" /></svg>
            </div>
            <h3>No requests yet</h3>
            <p>
              Start with the guided tour below: each step sends a real request through the gateway, and its
              result card shows whether the answer came from the cache, which tier answered, and how long the
              gateway itself took.
            </p>
          </div>
        )}
        <div className="panel tour-panel" aria-label="Guided tour">
          <p className="tour-title">Guided tour</p>
          <ol className="tour">
              <li>
                <button type="button" className="tour-step" disabled={!apiKey || !gatewayUp} onClick={() => tour(PRESETS[0].prompt, true)}>
                  <span className="tour-num">1</span>
                  <span><b>Ask a simple question</b><small>Skips the cache to show routing: the small, cheap tier.</small></span>
                </button>
              </li>
              <li>
                <button type="button" className="tour-step" disabled={!apiKey || !gatewayUp} onClick={() => tour(PRESETS[0].prompt, false)}>
                  <span className="tour-num">2</span>
                  <span><b>Ask it again</b><small>Answered from the cache. No model call.</small></span>
                </button>
              </li>
              <li>
                <button type="button" className="tour-step" disabled={!apiKey || !gatewayUp} onClick={() => tour(PRESETS[2].prompt, true)}>
                  <span className="tour-num">3</span>
                  <span><b>Try a complex task</b><small>Skips the cache: scored as hard, sent to the frontier tier.</small></span>
                </button>
              </li>
          </ol>
        </div>
        {runs.map((run) => (
          <RunCard key={run.id} run={run} onApiKey={onApiKey} />
        ))}
      </section>
    </div>
  );
}

function RunCard({ run, onApiKey }: { run: Run; onApiKey: (k: string) => void }) {
  const m = run.result?.meta;
  const tier = m?.route?.match(/tier=(\w+)/)?.[1];
  const score = m?.route?.match(/score=([\d.]+)/)?.[1];
  const source = m?.route?.match(/src=(\w+)/)?.[1];
  const status = m?.status;
  return (
    <RunBody run={run} m={m} tier={tier} score={score} source={source} status={status} onApiKey={onApiKey} />
  );
}

/** One sentence that says what happened, so the chips and numbers below read as detail. */
function summarize(run: Run, m: ChatResult["meta"] | undefined, tier?: string): string {
  if (run.pending) return "Waiting for the gateway…";
  if (!m) return run.error ? "The request failed before the gateway answered." : "";
  if (m.status === 429) return "Rate limited: this key has used its requests or tokens for the minute.";
  if (m.status === 401) {
    return run.error?.startsWith("missing")
      ? "No API key was sent. Add one in step 1."
      : `The gateway doesn't recognize the API key ${run.keyUsed ?? ""}.`;
  }
  if (m.status === 403) return `The key ${run.keyUsed ?? ""} is valid, but its tenant is disabled.`;
  if (run.error === NO_GATEWAY) return NO_GATEWAY;
  if (m.status >= 400) return `The gateway answered ${m.status}${run.error ? `: ${run.error}` : "."}`;
  const took = m.overheadMs !== undefined ? ` The gateway added ${fmtMs(m.overheadMs)}.` : "";
  if (m.cache?.startsWith("hit")) return `Answered from the cache, so no model was called.${took}`;
  if (tier) return `Routed to the ${tier} tier and answered by ${m.target ?? "a model"}.${took}`;
  return `Answered by ${m.target ?? "the requested model"}.${took}`;
}

function curlFor(run: Run): string {
  const body = JSON.stringify({ model: run.model, messages: [{ role: "user", content: run.prompt }] });
  return [
    `curl ${window.location.origin}/v1/chat/completions \\`,
    `  -H "authorization: Bearer $GATEWAY_KEY" \\`,
    `  -H "content-type: application/json" \\`,
    `  -d '${body.replace(/'/g, "'\\''")}'`,
  ].join("\n");
}

function RunBody({ run, m, tier, score, source, status, onApiKey }: {
  run: Run; m: ChatResult["meta"] | undefined; tier?: string; score?: string; source?: string; status?: number;
  onApiKey: (k: string) => void;
}) {
  return (
    <article className={`panel run ${run.error ? "has-error" : ""}`}>
      <header className="run-head">
        <p className="run-prompt">{run.prompt}</p>
        <span className="mono muted">{run.model}</span>
      </header>

      <p className={`run-summary ${m?.cache?.startsWith("hit") ? "is-hit" : ""} ${run.error ? "is-error" : ""}`}>
        {summarize(run, m, tier)}
      </p>

      <div className="answer">
        {run.text || (run.pending ? <span className="muted">Waiting for the first token…</span> : null)}
        {run.pending && <span className="caret" aria-hidden="true" />}
      </div>
      {run.error && <p className="error-text">{status ? `${status} · ` : ""}{run.error}</p>}
      {(status === 401 || status === 403) && <KeyHelp status={status} onApiKey={onApiKey} />}

      {m && (
        <>
          <div className="chips">
            {status !== undefined && <Chip tone={status < 400 ? "good" : "bad"}>HTTP {status}</Chip>}
            {m.cache && (
              <Chip tone={cacheTone(m.cache)}>
                cache {m.cache}
                {m.similarity !== undefined && ` · ${m.similarity.toFixed(3)}`}
              </Chip>
            )}
            {tier && <Chip tone={tier === "small" ? "good" : tier === "frontier" ? "accent" : "neutral"}>
              tier {tier}{score && ` · ${Number(score).toFixed(2)}`}{source && ` · ${source}`}
            </Chip>}
            {m.target && <Chip>served by {m.target}</Chip>}
            {m.pii && <Chip tone="warn">PII {m.pii}</Chip>}
            <Hint label="What do these tags mean?">
              <b>cache hit-exact</b>: the same prompt was answered before. <b>hit-semantic</b>: a prompt with
              the same meaning was. <b>miss</b>: a model was called and the answer is now cached.{" "}
              <b>tier</b>: how hard the router judged the prompt (0 = easy, 1 = hard) and which tier it picked.{" "}
              <b>served by</b>: the provider model that answered.
            </Hint>
          </div>

          <dl className="metrics">
            <div>
              <dt>Gateway overhead <Hint>Time the gateway itself added: auth, rate limit, cache lookup and routing. The target is under 15 ms on a cache miss.</Hint></dt>
              <dd>{m.overheadMs !== undefined ? fmtMs(m.overheadMs) : "–"}</dd>
            </div>
            <div>
              <dt>First token <Hint>How long until the first word arrived. With streaming on, this is what a user waits before text starts to appear.</Hint></dt>
              <dd>{m.firstTokenMs !== undefined ? fmtMs(m.firstTokenMs) : "–"}</dd>
            </div>
            <div>
              <dt>Total <Hint>The whole round trip measured in this browser, including the model's time.</Hint></dt>
              <dd>{fmtMs(m.latencyMs)}</dd>
            </div>
            <div>
              <dt>Tokens in / out <Hint>Prompt and answer size in tokens, which is what providers bill for. A cache hit costs no tokens.</Hint></dt>
              <dd>{run.result?.usage ? `${run.result.usage.prompt} / ${run.result.usage.completion}` : "–"}</dd>
            </div>
            <div>
              <dt>Quota left <Hint>Requests this key may still send in the current minute before the gateway answers 429.</Hint></dt>
              <dd>{m.remainingRequests !== undefined ? `${m.remainingRequests.toLocaleString()} req` : "–"}</dd>
            </div>
          </dl>

          <footer className="run-foot mono">
            {m.attempts && <span title="Retry / fallback path">path {m.attempts}</span>}
            {m.traceId && (
              <a href={`${JAEGER}${m.traceId}`} target="_blank" rel="noreferrer">trace {m.traceId.slice(0, 12)}…</a>
            )}
            {m.requestId && <span>request {m.requestId.slice(0, 12)}</span>}
            <span className="run-foot-actions">
              {run.text && <CopyButton text={run.text} label="Copy answer" />}
              <CopyButton text={curlFor(run)} label="Copy as curl" />
            </span>
          </footer>
        </>
      )}
    </article>
  );
}

/** What to do about a rejected key, right where the error is shown. */
function KeyHelp({ status, onApiKey }: { status: number; onApiKey: (k: string) => void }) {
  if (status === 403) {
    return (
      <div className="key-help" role="note">
        <p>Turn the tenant back on in <a href="#tenants">Tenants &amp; keys</a> (Enabled), or use a key of another tenant.</p>
      </div>
    );
  }
  return (
    <div className="key-help" role="note">
      <p>Common reasons:</p>
      <ul>
        <li>The key was copied from the keys table, which shows only its first characters.</li>
        <li>The key was revoked, or belongs to a different gateway or database.</li>
        <li>A typo, or the admin token pasted in place of an API key.</li>
      </ul>
      <div className="actions">
        {devDefaults && (
          <button type="button" className="primary" onClick={() => onApiKey("sk-gw-dev-demo")}>
            Use the dev key (sk-gw-dev-demo)
          </button>
        )}
        <a className="button-link" href="#tenants">Create a new key in Tenants &amp; keys</a>
      </div>
    </div>
  );
}
