import { useEffect, useRef, useState } from "react";
import { chat, listModels, type ChatResult, type ModelInfo } from "../api";
import { Chip, FormSection, cacheTone, fmtMs } from "../ui";

interface Run {
  id: number;
  prompt: string;
  model: string;
  text: string;
  pending: boolean;
  result?: ChatResult;
  error?: string;
}

const PRESETS: { label: string; prompt: string }[] = [
  { label: "Simple question", prompt: "What is the capital of France?" },
  { label: "Paraphrase of it", prompt: "what is the capital of  France?" },
  { label: "Complex task", prompt: "Design a multi-region payment ledger with exactly-once semantics. Explain the failure modes and the trade-offs step by step." },
  { label: "Contains PII", prompt: "My email is jane.doe@example.com and my card is 4111 1111 1111 1111. Which plan am I on?" },
];

const JAEGER = "http://localhost:16686/trace/";

export default function Playground({ apiKey, onApiKey }: { apiKey: string; onApiKey: (k: string) => void }) {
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

  async function send(times = 1) {
    for (let i = 0; i < times; i++) {
      const id = nextId.current++;
      setRuns((rs) => [{ id, prompt, model, text: "", pending: true }, ...rs]);
      try {
        const result = await chat({
          apiKey,
          model,
          prompt,
          system: system || undefined,
          stream,
          bypassCache,
          timeoutS: timeoutS ? Number(timeoutS) : undefined,
          onText: (text) => patch(id, { text }),
        });
        patch(id, { pending: false, result, text: result.text, error: result.error });
      } catch (e: any) {
        patch(id, { pending: false, error: e?.message ?? String(e) });
      }
    }
  }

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
          <small>Dev keys: sk-gw-dev-demo (600/min), sk-gw-dev-batch, sk-gw-dev-loadtest</small>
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
          <textarea id="prompt" rows={5} value={prompt} onChange={(e) => setPrompt(e.target.value)} />
        </label>
        </FormSection>

        <div className="actions actions-bar">
          <button type="button" className="primary" disabled={!prompt.trim() || !apiKey} onClick={() => send(1)}>
            Send
          </button>
          <button type="button" disabled={!prompt.trim() || !apiKey} onClick={() => send(2)}
                  title="Sends the same prompt twice: the second answer should come from the cache">
            Send twice
          </button>
          {runs.length > 0 && (
            <button type="button" className="ghost" onClick={() => setRuns([])}>Clear</button>
          )}
        </div>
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
              Send a prompt to see how the gateway handles it: whether it came from the cache, which tier
              and model answered, how long the gateway itself took, and the trace in Jaeger. Try{" "}
              <b>Send twice</b> to watch the second answer come back from the cache.
            </p>
          </div>
        )}
        {runs.map((run) => (
          <RunCard key={run.id} run={run} />
        ))}
      </section>
    </div>
  );
}

function RunCard({ run }: { run: Run }) {
  const m = run.result?.meta;
  const tier = m?.route?.match(/tier=(\w+)/)?.[1];
  const score = m?.route?.match(/score=([\d.]+)/)?.[1];
  const source = m?.route?.match(/src=(\w+)/)?.[1];
  const status = m?.status;
  return (
    <article className={`panel run ${run.error ? "has-error" : ""}`}>
      <header className="run-head">
        <p className="run-prompt">{run.prompt}</p>
        <span className="mono muted">{run.model}</span>
      </header>

      <div className="answer">
        {run.text || (run.pending ? <span className="muted">Waiting for the first token…</span> : null)}
        {run.pending && <span className="caret" aria-hidden="true" />}
      </div>
      {run.error && <p className="error-text">{status ? `${status} · ` : ""}{run.error}</p>}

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
          </div>

          <dl className="metrics">
            <div><dt>Gateway overhead</dt><dd>{m.overheadMs !== undefined ? fmtMs(m.overheadMs) : "–"}</dd></div>
            <div><dt>First token</dt><dd>{m.firstTokenMs !== undefined ? fmtMs(m.firstTokenMs) : "–"}</dd></div>
            <div><dt>Total</dt><dd>{fmtMs(m.latencyMs)}</dd></div>
            <div>
              <dt>Tokens in / out</dt>
              <dd>{run.result?.usage ? `${run.result.usage.prompt} / ${run.result.usage.completion}` : "–"}</dd>
            </div>
            <div>
              <dt>Quota left</dt>
              <dd>{m.remainingRequests !== undefined ? `${m.remainingRequests.toLocaleString()} req` : "–"}</dd>
            </div>
          </dl>

          <footer className="run-foot mono">
            {m.attempts && <span title="Retry / fallback path">path {m.attempts}</span>}
            {m.traceId && (
              <a href={`${JAEGER}${m.traceId}`} target="_blank" rel="noreferrer">trace {m.traceId.slice(0, 12)}…</a>
            )}
            {m.requestId && <span>request {m.requestId.slice(0, 12)}</span>}
          </footer>
        </>
      )}
    </article>
  );
}
