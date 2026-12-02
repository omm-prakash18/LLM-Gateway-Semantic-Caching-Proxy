// Incremental parser for the gateway's Server-Sent Events stream (OpenAI chunk format).
// Pure and stateful per stream, so it can be unit-tested without a network.

export type StreamEvent =
  | { kind: "delta"; text: string }
  | { kind: "usage"; prompt: number; completion: number }
  | { kind: "finish"; reason: string }
  | { kind: "error"; message: string; type?: string }
  | { kind: "done" };

export class SSEParser {
  private buffer = "";

  /** Feed raw text from the network; returns the events completed by this chunk. */
  push(text: string): StreamEvent[] {
    this.buffer += text.replace(/\r\n/g, "\n");
    const events: StreamEvent[] = [];
    let boundary: number;
    while ((boundary = this.buffer.indexOf("\n\n")) !== -1) {
      const block = this.buffer.slice(0, boundary);
      this.buffer = this.buffer.slice(boundary + 2);
      const data = block
        .split("\n")
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).replace(/^ /, ""))
        .join("\n");
      if (!data) continue; // ": ping" keep-alives and other comments
      events.push(...parseData(data));
    }
    return events;
  }
}

function parseData(data: string): StreamEvent[] {
  if (data === "[DONE]") return [{ kind: "done" }];
  let payload: any;
  try {
    payload = JSON.parse(data);
  } catch {
    return [{ kind: "error", message: `unreadable stream data: ${data.slice(0, 80)}` }];
  }
  if (payload.error) {
    return [{ kind: "error", message: payload.error.message ?? "stream error", type: payload.error.type }];
  }
  const out: StreamEvent[] = [];
  const choice = payload.choices?.[0];
  if (choice?.delta?.content) out.push({ kind: "delta", text: choice.delta.content });
  if (choice?.finish_reason) out.push({ kind: "finish", reason: choice.finish_reason });
  if (payload.usage) {
    out.push({ kind: "usage", prompt: payload.usage.prompt_tokens ?? 0, completion: payload.usage.completion_tokens ?? 0 });
  }
  return out;
}
