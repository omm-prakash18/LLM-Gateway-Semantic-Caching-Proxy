import { describe, expect, it } from "vitest";
import { SSEParser } from "./sse";

const chunk = (content: string) =>
  `data: ${JSON.stringify({ choices: [{ index: 0, delta: { content } }] })}\n\n`;

describe("SSEParser", () => {
  it("assembles deltas, usage and done", () => {
    const p = new SSEParser();
    const events = [
      ...p.push(chunk("Hel") + chunk("lo")),
      ...p.push(`data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: "stop" }] })}\n\n`),
      ...p.push(`data: ${JSON.stringify({ choices: [], usage: { prompt_tokens: 3, completion_tokens: 2 } })}\n\n`),
      ...p.push("data: [DONE]\n\n"),
    ];
    expect(events).toEqual([
      { kind: "delta", text: "Hel" },
      { kind: "delta", text: "lo" },
      { kind: "finish", reason: "stop" },
      { kind: "usage", prompt: 3, completion: 2 },
      { kind: "done" },
    ]);
  });

  it("handles events split across network reads and CRLF line endings", () => {
    const p = new SSEParser();
    const raw = chunk("abc").replace(/\n/g, "\r\n");
    const mid = Math.floor(raw.length / 2);
    expect(p.push(raw.slice(0, mid))).toEqual([]);
    expect(p.push(raw.slice(mid))).toEqual([{ kind: "delta", text: "abc" }]);
  });

  it("ignores keep-alive comments", () => {
    expect(new SSEParser().push(": ping\n\n")).toEqual([]);
  });

  it("surfaces gateway error events (e.g. a deadline mid-stream)", () => {
    const err = { error: { message: "x-request-timeout exceeded mid-stream", type: "timeout" } };
    expect(new SSEParser().push(`data: ${JSON.stringify(err)}\n\n`)).toEqual([
      { kind: "error", message: "x-request-timeout exceeded mid-stream", type: "timeout" },
    ]);
  });
});
