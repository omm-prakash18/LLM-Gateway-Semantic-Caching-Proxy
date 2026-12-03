import { describe, expect, it } from "vitest";
import { keyProblem, maskKey } from "./keys";

describe("keyProblem", () => {
  it("accepts a normal gateway key", () => {
    expect(keyProblem("sk-gw-dev-demo")).toBeNull();
    expect(keyProblem("")).toBeNull();
  });
  it("catches the shortened key copied from the keys table", () => {
    expect(keyProblem("sk-gw-HoA_QU…")).toMatch(/shortened key/);
  });
  it("catches spaces and non-gateway values", () => {
    expect(keyProblem("sk-gw-dev demo")).toMatch(/spaces/);
    expect(keyProblem("dev-admin-token")).toMatch(/start with "sk-gw-"/);
  });
});

describe("maskKey", () => {
  it("shows the start and end only", () => {
    expect(maskKey("sk-gw-dev-demo")).toBe("sk-gw-de…demo");
    expect(maskKey("short")).toBe("shor…");
    expect(maskKey("")).toBe("(none)");
  });
});
