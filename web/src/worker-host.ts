import init, {
  Session,
  type EvalOptions,
  type FormatOptions,
  type SessionOptions,
  type TraceOptions,
} from "../pkg/minilamb_web.js";

type RequestMessage =
  | { id: number; op: "init"; options?: SessionOptions }
  | { id: number; op: "eval"; input: string; options?: EvalOptions }
  | { id: number; op: "execute"; statement: string }
  | { id: number; op: "executeScript"; source: string }
  | { id: number; op: "trace"; input: string; options?: TraceOptions }
  | { id: number; op: "resolve"; input: string; options?: FormatOptions }
  | { id: number; op: "define"; name: string; expr: string }
  | { id: number; op: "undefine"; name: string }
  | { id: number; op: "reset"; withPrelude?: boolean }
  | { id: number; op: "definitions"; includePrelude?: boolean }
  | { id: number; op: "exportDefinitions" }
  | { id: number; op: "setConfig"; options: EvalOptions }
  | { id: number; op: "getConfig" };

interface DedicatedWorkerScope {
  onmessage: ((event: MessageEvent<RequestMessage>) => void) | null;
  postMessage(message: unknown): void;
}

const scope = globalThis as unknown as DedicatedWorkerScope;

let ready: Promise<void> | null = null;
let session: Session | null = null;

async function ensureSession(options?: SessionOptions): Promise<Session> {
  if (!ready) {
    ready = init().then(() => undefined);
  }
  await ready;
  if (!session) {
    session = new Session(options);
  }
  return session;
}

function serializeError(err: unknown): Record<string, unknown> {
  if (err instanceof Error) {
    const out: Record<string, unknown> = {
      name: err.name,
      message: err.message,
    };
    for (const key of [
      "kind",
      "offset",
      "line",
      "column",
      "maxSteps",
      "maxDepth",
      "scriptLine",
    ]) {
      const val = (err as unknown as Record<string, unknown>)[key];
      if (val !== undefined) {
        out[key] = val;
      }
    }
    return out;
  }
  return { name: "Error", message: String(err) };
}

scope.onmessage = async (event: MessageEvent<RequestMessage>) => {
  const msg = event.data;
  try {
    let value: unknown;
    switch (msg.op) {
      case "init": {
        session?.free();
        session = null;
        await ensureSession(msg.options);
        value = undefined;
        break;
      }
      case "eval": {
        value = (await ensureSession()).eval(msg.input, msg.options);
        break;
      }
      case "execute": {
        value = (await ensureSession()).execute(msg.statement);
        break;
      }
      case "executeScript": {
        value = (await ensureSession()).executeScript(msg.source);
        break;
      }
      case "trace": {
        value = (await ensureSession()).trace(msg.input, msg.options);
        break;
      }
      case "resolve": {
        value = (await ensureSession()).resolve(msg.input, msg.options);
        break;
      }
      case "define": {
        value = (await ensureSession()).define(msg.name, msg.expr);
        break;
      }
      case "undefine": {
        value = (await ensureSession()).undefine(msg.name);
        break;
      }
      case "reset": {
        (await ensureSession()).reset(msg.withPrelude);
        value = undefined;
        break;
      }
      case "definitions": {
        value = (await ensureSession()).definitions(msg.includePrelude);
        break;
      }
      case "exportDefinitions": {
        value = (await ensureSession()).exportDefinitions();
        break;
      }
      case "setConfig": {
        (await ensureSession()).setConfig(msg.options);
        value = undefined;
        break;
      }
      case "getConfig": {
        value = (await ensureSession()).getConfig();
        break;
      }
    }
    scope.postMessage({ id: msg.id, ok: true, value });
  } catch (err) {
    scope.postMessage({ id: msg.id, ok: false, error: serializeError(err) });
  }
};
