import type {
  DefineResult,
  DefinitionInfo,
  EvalOptions,
  EvalResult,
  FormatOptions,
  MinilambError,
  ParseResult,
  ScriptItemResult,
  SessionConfig,
  SessionOptions,
  StatementResult,
  TraceOptions,
  TraceResult,
} from "../pkg/minilamb_web.js";

interface PendingCall {
  resolve: (value: never) => void;
  reject: (err: unknown) => void;
}

type WorkerResponse =
  | { id: number; ok: true; value: unknown }
  | { id: number; ok: false; error: Record<string, unknown> };

function hydrateError(raw: Record<string, unknown>): Error {
  const err = new Error(String(raw.message ?? "Unknown minilamb error"));
  if (typeof raw.name === "string") {
    err.name = raw.name;
  }
  Object.assign(err, raw);
  return err as MinilambError;
}

/**
 * Off-main-thread `Session` client with hard cancellation (`cancel()`).
 *
 * When cancelled, the underlying Web Worker is terminated, a fresh worker is
 * spawned, and previously committed user definitions are restored.
 */
export class MinilambWorkerClient {
  private readonly createWorker: () => Worker;
  private readonly options?: SessionOptions;
  private worker: Worker;
  private nextId = 1;
  private pending = new Map<number, PendingCall>();
  private savedDefinitions = "";

  constructor(createWorker: () => Worker, options?: SessionOptions) {
    this.createWorker = createWorker;
    this.options = options;
    this.worker = this.spawn();
  }

  private spawn(): Worker {
    const worker = this.createWorker();
    worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const msg = event.data;
      const entry = this.pending.get(msg.id);
      if (!entry) {
        return;
      }
      this.pending.delete(msg.id);
      if (msg.ok) {
        entry.resolve(msg.value as never);
      } else {
        entry.reject(hydrateError(msg.error));
      }
    };
    worker.onerror = (event: ErrorEvent) => {
      const err = new Error(event.message || "minilamb worker crashed");
      this.rejectAll(err);
    };
    return worker;
  }

  private rejectAll(err: unknown): void {
    for (const entry of this.pending.values()) {
      entry.reject(err);
    }
    this.pending.clear();
  }

  private call<T>(op: string, payload: Record<string, unknown> = {}): Promise<T> {
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, {
        resolve: resolve as (value: never) => void,
        reject,
      });
      this.worker.postMessage({ id, op, ...payload });
    });
  }

  private async snapshot(): Promise<void> {
    this.savedDefinitions = await this.call<string>("exportDefinitions");
  }

  async init(options?: SessionOptions): Promise<void> {
    await this.call<void>("init", { options: options ?? this.options });
  }

  async eval(input: string, options?: EvalOptions): Promise<EvalResult> {
    return this.call<EvalResult>("eval", { input, options });
  }

  async execute(statement: string): Promise<StatementResult> {
    const res = await this.call<StatementResult>("execute", { statement });
    if (res.kind === "defined" || res.kind === "command") {
      await this.snapshot();
    }
    return res;
  }

  async executeScript(source: string): Promise<ScriptItemResult[]> {
    const res = await this.call<ScriptItemResult[]>("executeScript", { source });
    await this.snapshot();
    return res;
  }

  async trace(input: string, options?: TraceOptions): Promise<TraceResult> {
    return this.call<TraceResult>("trace", { input, options });
  }

  async resolve(input: string, options?: FormatOptions): Promise<ParseResult> {
    return this.call<ParseResult>("resolve", { input, options });
  }

  async define(name: string, expr: string): Promise<DefineResult> {
    const res = await this.call<DefineResult>("define", { name, expr });
    await this.snapshot();
    return res;
  }

  async undefine(name: string): Promise<boolean> {
    const removed = await this.call<boolean>("undefine", { name });
    if (removed) {
      await this.snapshot();
    }
    return removed;
  }

  async reset(withPrelude = true): Promise<void> {
    await this.call<void>("reset", { withPrelude });
    this.savedDefinitions = "";
  }

  async definitions(includePrelude = false): Promise<DefinitionInfo[]> {
    return this.call<DefinitionInfo[]>("definitions", { includePrelude });
  }

  async setConfig(options: EvalOptions): Promise<void> {
    await this.call<void>("setConfig", { options });
  }

  async getConfig(): Promise<SessionConfig> {
    return this.call<SessionConfig>("getConfig");
  }

  /**
   * Aborts any running evaluation by terminating the worker, respawns it, and
   * restores previously committed user definitions.
   */
  async cancel(): Promise<void> {
    this.worker.terminate();
    this.rejectAll(new DOMException("Evaluation cancelled", "AbortError"));
    this.worker = this.spawn();
    await this.init(this.options);
    if (this.savedDefinitions.length > 0) {
      await this.call<ScriptItemResult[]>("executeScript", {
        source: this.savedDefinitions,
      });
    }
  }

  dispose(): void {
    this.worker.terminate();
    this.rejectAll(new Error("Worker disposed"));
  }
}
