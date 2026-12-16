/* tslint:disable */
/* eslint-disable */

export type Notation = "ascii" | "unicode" | "debruijn";
export type TraceMode = "canonical" | "named";

export interface FormatOptions {
    notation?: Notation;
    numerals?: boolean;
}

export interface EvalOptions extends FormatOptions {
    maxSteps?: number;
    maxDepth?: number | null;
    jets?: boolean;
    sharing?: boolean;
    includeAst?: boolean;
}

export interface SessionOptions extends Omit<EvalOptions, "includeAst"> {
    prelude?: boolean;
}

export interface TraceOptions extends FormatOptions {
    mode?: TraceMode;
    maxSteps?: number;
    highlightRedex?: boolean;
}

export interface StepperOptions {
    mode?: TraceMode;
}

export interface EvalStats {
    betaSteps: number;
    jetHits: number;
    memoHits: number;
    elapsedMs: number;
}

export type AstNode =
| { kind: "bound"; index: number }
| { kind: "free"; name: string }
| { kind: "abs"; param?: string; level: number; body: AstNode }
| { kind: "app"; items: AstNode[] }
| { kind: "num"; value: string };

export interface EvalResult {
    output: string;
    numeral?: string;
    aliases: string[];
    stats: EvalStats;
    ast?: AstNode;
}

export interface RedexSpan {
    redex: [number, number];
    lambda: [number, number];
    arg: [number, number];
}

export interface TraceStep {
    step: number;
    output: string;
    numeral?: string;
    nextRedex?: RedexSpan;
}

export interface TraceResult {
    steps: TraceStep[];
    completed: boolean;
    aliases: string[];
    elapsedMs: number;
}

export interface ParseResult {
    formatted: string;
    ast: AstNode;
}

export interface DefineResult {
    recursive: boolean;
}

export type StatementResult =
| { kind: "empty" }
| { kind: "defined"; name: string; source: string; recursive: boolean }
| ({ kind: "evaluated" } & EvalResult)
| { kind: "command"; output: string }
| { kind: "quit" };

export interface ScriptItemResult {
    line: number;
    statement: string;
    result: StatementResult;
}

export interface DefinitionInfo {
    name: string;
    source: string;
    isPrelude: boolean;
    isNormalForm: boolean;
}

export interface SessionConfig {
    maxSteps: number;
    maxDepth?: number;
    jets: boolean;
    sharing: boolean;
    notation: Notation;
    numerals: boolean;
}

export interface MinilambError extends Error {
    kind: "parse" | "eval" | "command" | "io" | "script" | "options";
    offset?: number;
    line?: number;
    column?: number;
    maxSteps?: number;
    maxDepth?: number;
    scriptLine?: number;
}



/**
 * Stateful lambda calculus interpreter session with named definitions and
 * prelude.
 */
export class Session {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Creates a session without any prelude definitions.
     *
     * # Errors
     * Throws if `options` contains invalid fields.
     */
    static bare(options?: SessionOptions | null): Session;
    /**
     * Creates an incremental [`Stepper`] for interactive step-by-step
     * debugging.
     *
     * # Errors
     * Throws a structured `MinilambError` on parse or option errors.
     */
    createStepper(input: string, options?: StepperOptions | null): Stepper;
    /**
     * Defines or overwrites `name = expr`.
     *
     * # Errors
     * Throws a structured `MinilambError` if `name` is invalid or `expr` fails
     * to parse.
     */
    define(name: string, expr: string): DefineResult;
    definitions(include_prelude?: boolean | null): DefinitionInfo[];
    /**
     * Evaluates an expression against the session's definitions without
     * mutating it.
     *
     * # Errors
     * Throws a structured `MinilambError` on parse, evaluation, or option
     * errors.
     */
    eval(input: string, options?: EvalOptions | null): EvalResult;
    /**
     * Executes a multi-statement `.lc` script.
     *
     * # Errors
     * Throws a structured `MinilambError` (with `scriptLine`) on the first
     * failure.
     */
    executeScript(source: string): ScriptItemResult[];
    /**
     * Executes a single statement (`name = expr`, `expr`, or `:command`).
     *
     * # Errors
     * Throws a structured `MinilambError` on parse, command, or evaluation
     * errors.
     */
    execute(statement: string): StatementResult;
    /**
     * Exports non-prelude user definitions as standalone `.lc` statements.
     */
    exportDefinitions(): string;
    getConfig(): SessionConfig;
    isDefined(name: string): boolean;
    /**
     * Creates a new session (loading the prelude unless `prelude: false`).
     *
     * # Errors
     * Throws if `options` contains invalid fields.
     */
    constructor(options?: SessionOptions | null);
    reset(with_prelude?: boolean | null): void;
    /**
     * Parses and resolves definitions in `input` without evaluating it.
     *
     * # Errors
     * Throws a structured `MinilambError` on parse errors.
     */
    resolve(input: string, options?: FormatOptions | null): ParseResult;
    /**
     * Updates evaluation and formatting defaults for this session.
     *
     * # Errors
     * Throws if `options` contains invalid values.
     */
    setConfig(options: EvalOptions): void;
    /**
     * Returns the original definition source string for `name`.
     *
     * # Errors
     * Throws if `name` is not defined.
     */
    show(name: string): string;
    /**
     * Traces normal-order reduction of `input` using this session's
     * definitions.
     *
     * # Errors
     * Throws a structured `MinilambError` on parse, option, or tracing errors.
     */
    trace(input: string, options?: TraceOptions | null): TraceResult;
    undefine(name: string): boolean;
}

/**
 * Incremental single-step normal-order reduction debugger.
 */
export class Stepper {
    free(): void;
    [Symbol.dispose](): void;
    ast(): AstNode;
    /**
     * Returns the current step without advancing.
     *
     * # Errors
     * Throws if `options` contains invalid format fields.
     */
    current(options?: FormatOptions | null): TraceStep;
    /**
     * Creates a standalone stepper directly from `input` without prelude
     * definitions.
     *
     * # Errors
     * Throws a structured `MinilambError` on parse or option errors.
     */
    constructor(input: string, options?: StepperOptions | null);
    /**
     * Advances up to `count` steps and returns all reached `TraceStep`
     * objects.
     *
     * # Errors
     * Throws a structured `MinilambError` on invalid step or format options.
     */
    stepMany(count: number, options?: FormatOptions | null): TraceStep[];
    /**
     * Advances by one beta step and returns the new `TraceStep`, or
     * `undefined` if done.
     *
     * # Errors
     * Throws a structured `MinilambError` on invalid step or format options.
     */
    step(options?: FormatOptions | null): TraceStep | undefined;
    readonly isDone: boolean;
    readonly mode: string;
    readonly stepCount: number;
}

/**
 * Evaluates a standalone lambda calculus expression (no prelude definitions).
 *
 * # Errors
 * Throws a structured `MinilambError` JS `Error` on invalid options, parse
 * errors, or evaluation failures.
 */
export function evaluate(input: string, options?: EvalOptions | null): EvalResult;

/**
 * Returns `true` if `source` has unclosed parentheses.
 */
export function isIncomplete(source: string): boolean;

/**
 * Parses an expression without evaluating it, returning formatted output and
 * AST.
 *
 * # Errors
 * Throws a structured `MinilambError` on syntax errors.
 */
export function parse(input: string, options?: FormatOptions | null): ParseResult;

/**
 * Returns metadata for all built-in prelude definitions.
 */
export function prelude(): DefinitionInfo[];

/**
 * Traces normal-order reduction of a standalone expression step by step.
 *
 * # Errors
 * Throws a structured `MinilambError` on invalid options, syntax errors, or
 * tracing errors.
 */
export function trace(input: string, options?: TraceOptions | null): TraceResult;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_session_free: (a: number, b: number) => void;
    readonly __wbg_stepper_free: (a: number, b: number) => void;
    readonly evaluate: (a: number, b: number, c: number) => [number, number, number];
    readonly isIncomplete: (a: number, b: number) => number;
    readonly parse: (a: number, b: number, c: number) => [number, number, number];
    readonly prelude: () => any;
    readonly session_bare: (a: number) => [number, number, number];
    readonly session_createStepper: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly session_define: (a: number, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly session_definitions: (a: number, b: number) => any;
    readonly session_eval: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly session_execute: (a: number, b: number, c: number) => [number, number, number];
    readonly session_executeScript: (a: number, b: number, c: number) => [number, number, number];
    readonly session_exportDefinitions: (a: number) => [number, number];
    readonly session_getConfig: (a: number) => any;
    readonly session_isDefined: (a: number, b: number, c: number) => number;
    readonly session_new: (a: number) => [number, number, number];
    readonly session_reset: (a: number, b: number) => void;
    readonly session_resolve: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly session_setConfig: (a: number, b: any) => [number, number];
    readonly session_show: (a: number, b: number, c: number) => [number, number, number, number];
    readonly session_trace: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly session_undefine: (a: number, b: number, c: number) => number;
    readonly stepper_ast: (a: number) => any;
    readonly stepper_current: (a: number, b: number) => [number, number, number];
    readonly stepper_isDone: (a: number) => number;
    readonly stepper_mode: (a: number) => [number, number];
    readonly stepper_new: (a: number, b: number, c: number) => [number, number, number];
    readonly stepper_step: (a: number, b: number) => [number, number, number];
    readonly stepper_stepCount: (a: number) => number;
    readonly stepper_stepMany: (a: number, b: number, c: number) => [number, number, number];
    readonly trace: (a: number, b: number, c: number) => [number, number, number];
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_exn_store: (a: number) => void;
    readonly __externref_table_alloc: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
