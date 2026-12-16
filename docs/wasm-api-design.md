# minilamb WASM Interface & API Design (Typst Plugin + Web)

This document defines the workspace architecture, core library API additions, and WASM target interfaces for running **minilamb** as:

1. A **Typst WASM plugin** (`minilamb-typst` + `typst/lib.typ`), targeting Typst >= 0.13.
2. A **Web WASM module** (`minilamb-web` + `web/` worker helper), compiled via `wasm-bindgen` / `wasm-pack`.

---

## 1. Cargo Workspace Architecture

Typst's `wasmi` host only allows imports from `"typst_env"` and forbids JS/WASI imports, while `wasm-bindgen` emits `__wbindgen_*` imports. Both ABIs also emit `unsafe` FFI glue incompatible with `unsafe_code = "forbid"` in the pure-Rust core. Separating targets into a virtual workspace avoids feature conflicts under `--all-features` and keeps the core crate strictly `#![forbid(unsafe_code)]`:

```text
minilamb/
├── Cargo.toml                  # Virtual workspace manifest + shared lints/profiles
├── crates/
│   ├── minilamb/               # Pure-Rust core library (`unsafe_code = "forbid"`)
│   ├── minilamb-cli/           # Native `minilamb` CLI binary
│   ├── minilamb-typst/         # `cdylib` Typst plugin (zero-serde CBOR + Typst protocol)
│   └── minilamb-web/           # `cdylib` + `rlib` Web bindings (`wasm-bindgen` + `js-sys`)
├── typst/
│   ├── typst.toml              # Typst package manifest
│   └── lib.typ                 # Idiomatic Typst wrapper + math derivation formatter
├── web/
│   └── worker.ts               # Optional non-blocking, cancellable Web Worker client
└── docs/
    └── wasm-api-design.md
```

### Zero-`serde` Strategy

Neither WASM target pulls in `serde`, `ciborium`, `serde_json`, or `serde-wasm-bindgen`. Because the boundary data model is small and fixed:
- `minilamb-typst` uses a small, self-contained CBOR codec (~150 lines) matching Typst's native `cbor.encode(...)` and `cbor(...)`.
- `minilamb-web` constructs plain JS objects directly via `js-sys` (`Object`/`Array`/`Reflect::set`) so transient query results do not allocate manual `.free()` handles.

---

## 2. Core Library Upgrades (`crates/minilamb`)

All existing public symbols (`Expr`, `abs!`, `app!`, `parse`, `evaluate`, `evaluate_with`, `parse_and_evaluate`, `Session::new`, `Session::execute`, `Reply`, `reference::*`) remain backward-compatible, with the following additions:

### 2.1 WASM Safety, Limits, and Caching
- **Iterative `Drop` for `Term` / `Node`**: Dropping deep trees uses an explicit heap worklist when `Rc::strong_count == 1`, preventing shadow-stack overflows on the 1 MiB `wasm32` stack.
- **Depth & parser guards**:
  - `EvalConfig` gains `max_depth: Option<usize>` and `memo_limit: usize` (with `EvalConfig::wasm()` providing safe defaults: `max_steps: 1_000_000`, `max_depth: Some(512)`, `memo_limit: 65_536`).
  - `EvaluationError::DepthLimitExceeded(usize)` and `ParseError::NestingTooDeep { position }` fail cleanly instead of trapping WASM.
- **Cached `PRELUDE` definitions**: Parsed `PRELUDE` terms and `Rc<str>` sources are cached once per thread in `OnceCell` so stateless `Session::new()` calls are O(1).
- **WASM-safe `:load`**: `std::fs::read_to_string` is gated to `#[cfg(not(target_arch = "wasm32"))]`; on `wasm32`, `:load` returns `SessionError::Command` advising callers to pass script text directly.

### 2.2 Syntax, Error Locations, Formatting, and AST Export
- **Parser**: Accepts both `\` and `λ` as lambda tokens; `ParseError::location(&self, src: &str) -> SourceLocation { offset, line, column }` computes 1-based line/column positions uniformly.
- **Formatting**: `FormatConfig { notation: LambdaNotation::{Ascii, Unicode, DeBruijn}, numerals: bool }`.
- **AST Export**: `AstNode` (`Bound(usize)`, `Free(String)`, `Abs { param: Option<String>, level: usize, body }`, `App(Vec<AstNode>)`, `Num(u64)`) converts from `Term` without expanding large Church numerals.

### 2.3 Structured Session API
- **Pure (`&self`) queries**:
  - `Session::eval_expr(&self, input, config_override, format, include_ast) -> Result<EvalOutcome, SessionError>`
  - `Session::trace(&self, input, &TraceOptions) -> Result<TraceOutcome, SessionError>`
  - `Session::definitions(&self, include_prelude: bool) -> Vec<DefinitionInfo>`
  - `Session::definition(&self, name: &str) -> Option<DefinitionInfo>`
  - `Session::export_user_definitions(&self) -> String`
  - `Session::ast(&self, input: &str, normalize: bool) -> Result<AstNode, SessionError>`
- **Mutating (`&mut self`) operations**:
  - `Session::execute_structured(&mut self, input: &str) -> Result<StatementOutcome, SessionError>`
  - `Session::execute_script(&mut self, source: &str) -> Result<Vec<ScriptItem>, SessionError>`
  - `Session::define(&mut self, name: &str, expr: &str) -> Result<bool, SessionError>`
  - `Session::undefine(&mut self, name: &str) -> bool`
  - `Session::reset(&mut self, with_prelude: bool)`

### 2.4 Dual-Mode Reduction Tracing & Redex Highlighting
- **`TraceMode::Canonical`**: Leftmost-outermost reduction via `reference::reduce_once` with canonical generated binder names (`a, b, ...`).
- **`TraceMode::Named`**: Uses a named-hinted De Bruijn AST (`NamedExpr`, storing original parameter names on `Abs` while still using De Bruijn substitution to guarantee capture-freedom). On capture or shadowing conflict, binders are alpha-renamed with `'` (`y'`, `y''`).
- **Redex highlighting**: On every non-terminal step, `TraceStep::next_redex: Option<RedexHighlight>` records exact byte/char spans (`redex`, `lambda`, `arg`) in `step.output` for the active leftmost-outermost redex.
- **`Stepper`**: Incremental single-step cursor supporting both `Canonical` and `Named` modes (`next_step`, `step_many`, `current`, `step_count`, `is_done`).

---

## 3. Typst WASM Plugin (`crates/minilamb-typst` + `typst/lib.typ`)

Targeting Typst >= 0.13 (`plugin` module + `plugin.transition` + built-in `cbor`).

### 3.1 WASM Exports (Typst Minimal Protocol)
- **Transition-only mutators** (called via `plugin.transition`, updating linear-memory `Session`):
  - `session_init(opts_cbor)`: configures `prelude`, `jets`, `sharing`, `max_steps`, `max_depth`.
  - `session_exec(script_utf8)`: executes definitions and `:commands` (`:jets`, `:sharing`, `:limit`), returning error string on failure.
- **Pure query functions** (take `&Session` or clone when ephemeral `defs` are passed):
  - `eval(req_cbor)` -> CBOR `{ output, numeral?, numeral_str?, aliases, stats, ast? }`
  - `run(req_cbor)` -> CBOR `[{ line, kind, input, output?, name?, recursive?, aliases?, stats? }]`
  - `trace(req_cbor)` -> CBOR `{ steps: [{ step, output, numeral_str?, redex? }], completed, aliases }`
  - `env(req_cbor)` -> CBOR `[{ name, source, is_prelude, is_normal_form }]`
  - `ast(req_cbor)` -> CBOR `AstNode`
  - `eval_str(expr_utf8)` -> plain UTF-8 result string (zero-CBOR raw escape hatch)

*(Typst integers are signed `i64`: `numeral` is emitted as CBOR int when `<= i64::MAX`, alongside exact `numeral_str`.)*

### 3.2 Typst Package API (`typst/lib.typ`)
- Stateless & pure: `eval(code, ..)`, `math(code, ..)`, `trace(expr, ..)`, `derivation(expr, ..)`, `run(script, ..)`, `repl(script, ..)`, `ast(expr, ..)`, `env(..)`.
- Stateful via `plugin.transition`: `session(prelude: true, ..)`, `define(session, code) -> session`, passed cleanly as `session:` (or positional) to `eval`, `math`, `trace`, `derivation`, `run`, `env`, `ast`.
- `math` / `derivation` format directly from `AstNode` and `next_redex` spans so multi-character identifiers (`"foo"`) and redex underlines render cleanly in Typst `$ ... $` math mode.

---

## 4. Web WASM Interface (`crates/minilamb-web` + `web/`)

- **Plain JS objects for values** (`EvalResult`, `TraceResult`, `ScriptItemResult`, `AstNode`, `DefinitionInfo`) constructed via `js_sys` — no manual `.free()` needed.
- **Exported classes for stateful handles** (`Session`, `Stepper`) with `.free()` and `[Symbol.dispose]`.
- **Precision & Timing**: Numerals returned as exact decimal strings (`numeral?: string`) to avoid `f64` truncation above `2^53 - 1` (e.g., `fact 20`); `elapsedMs` measured via `performance.now()` inline JS import without pulling in `web-sys`.
- **Redex Spans**: `TraceStep.nextRedex` converts byte offsets to UTF-16 code-unit indices so `output.slice(start, end)` works directly in JS/DOM/Monaco/CodeMirror.
- **Structured Errors**: Thrown `Error` objects carry `.kind`, `.offset`, `.line`, `.column`, `.maxSteps`, `.maxDepth`.
- **Web Worker (`web/worker.ts`)**: Optional Promise-based worker wrapper with `cancel()` (terminates runaway reductions and restores saved `exportDefinitions()`).
