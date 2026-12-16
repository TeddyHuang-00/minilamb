//! Zero-`serde` JS object marshaling, options parsing, and TypeScript types.

use js_sys::{Array, Error as JsError, Object, Reflect};
use minilamb::{
    AstNode, DefinitionInfo, EvalConfig, EvalOutcome, EvaluationError, FormatConfig,
    LambdaNotation, ParseError, RedexHighlight, ScriptItem, SessionError, StatementOutcome, Stats,
    TraceMode, TraceOptions, TraceOutcome, TraceStep,
};
use wasm_bindgen::prelude::*;

#[wasm_bindgen(typescript_custom_section)]
const TS_TYPES: &str = r#"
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
"#;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(typescript_type = "FormatOptions")]
    pub type JsFormatOptions;
    #[wasm_bindgen(typescript_type = "EvalOptions")]
    pub type JsEvalOptions;
    #[wasm_bindgen(typescript_type = "SessionOptions")]
    pub type JsSessionOptions;
    #[wasm_bindgen(typescript_type = "TraceOptions")]
    pub type JsTraceOptions;
    #[wasm_bindgen(typescript_type = "StepperOptions")]
    pub type JsStepperOptions;
    #[wasm_bindgen(typescript_type = "EvalResult")]
    pub type JsEvalResult;
    #[wasm_bindgen(typescript_type = "TraceStep")]
    pub type JsTraceStep;
    #[wasm_bindgen(typescript_type = "TraceStep[]")]
    pub type JsTraceStepArray;
    #[wasm_bindgen(typescript_type = "TraceResult")]
    pub type JsTraceResult;
    #[wasm_bindgen(typescript_type = "ParseResult")]
    pub type JsParseResult;
    #[wasm_bindgen(typescript_type = "DefineResult")]
    pub type JsDefineResult;
    #[wasm_bindgen(typescript_type = "StatementResult")]
    pub type JsStatementResult;
    #[wasm_bindgen(typescript_type = "ScriptItemResult[]")]
    pub type JsScriptItemArray;
    #[wasm_bindgen(typescript_type = "DefinitionInfo[]")]
    pub type JsDefinitionArray;
    #[wasm_bindgen(typescript_type = "SessionConfig")]
    pub type JsSessionConfig;
    #[wasm_bindgen(typescript_type = "AstNode")]
    pub type JsAstNode;
}

#[wasm_bindgen(
    inline_js = "export function now_ms() { return typeof performance !== 'undefined' ? performance.now() : Date.now(); }"
)]
extern "C" {
    pub fn now_ms() -> f64;
}

struct Obj(Object);

impl Obj {
    fn new() -> Self {
        Self(Object::new())
    }

    fn set(&self, key: &str, val: &JsValue) {
        let _ = Reflect::set(&self.0, &JsValue::from_str(key), val);
    }

    fn str(&self, key: &str, val: &str) {
        self.set(key, &JsValue::from_str(val));
    }

    #[allow(clippy::cast_precision_loss)]
    fn num(&self, key: &str, val: f64) {
        self.set(key, &JsValue::from_f64(val));
    }

    fn bool(&self, key: &str, val: bool) {
        self.set(key, &JsValue::from_bool(val));
    }

    fn into_js(self) -> JsValue {
        self.0.into()
    }
}

fn get_prop(obj: &JsValue, key: &str) -> Option<JsValue> {
    if obj.is_null() || obj.is_undefined() {
        return None;
    }
    let val = Reflect::get(obj, &JsValue::from_str(key)).ok()?;
    if val.is_undefined() { None } else { Some(val) }
}

fn get_bool(obj: &JsValue, key: &str) -> Result<Option<bool>, JsValue> {
    let Some(val) = get_prop(obj, key) else {
        return Ok(None);
    };
    val.as_bool()
        .map(Some)
        .ok_or_else(|| option_error(&format!("option '{key}' must be a boolean")))
}

fn get_usize(obj: &JsValue, key: &str) -> Result<Option<usize>, JsValue> {
    let Some(val) = get_prop(obj, key) else {
        return Ok(None);
    };
    let Some(n) = val.as_f64() else {
        return Err(option_error(&format!("option '{key}' must be a number")));
    };
    if !n.is_finite() || n < 0.0 || n.fract() != 0.0 {
        return Err(option_error(&format!(
            "option '{key}' must be a non-negative integer"
        )));
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Ok(Some(n as usize))
}

fn get_str(obj: &JsValue, key: &str) -> Result<Option<String>, JsValue> {
    let Some(val) = get_prop(obj, key) else {
        return Ok(None);
    };
    val.as_string()
        .map(Some)
        .ok_or_else(|| option_error(&format!("option '{key}' must be a string")))
}

pub fn option_error(message: &str) -> JsValue {
    let err = JsError::new(message);
    let _ = Reflect::set(
        &err,
        &JsValue::from_str("kind"),
        &JsValue::from_str("options"),
    );
    err.into()
}

pub fn command_error(message: &str) -> JsValue {
    let err = JsError::new(message);
    let _ = Reflect::set(
        &err,
        &JsValue::from_str("kind"),
        &JsValue::from_str("command"),
    );
    err.into()
}

pub fn parse_format(obj: &JsValue, base: FormatConfig) -> Result<FormatConfig, JsValue> {
    let mut cfg = base;
    if let Some(notation) = get_str(obj, "notation")? {
        cfg.notation = match notation.as_str() {
            "ascii" => LambdaNotation::Ascii,
            "unicode" => LambdaNotation::Unicode,
            "debruijn" => LambdaNotation::DeBruijn,
            _ => {
                return Err(option_error(&format!(
                    "unknown notation '{notation}' (expected 'ascii', 'unicode', or 'debruijn')"
                )));
            }
        };
    }
    if let Some(numerals) = get_bool(obj, "numerals")? {
        cfg.numerals = numerals;
    }
    Ok(cfg)
}

pub fn parse_eval_config(obj: &JsValue, base: EvalConfig) -> Result<EvalConfig, JsValue> {
    let mut cfg = base;
    if let Some(max_steps) = get_usize(obj, "maxSteps")? {
        cfg.max_steps = max_steps;
    }
    if let Some(val) = get_prop(obj, "maxDepth") {
        if val.is_null() {
            cfg.max_depth = None;
        } else {
            cfg.max_depth = get_usize(obj, "maxDepth")?;
        }
    }
    if let Some(jets) = get_bool(obj, "jets")? {
        cfg.jets = jets;
    }
    if let Some(sharing) = get_bool(obj, "sharing")? {
        cfg.sharing = sharing;
    }
    Ok(cfg)
}

pub fn parse_include_ast(obj: &JsValue) -> Result<bool, JsValue> {
    Ok(get_bool(obj, "includeAst")?.unwrap_or(false))
}

pub fn parse_prelude_flag(obj: &JsValue) -> Result<bool, JsValue> {
    Ok(get_bool(obj, "prelude")?.unwrap_or(true))
}

pub fn parse_trace_mode(obj: &JsValue) -> Result<TraceMode, JsValue> {
    match get_str(obj, "mode")?.as_deref() {
        None | Some("canonical") => Ok(TraceMode::Canonical),
        Some("named") => Ok(TraceMode::Named),
        Some(other) => Err(option_error(&format!(
            "unknown trace mode '{other}' (expected 'canonical' or 'named')"
        ))),
    }
}

pub fn parse_trace_options(
    obj: &JsValue,
    base_format: FormatConfig,
) -> Result<TraceOptions, JsValue> {
    Ok(TraceOptions {
        mode: parse_trace_mode(obj)?,
        max_steps: get_usize(obj, "maxSteps")?.unwrap_or(200),
        format: parse_format(obj, base_format)?,
        highlight_redex: get_bool(obj, "highlightRedex")?.unwrap_or(true),
    })
}

pub fn eval_error_to_js(err: &EvaluationError) -> JsValue {
    let js_err = JsError::new(&err.to_string());
    let _ = Reflect::set(
        &js_err,
        &JsValue::from_str("kind"),
        &JsValue::from_str("eval"),
    );
    match err {
        #[allow(clippy::cast_precision_loss)]
        EvaluationError::ReductionLimitExceeded(limit) => {
            let _ = Reflect::set(
                &js_err,
                &JsValue::from_str("maxSteps"),
                &JsValue::from_f64(*limit as f64),
            );
        }
        #[allow(clippy::cast_precision_loss)]
        EvaluationError::DepthLimitExceeded(limit) => {
            let _ = Reflect::set(
                &js_err,
                &JsValue::from_str("maxDepth"),
                &JsValue::from_f64(*limit as f64),
            );
        }
        EvaluationError::InvalidExpression(_) | EvaluationError::NumeralTooLarge(_) => {}
    }
    js_err.into()
}

pub fn parse_error_to_js(err: &ParseError, source: &str) -> JsValue {
    let js_err = JsError::new(&err.to_string());
    let loc = err.location(source);
    let _ = Reflect::set(
        &js_err,
        &JsValue::from_str("kind"),
        &JsValue::from_str("parse"),
    );
    #[allow(clippy::cast_precision_loss)]
    {
        let _ = Reflect::set(
            &js_err,
            &JsValue::from_str("offset"),
            &JsValue::from_f64(loc.offset as f64),
        );
        let _ = Reflect::set(
            &js_err,
            &JsValue::from_str("line"),
            &JsValue::from_f64(loc.line as f64),
        );
        let _ = Reflect::set(
            &js_err,
            &JsValue::from_str("column"),
            &JsValue::from_f64(loc.column as f64),
        );
    }
    js_err.into()
}

pub fn session_error_to_js(err: &SessionError, source: &str) -> JsValue {
    match err {
        SessionError::Parse(parse) => parse_error_to_js(parse, source),
        SessionError::Eval(eval) => eval_error_to_js(eval),
        SessionError::Command(_) => {
            let js_err = JsError::new(&err.to_string());
            let _ = Reflect::set(
                &js_err,
                &JsValue::from_str("kind"),
                &JsValue::from_str("command"),
            );
            js_err.into()
        }
        SessionError::Io { .. } => {
            let js_err = JsError::new(&err.to_string());
            let _ = Reflect::set(
                &js_err,
                &JsValue::from_str("kind"),
                &JsValue::from_str("io"),
            );
            js_err.into()
        }
        SessionError::Script {
            line,
            source: inner,
            ..
        } => {
            let js_err = JsError::new(&err.to_string());
            let _ = Reflect::set(
                &js_err,
                &JsValue::from_str("kind"),
                &JsValue::from_str("script"),
            );
            #[allow(clippy::cast_precision_loss)]
            let _ = Reflect::set(
                &js_err,
                &JsValue::from_str("scriptLine"),
                &JsValue::from_f64(*line as f64),
            );
            if let SessionError::Parse(parse) = inner.as_ref() {
                let loc = parse.location(source);
                #[allow(clippy::cast_precision_loss)]
                {
                    let _ = Reflect::set(
                        &js_err,
                        &JsValue::from_str("line"),
                        &JsValue::from_f64((line + loc.line - 1) as f64),
                    );
                    let _ = Reflect::set(
                        &js_err,
                        &JsValue::from_str("column"),
                        &JsValue::from_f64(loc.column as f64),
                    );
                }
            }
            js_err.into()
        }
    }
}

fn str_array(items: &[String]) -> JsValue {
    let arr = Array::new();
    for item in items {
        arr.push(&JsValue::from_str(item));
    }
    arr.into()
}

pub fn ast_to_js(node: &AstNode) -> JsValue {
    let obj = Obj::new();
    match node {
        AstNode::Bound(index) => {
            obj.str("kind", "bound");
            #[allow(clippy::cast_precision_loss)]
            obj.num("index", *index as f64);
        }
        AstNode::Free(name) => {
            obj.str("kind", "free");
            obj.str("name", name);
        }
        AstNode::Num(value) => {
            obj.str("kind", "num");
            obj.str("value", &value.to_string());
        }
        AstNode::Abs { param, level, body } => {
            obj.str("kind", "abs");
            if let Some(p) = param {
                obj.str("param", p);
            }
            #[allow(clippy::cast_precision_loss)]
            obj.num("level", *level as f64);
            obj.set("body", &ast_to_js(body));
        }
        AstNode::App(items) => {
            obj.str("kind", "app");
            let arr = Array::new();
            for item in items {
                arr.push(&ast_to_js(item));
            }
            obj.set("items", &arr.into());
        }
    }
    obj.into_js()
}

pub fn stats_to_js(stats: Stats, elapsed_ms: f64) -> JsValue {
    let obj = Obj::new();
    #[allow(clippy::cast_precision_loss)]
    {
        obj.num("betaSteps", stats.beta_steps as f64);
        obj.num("jetHits", stats.jet_hits as f64);
        obj.num("memoHits", stats.memo_hits as f64);
    }
    obj.num("elapsedMs", elapsed_ms);
    obj.into_js()
}

pub fn eval_outcome_to_js(outcome: &EvalOutcome, elapsed_ms: f64) -> JsValue {
    let obj = Obj::new();
    obj.str("output", &outcome.output);
    if let Some(n) = outcome.numeral {
        obj.str("numeral", &n.to_string());
    }
    obj.set("aliases", &str_array(&outcome.aliases));
    obj.set("stats", &stats_to_js(outcome.stats, elapsed_ms));
    if let Some(ast) = &outcome.ast {
        obj.set("ast", &ast_to_js(ast));
    }
    obj.into_js()
}

fn pair_u16(start: usize, end: usize) -> JsValue {
    let arr = Array::new();
    #[allow(clippy::cast_precision_loss)]
    {
        arr.push(&JsValue::from_f64(start as f64));
        arr.push(&JsValue::from_f64(end as f64));
    }
    arr.into()
}

fn redex_to_js(hl: RedexHighlight, text: &str) -> JsValue {
    let utf16 = hl.to_utf16(text);
    let obj = Obj::new();
    obj.set("redex", &pair_u16(utf16.redex.start, utf16.redex.end));
    obj.set("lambda", &pair_u16(utf16.lambda.start, utf16.lambda.end));
    obj.set("arg", &pair_u16(utf16.arg.start, utf16.arg.end));
    obj.into_js()
}

pub fn trace_step_to_js(step: &TraceStep) -> JsValue {
    let obj = Obj::new();
    #[allow(clippy::cast_precision_loss)]
    obj.num("step", step.step as f64);
    obj.str("output", &step.output);
    if let Some(n) = step.numeral {
        obj.str("numeral", &n.to_string());
    }
    if let Some(hl) = step.next_redex {
        obj.set("nextRedex", &redex_to_js(hl, &step.output));
    }
    obj.into_js()
}

pub fn trace_outcome_to_js(outcome: &TraceOutcome, elapsed_ms: f64) -> JsValue {
    let obj = Obj::new();
    let arr = Array::new();
    for step in &outcome.steps {
        arr.push(&trace_step_to_js(step));
    }
    obj.set("steps", &arr.into());
    obj.bool("completed", outcome.completed);
    obj.set("aliases", &str_array(&outcome.aliases));
    obj.num("elapsedMs", elapsed_ms);
    obj.into_js()
}

pub fn parse_result_to_js(formatted: &str, ast: &AstNode) -> JsValue {
    let obj = Obj::new();
    obj.str("formatted", formatted);
    obj.set("ast", &ast_to_js(ast));
    obj.into_js()
}

pub fn statement_outcome_to_js(outcome: &StatementOutcome, elapsed_ms: f64) -> JsValue {
    let obj = Obj::new();
    match outcome {
        StatementOutcome::Empty => obj.str("kind", "empty"),
        StatementOutcome::Defined {
            name,
            source,
            recursive,
        } => {
            obj.str("kind", "defined");
            obj.str("name", name);
            obj.str("source", source);
            obj.bool("recursive", *recursive);
        }
        StatementOutcome::Evaluated(eval) => {
            obj.str("kind", "evaluated");
            obj.str("output", &eval.output);
            if let Some(n) = eval.numeral {
                obj.str("numeral", &n.to_string());
            }
            obj.set("aliases", &str_array(&eval.aliases));
            obj.set("stats", &stats_to_js(eval.stats, elapsed_ms));
            if let Some(ast) = &eval.ast {
                obj.set("ast", &ast_to_js(ast));
            }
        }
        StatementOutcome::CommandOutput(output) => {
            obj.str("kind", "command");
            obj.str("output", output);
        }
        StatementOutcome::Quit => obj.str("kind", "quit"),
    }
    obj.into_js()
}

pub fn script_items_to_js(items: &[ScriptItem], elapsed_ms: f64) -> JsValue {
    let arr = Array::new();
    for item in items {
        let obj = Obj::new();
        #[allow(clippy::cast_precision_loss)]
        obj.num("line", item.line as f64);
        obj.str("statement", &item.statement);
        obj.set(
            "result",
            &statement_outcome_to_js(&item.outcome, elapsed_ms),
        );
        arr.push(&obj.into_js());
    }
    arr.into()
}

pub fn definitions_to_js(defs: &[DefinitionInfo]) -> JsValue {
    let arr = Array::new();
    for def in defs {
        let obj = Obj::new();
        obj.str("name", &def.name);
        obj.str("source", &def.source);
        obj.bool("isPrelude", def.is_prelude);
        obj.bool("isNormalForm", def.is_normal_form);
        arr.push(&obj.into_js());
    }
    arr.into()
}

pub fn session_config_to_js(config: EvalConfig, format: FormatConfig) -> JsValue {
    let obj = Obj::new();
    #[allow(clippy::cast_precision_loss)]
    obj.num("maxSteps", config.max_steps as f64);
    if let Some(depth) = config.max_depth {
        #[allow(clippy::cast_precision_loss)]
        obj.num("maxDepth", depth as f64);
    }
    obj.bool("jets", config.jets);
    obj.bool("sharing", config.sharing);
    let notation = match format.notation {
        LambdaNotation::Ascii => "ascii",
        LambdaNotation::Unicode => "unicode",
        LambdaNotation::DeBruijn => "debruijn",
    };
    obj.str("notation", notation);
    obj.bool("numerals", format.numerals);
    obj.into_js()
}

pub fn define_result_to_js(recursive: bool) -> JsValue {
    let obj = Obj::new();
    obj.bool("recursive", recursive);
    obj.into_js()
}
