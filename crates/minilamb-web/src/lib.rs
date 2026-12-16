//! WebAssembly (`wasm-bindgen`) bindings for `minilamb`.

mod js;

use std::cell::OnceCell;

use minilamb::{
    EvalConfig, FormatConfig, Session as CoreSession, Stepper as CoreStepper, TraceMode,
    parse as core_parse, session,
};
use wasm_bindgen::prelude::*;

use crate::js::{
    JsAstNode, JsDefineResult, JsDefinitionArray, JsEvalOptions, JsEvalResult, JsFormatOptions,
    JsParseResult, JsScriptItemArray, JsSessionConfig, JsSessionOptions, JsStatementResult,
    JsStepperOptions, JsTraceOptions, JsTraceResult, JsTraceStep, JsTraceStepArray, ast_to_js,
    command_error, define_result_to_js, definitions_to_js, eval_outcome_to_js, now_ms,
    parse_error_to_js, parse_eval_config, parse_format, parse_include_ast, parse_prelude_flag,
    parse_result_to_js, parse_trace_mode, parse_trace_options, script_items_to_js,
    session_config_to_js, session_error_to_js, statement_outcome_to_js, trace_outcome_to_js,
    trace_step_to_js,
};

thread_local! {
    static STATELESS_SESSION: OnceCell<CoreSession> = const { OnceCell::new() };
}

fn with_bare<T>(f: impl FnOnce(&CoreSession) -> T) -> T {
    STATELESS_SESSION.with(|cell| {
        let s = cell.get_or_init(|| {
            let mut bare = CoreSession::bare();
            *bare.config_mut() = EvalConfig::wasm();
            bare
        });
        f(s)
    })
}

fn opt_val<T: Into<JsValue>>(opt: Option<T>) -> JsValue {
    opt.map_or(JsValue::UNDEFINED, Into::into)
}

/// Evaluates a standalone lambda calculus expression (no prelude definitions).
///
/// # Errors
/// Throws a structured `MinilambError` JS `Error` on invalid options, parse
/// errors, or evaluation failures.
#[wasm_bindgen]
pub fn evaluate(input: &str, options: Option<JsEvalOptions>) -> Result<JsEvalResult, JsValue> {
    let opts = opt_val(options);
    let config = parse_eval_config(&opts, EvalConfig::wasm())?;
    let format = parse_format(&opts, FormatConfig::default())?;
    let include_ast = parse_include_ast(&opts)?;

    with_bare(|session| {
        let start = now_ms();
        let outcome = session
            .eval_expr(input, Some(&config), format, include_ast)
            .map_err(|e| session_error_to_js(&e, input))?;
        let elapsed_ms = (now_ms() - start).max(0.0);
        Ok(eval_outcome_to_js(&outcome, elapsed_ms).unchecked_into())
    })
}

/// Traces normal-order reduction of a standalone expression step by step.
///
/// # Errors
/// Throws a structured `MinilambError` on invalid options, syntax errors, or
/// tracing errors.
#[wasm_bindgen]
pub fn trace(input: &str, options: Option<JsTraceOptions>) -> Result<JsTraceResult, JsValue> {
    let opts = opt_val(options);
    let trace_opts = parse_trace_options(&opts, FormatConfig::default())?;
    with_bare(|session| {
        let start = now_ms();
        let outcome = session
            .trace(input, &trace_opts)
            .map_err(|e| session_error_to_js(&e, input))?;
        let elapsed_ms = (now_ms() - start).max(0.0);
        Ok(trace_outcome_to_js(&outcome, elapsed_ms).unchecked_into())
    })
}

/// Parses an expression without evaluating it, returning formatted output and
/// AST.
///
/// # Errors
/// Throws a structured `MinilambError` on syntax errors.
#[wasm_bindgen]
pub fn parse(input: &str, options: Option<JsFormatOptions>) -> Result<JsParseResult, JsValue> {
    let opts = opt_val(options);
    let format = parse_format(&opts, FormatConfig::default())?;
    let expr = core_parse(input).map_err(|e| parse_error_to_js(&e, input))?;
    with_bare(|session| {
        let ast = session
            .ast(input, false)
            .map_err(|e| session_error_to_js(&e, input))?;
        let formatted = minilamb::trace::render_expr(&expr, format);
        Ok(parse_result_to_js(&formatted, &ast).unchecked_into())
    })
}

/// Returns metadata for all built-in prelude definitions.
#[wasm_bindgen]
#[must_use]
pub fn prelude() -> JsDefinitionArray {
    let session = CoreSession::new();
    let defs = session.definitions(true);
    definitions_to_js(&defs).unchecked_into()
}

/// Returns `true` if `source` has unclosed parentheses.
#[wasm_bindgen(js_name = isIncomplete)]
#[must_use]
pub fn is_incomplete(source: &str) -> bool {
    session::is_incomplete(source)
}

/// Stateful lambda calculus interpreter session with named definitions and
/// prelude.
#[wasm_bindgen]
pub struct Session {
    inner: CoreSession,
}

#[wasm_bindgen]
impl Session {
    /// Creates a new session (loading the prelude unless `prelude: false`).
    ///
    /// # Errors
    /// Throws if `options` contains invalid fields.
    #[wasm_bindgen(constructor)]
    pub fn new(options: Option<JsSessionOptions>) -> Result<Self, JsValue> {
        let opts = opt_val(options);
        let with_prelude = parse_prelude_flag(&opts)?;
        let mut inner = if with_prelude {
            CoreSession::new()
        } else {
            CoreSession::bare()
        };
        *inner.config_mut() = parse_eval_config(&opts, EvalConfig::wasm())?;
        *inner.format_mut() = parse_format(&opts, FormatConfig::default())?;
        Ok(Self { inner })
    }

    /// Creates a session without any prelude definitions.
    ///
    /// # Errors
    /// Throws if `options` contains invalid fields.
    pub fn bare(options: Option<JsSessionOptions>) -> Result<Self, JsValue> {
        let opts = opt_val(options);
        let mut inner = CoreSession::bare();
        *inner.config_mut() = parse_eval_config(&opts, EvalConfig::wasm())?;
        *inner.format_mut() = parse_format(&opts, FormatConfig::default())?;
        Ok(Self { inner })
    }

    /// Evaluates an expression against the session's definitions without
    /// mutating it.
    ///
    /// # Errors
    /// Throws a structured `MinilambError` on parse, evaluation, or option
    /// errors.
    pub fn eval(
        &self,
        input: &str,
        options: Option<JsEvalOptions>,
    ) -> Result<JsEvalResult, JsValue> {
        let opts = opt_val(options);
        let config = parse_eval_config(&opts, *self.inner.config())?;
        let format = parse_format(&opts, *self.inner.format())?;
        let include_ast = parse_include_ast(&opts)?;

        let start = now_ms();
        let outcome = self
            .inner
            .eval_expr(input, Some(&config), format, include_ast)
            .map_err(|e| session_error_to_js(&e, input))?;
        let elapsed_ms = (now_ms() - start).max(0.0);
        Ok(eval_outcome_to_js(&outcome, elapsed_ms).unchecked_into())
    }

    /// Executes a single statement (`name = expr`, `expr`, or `:command`).
    ///
    /// # Errors
    /// Throws a structured `MinilambError` on parse, command, or evaluation
    /// errors.
    pub fn execute(&mut self, statement: &str) -> Result<JsStatementResult, JsValue> {
        let start = now_ms();
        let outcome = self
            .inner
            .execute_structured(statement)
            .map_err(|e| session_error_to_js(&e, statement))?;
        let elapsed_ms = (now_ms() - start).max(0.0);
        Ok(statement_outcome_to_js(&outcome, elapsed_ms).unchecked_into())
    }

    /// Executes a multi-statement `.lc` script.
    ///
    /// # Errors
    /// Throws a structured `MinilambError` (with `scriptLine`) on the first
    /// failure.
    #[wasm_bindgen(js_name = executeScript)]
    pub fn execute_script(&mut self, source: &str) -> Result<JsScriptItemArray, JsValue> {
        let start = now_ms();
        let items = self
            .inner
            .execute_script(source)
            .map_err(|e| session_error_to_js(&e, source))?;
        let elapsed_ms = (now_ms() - start).max(0.0);
        Ok(script_items_to_js(&items, elapsed_ms).unchecked_into())
    }

    /// Traces normal-order reduction of `input` using this session's
    /// definitions.
    ///
    /// # Errors
    /// Throws a structured `MinilambError` on parse, option, or tracing errors.
    pub fn trace(
        &self,
        input: &str,
        options: Option<JsTraceOptions>,
    ) -> Result<JsTraceResult, JsValue> {
        let opts = opt_val(options);
        let trace_opts = parse_trace_options(&opts, *self.inner.format())?;
        let start = now_ms();
        let outcome = self
            .inner
            .trace(input, &trace_opts)
            .map_err(|e| session_error_to_js(&e, input))?;
        let elapsed_ms = (now_ms() - start).max(0.0);
        Ok(trace_outcome_to_js(&outcome, elapsed_ms).unchecked_into())
    }

    /// Parses and resolves definitions in `input` without evaluating it.
    ///
    /// # Errors
    /// Throws a structured `MinilambError` on parse errors.
    pub fn resolve(
        &self,
        input: &str,
        options: Option<JsFormatOptions>,
    ) -> Result<JsParseResult, JsValue> {
        let opts = opt_val(options);
        let format = parse_format(&opts, *self.inner.format())?;
        let expr = self
            .inner
            .resolve(input)
            .map_err(|e| session_error_to_js(&e, input))?;
        let ast = self
            .inner
            .ast(input, false)
            .map_err(|e| session_error_to_js(&e, input))?;
        let formatted = minilamb::trace::render_expr(&expr, format);
        Ok(parse_result_to_js(&formatted, &ast).unchecked_into())
    }

    /// Creates an incremental [`Stepper`] for interactive step-by-step
    /// debugging.
    ///
    /// # Errors
    /// Throws a structured `MinilambError` on parse or option errors.
    #[wasm_bindgen(js_name = createStepper)]
    pub fn create_stepper(
        &self,
        input: &str,
        options: Option<JsStepperOptions>,
    ) -> Result<Stepper, JsValue> {
        let opts = opt_val(options);
        let mode = parse_trace_mode(&opts)?;
        let inner = self
            .inner
            .create_stepper(input, mode)
            .map_err(|e| session_error_to_js(&e, input))?;
        Ok(Stepper {
            inner,
            default_format: *self.inner.format(),
        })
    }

    /// Defines or overwrites `name = expr`.
    ///
    /// # Errors
    /// Throws a structured `MinilambError` if `name` is invalid or `expr` fails
    /// to parse.
    pub fn define(&mut self, name: &str, expr: &str) -> Result<JsDefineResult, JsValue> {
        let recursive = self
            .inner
            .define(name, expr)
            .map_err(|e| session_error_to_js(&e, expr))?;
        Ok(define_result_to_js(recursive).unchecked_into())
    }

    pub fn undefine(&mut self, name: &str) -> bool {
        self.inner.undefine(name)
    }

    pub fn reset(&mut self, with_prelude: Option<bool>) {
        self.inner.reset(with_prelude.unwrap_or(true));
    }

    #[wasm_bindgen(js_name = isDefined)]
    #[must_use]
    pub fn is_defined(&self, name: &str) -> bool {
        self.inner.is_defined(name)
    }

    #[must_use]
    pub fn definitions(&self, include_prelude: Option<bool>) -> JsDefinitionArray {
        let defs = self.inner.definitions(include_prelude.unwrap_or(false));
        definitions_to_js(&defs).unchecked_into()
    }

    /// Returns the original definition source string for `name`.
    ///
    /// # Errors
    /// Throws if `name` is not defined.
    pub fn show(&self, name: &str) -> Result<String, JsValue> {
        self.inner
            .definition(name)
            .map(|d| d.source)
            .ok_or_else(|| command_error(&format!("'{name}' is not defined")))
    }

    /// Exports non-prelude user definitions as standalone `.lc` statements.
    #[wasm_bindgen(js_name = exportDefinitions)]
    #[must_use]
    pub fn export_definitions(&self) -> String {
        self.inner.export_user_definitions()
    }

    /// Updates evaluation and formatting defaults for this session.
    ///
    /// # Errors
    /// Throws if `options` contains invalid values.
    #[wasm_bindgen(js_name = setConfig)]
    pub fn set_config(&mut self, options: JsEvalOptions) -> Result<(), JsValue> {
        let opts: JsValue = options.into();
        let next_cfg = parse_eval_config(&opts, *self.inner.config())?;
        let next_fmt = parse_format(&opts, *self.inner.format())?;
        *self.inner.config_mut() = next_cfg;
        *self.inner.format_mut() = next_fmt;
        Ok(())
    }

    #[wasm_bindgen(js_name = getConfig)]
    #[must_use]
    pub fn get_config(&self) -> JsSessionConfig {
        session_config_to_js(*self.inner.config(), *self.inner.format()).unchecked_into()
    }
}

/// Incremental single-step normal-order reduction debugger.
#[wasm_bindgen]
pub struct Stepper {
    inner: CoreStepper,
    default_format: FormatConfig,
}

#[wasm_bindgen]
impl Stepper {
    /// Creates a standalone stepper directly from `input` without prelude
    /// definitions.
    ///
    /// # Errors
    /// Throws a structured `MinilambError` on parse or option errors.
    #[wasm_bindgen(constructor)]
    pub fn new(input: &str, options: Option<JsStepperOptions>) -> Result<Self, JsValue> {
        let opts = opt_val(options);
        let mode = parse_trace_mode(&opts)?;
        let inner = with_bare(|session| session.create_stepper(input, mode))
            .map_err(|e| session_error_to_js(&e, input))?;
        Ok(Self {
            inner,
            default_format: FormatConfig::default(),
        })
    }

    /// Advances by one beta step and returns the new `TraceStep`, or
    /// `undefined` if done.
    ///
    /// # Errors
    /// Throws a structured `MinilambError` on invalid step or format options.
    pub fn step(
        &mut self,
        options: Option<JsFormatOptions>,
    ) -> Result<Option<JsTraceStep>, JsValue> {
        let opts = opt_val(options);
        let format = parse_format(&opts, self.default_format)?;
        let progressed = self.inner.advance().map_err(|e| js::eval_error_to_js(&e))?;
        if !progressed {
            return Ok(None);
        }
        let step = self.inner.current(format, true);
        Ok(Some(trace_step_to_js(&step).unchecked_into()))
    }

    /// Advances up to `count` steps and returns all reached `TraceStep`
    /// objects.
    ///
    /// # Errors
    /// Throws a structured `MinilambError` on invalid step or format options.
    #[wasm_bindgen(js_name = stepMany)]
    pub fn step_many(
        &mut self,
        count: usize,
        options: Option<JsFormatOptions>,
    ) -> Result<JsTraceStepArray, JsValue> {
        let opts = opt_val(options);
        let format = parse_format(&opts, self.default_format)?;
        let arr = js_sys::Array::new();
        for _ in 0..count {
            let progressed = self.inner.advance().map_err(|e| js::eval_error_to_js(&e))?;
            if !progressed {
                break;
            }
            let step = self.inner.current(format, true);
            arr.push(&trace_step_to_js(&step));
        }
        Ok(arr.unchecked_into())
    }

    /// Returns the current step without advancing.
    ///
    /// # Errors
    /// Throws if `options` contains invalid format fields.
    pub fn current(&self, options: Option<JsFormatOptions>) -> Result<JsTraceStep, JsValue> {
        let opts = opt_val(options);
        let format = parse_format(&opts, self.default_format)?;
        let step = self.inner.current(format, true);
        Ok(trace_step_to_js(&step).unchecked_into())
    }

    #[wasm_bindgen(getter, js_name = stepCount)]
    #[must_use]
    #[allow(clippy::missing_const_for_fn)]
    pub fn step_count(&self) -> usize {
        self.inner.step_count()
    }

    #[wasm_bindgen(getter, js_name = isDone)]
    #[must_use]
    #[allow(clippy::missing_const_for_fn)]
    pub fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn mode(&self) -> String {
        match self.inner.mode() {
            TraceMode::Canonical => "canonical".into(),
            TraceMode::Named => "named".into(),
        }
    }

    #[must_use]
    pub fn ast(&self) -> JsAstNode {
        ast_to_js(&self.inner.current_ast()).unchecked_into()
    }
}
