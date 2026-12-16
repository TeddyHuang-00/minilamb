//! A minimal lambda calculus library.
//!
//! - [`parse`] reads the single supported syntax: `\x y. body`, application by
//!   juxtaposition, parentheses, and numerals as Church numerals.
//! - [`evaluate`] reduces to normal form in normal order. Recognised Church
//!   arithmetic (`add`, `mul`, `pred`, ...) applied to numerals is computed
//!   natively ("jets"); [`EvalConfig::jets`] turns this off.
//! - [`Session`] is the interpreter behind the `minilamb` binary: named
//!   definitions, recursion by self-reference, and `:commands`.
//! - [`mod@reference`] keeps the original step-by-step evaluator on [`Expr`]
//!   for tracing and as a correctness oracle.
//!
//! # Jets and laziness
//!
//! A jet fires only when the recognised combinator is applied to arguments
//! that normalize to numerals, and the result is the same normal form plain
//! reduction would reach. To find out whether an argument is a numeral, the
//! evaluator normalizes it first. Normal order would never evaluate an
//! argument that the function discards, so for a contrived term such as
//! `add (\f x. f) omega` the jet attempt diverges where plain reduction
//! terminates. The step limit still applies, and `jets: false` restores pure
//! normal order.
//!
//! ```
//! use minilamb::{Reply, Session, parse, evaluate};
//!
//! let expr = parse(r"(\x y. x) a b").unwrap();
//! assert_eq!(evaluate(&expr, 100).unwrap().to_string(), "a");
//!
//! let mut session = Session::new();
//! session.execute(r"square = \n. mul n n").unwrap();
//! assert_eq!(session.execute("square 12").unwrap(), Reply::Output("144".into()));
//! ```

pub mod eval;
pub mod expr;
mod jets;
pub mod parser;
pub mod print;
pub mod reference;
pub mod session;
mod term;
pub mod trace;

use anyhow::Result;
pub use eval::{
    DEFAULT_MEMO_LIMIT, EvalConfig, EvaluationError, Stats, WASM_MAX_DEPTH, WASM_MEMO_LIMIT,
    evaluate, evaluate_with,
};
pub use expr::{Expr, IntoExpr};
pub use parser::{MAX_PARSE_DEPTH, ParseError, SourceLocation, parse};
pub use print::{FormatConfig, LambdaNotation};
pub use reference::{reduce_once, replace, shift, simplify, substitute};
pub use session::{
    DefinitionInfo, EvalOutcome, PRELUDE, Reply, ScriptItem, Session, SessionError,
    StatementOutcome,
};
pub use term::AstNode;
pub use trace::{
    NamedExpr, RedexHighlight, Span, Stepper, TraceMode, TraceOptions, TraceOutcome, TraceStep,
    trace_expr, trace_named,
};

/// Parse and evaluate a lambda calculus expression.
///
/// # Errors
/// Returns an error if parsing fails or evaluation exceeds the step limit.
///
/// # Examples
/// ```
/// use minilamb::parse_and_evaluate;
///
/// let result = parse_and_evaluate(r"(\x. x) (\y. y)", 100).unwrap();
/// assert_eq!(result.to_string(), r"\a. a");
/// ```
pub fn parse_and_evaluate(input: &str, max_steps: usize) -> Result<Expr> {
    let expr = parse(input)?;
    Ok(evaluate(&expr, max_steps)?)
}
