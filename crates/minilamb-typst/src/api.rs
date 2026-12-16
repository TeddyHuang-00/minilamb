//! Typst request decoding, session state, and CBOR response encoding.

use std::cell::RefCell;

use minilamb::{
    AstNode, EvalConfig, EvalOutcome, FormatConfig, LambdaNotation, RedexHighlight, ScriptItem,
    Session, StatementOutcome, Stats, TraceMode, TraceOptions, TraceStep, WASM_MAX_DEPTH,
    WASM_MEMO_LIMIT,
};

use crate::cbor::{self, CborValue};

const DEFAULT_TYPST_MAX_STEPS: usize = 500_000;
const DEFAULT_TYPST_TRACE_STEPS: usize = 100;

thread_local! {
    static SESSION: RefCell<Session> = RefCell::new(default_typst_session());
}

const fn default_typst_config() -> EvalConfig {
    EvalConfig {
        max_steps: DEFAULT_TYPST_MAX_STEPS,
        jets: true,
        sharing: true,
        max_depth: Some(WASM_MAX_DEPTH),
        memo_limit: WASM_MEMO_LIMIT,
    }
}

fn default_typst_session() -> Session {
    let mut session = Session::new();
    *session.config_mut() = default_typst_config();
    session
}

fn decode_map_or_empty(bytes: &[u8]) -> Result<CborValue, String> {
    if bytes.is_empty() {
        return Ok(CborValue::Map(Vec::new()));
    }
    cbor::decode(bytes).map_err(|e| format!("invalid CBOR request: {e}"))
}

fn require_str<'a>(req: &'a CborValue, key: &str) -> Result<&'a str, String> {
    req.get(key)
        .and_then(CborValue::as_str)
        .ok_or_else(|| format!("missing string field '{key}'"))
}

fn parse_notation(req: &CborValue) -> Result<LambdaNotation, String> {
    match req.get("notation").and_then(CborValue::as_str) {
        None | Some("ascii") => Ok(LambdaNotation::Ascii),
        Some("unicode") => Ok(LambdaNotation::Unicode),
        Some("debruijn") => Ok(LambdaNotation::DeBruijn),
        Some(other) => Err(format!(
            "unknown notation '{other}' (expected 'ascii', 'unicode', or 'debruijn')"
        )),
    }
}

fn parse_format(req: &CborValue) -> Result<FormatConfig, String> {
    Ok(FormatConfig {
        notation: parse_notation(req)?,
        numerals: req
            .get("numerals")
            .and_then(CborValue::as_bool)
            .unwrap_or(true),
    })
}

fn apply_config_overrides(req: &CborValue, base: EvalConfig) -> EvalConfig {
    let mut cfg = base;
    if let Some(jets) = req.get("jets").and_then(CborValue::as_bool) {
        cfg.jets = jets;
    }
    if let Some(sharing) = req.get("sharing").and_then(CborValue::as_bool) {
        cfg.sharing = sharing;
    }
    if let Some(max_steps) = req.get("max_steps").and_then(CborValue::as_usize) {
        cfg.max_steps = max_steps;
    }
    if let Some(max_depth_val) = req.get("max_depth") {
        cfg.max_depth = match max_depth_val {
            CborValue::Null => None,
            _ => max_depth_val.as_usize().or(cfg.max_depth),
        };
    }
    cfg
}

fn with_effective_session<T>(
    req: &CborValue,
    f: impl FnOnce(&Session) -> Result<T, String>,
) -> Result<T, String> {
    let custom_prelude = req.get("prelude").and_then(CborValue::as_bool);
    let extra_defs = req.get("defs").and_then(CborValue::as_str);

    if custom_prelude == Some(false) || extra_defs.is_some() {
        let mut temp = if custom_prelude == Some(false) {
            let mut bare = Session::bare();
            *bare.config_mut() = default_typst_config();
            bare
        } else {
            SESSION.with(|cell| cell.borrow().clone())
        };
        if let Some(defs) = extra_defs {
            temp.execute_script(defs).map_err(|e| e.to_string())?;
        }
        return f(&temp);
    }

    SESSION.with(|cell| f(&cell.borrow()))
}

fn encode_numeral_fields(entries: &mut Vec<(String, CborValue)>, numeral: Option<u64>) {
    let Some(n) = numeral else {
        return;
    };
    // Typst integers are signed i64; omit `numeral` when it would overflow i64
    // and always provide exact `numeral_str`.
    if let Ok(signed) = i64::try_from(n) {
        entries.push(("numeral".into(), CborValue::Int(signed)));
    }
    entries.push(("numeral_str".into(), CborValue::Text(n.to_string())));
}

fn encode_stats(stats: Stats) -> CborValue {
    CborValue::Map(vec![
        (
            "beta_steps".into(),
            CborValue::UInt(stats.beta_steps as u64),
        ),
        ("jet_hits".into(), CborValue::UInt(stats.jet_hits as u64)),
        ("memo_hits".into(), CborValue::UInt(stats.memo_hits as u64)),
    ])
}

fn encode_ast(node: &AstNode) -> CborValue {
    match node {
        AstNode::Bound(index) => CborValue::Map(vec![
            ("kind".into(), CborValue::Text("bound".into())),
            ("index".into(), CborValue::UInt(*index as u64)),
        ]),
        AstNode::Free(name) => CborValue::Map(vec![
            ("kind".into(), CborValue::Text("free".into())),
            ("name".into(), CborValue::Text(name.clone())),
        ]),
        AstNode::Num(val) => {
            let mut entries = vec![
                ("kind".into(), CborValue::Text("num".into())),
                ("value_str".into(), CborValue::Text(val.to_string())),
            ];
            if let Ok(signed) = i64::try_from(*val) {
                entries.push(("value".into(), CborValue::Int(signed)));
            }
            CborValue::Map(entries)
        }
        AstNode::Abs { param, level, body } => {
            let mut entries = vec![
                ("kind".into(), CborValue::Text("abs".into())),
                ("level".into(), CborValue::UInt(*level as u64)),
                ("body".into(), encode_ast(body)),
            ];
            if let Some(p) = param {
                entries.push(("param".into(), CborValue::Text(p.clone())));
            }
            CborValue::Map(entries)
        }
        AstNode::App(items) => CborValue::Map(vec![
            ("kind".into(), CborValue::Text("app".into())),
            (
                "items".into(),
                CborValue::Array(items.iter().map(encode_ast).collect()),
            ),
        ]),
    }
}

fn encode_eval_outcome(outcome: &EvalOutcome) -> CborValue {
    let mut entries = vec![
        ("output".into(), CborValue::Text(outcome.output.clone())),
        (
            "aliases".into(),
            CborValue::Array(
                outcome
                    .aliases
                    .iter()
                    .cloned()
                    .map(CborValue::Text)
                    .collect(),
            ),
        ),
        ("stats".into(), encode_stats(outcome.stats)),
    ];
    encode_numeral_fields(&mut entries, outcome.numeral);
    if let Some(ast) = &outcome.ast {
        entries.push(("ast".into(), encode_ast(ast)));
    }
    CborValue::Map(entries)
}

fn encode_redex(hl: RedexHighlight) -> CborValue {
    CborValue::Map(vec![
        (
            "redex".into(),
            CborValue::Array(vec![
                CborValue::UInt(hl.redex.start as u64),
                CborValue::UInt(hl.redex.end as u64),
            ]),
        ),
        (
            "lambda".into(),
            CborValue::Array(vec![
                CborValue::UInt(hl.lambda.start as u64),
                CborValue::UInt(hl.lambda.end as u64),
            ]),
        ),
        (
            "arg".into(),
            CborValue::Array(vec![
                CborValue::UInt(hl.arg.start as u64),
                CborValue::UInt(hl.arg.end as u64),
            ]),
        ),
    ])
}

fn encode_trace_step(step: &TraceStep) -> CborValue {
    let mut entries = vec![
        ("step".into(), CborValue::UInt(step.step as u64)),
        ("output".into(), CborValue::Text(step.output.clone())),
    ];
    encode_numeral_fields(&mut entries, step.numeral);
    if let Some(hl) = step.next_redex {
        entries.push(("redex".into(), encode_redex(hl)));
    }
    CborValue::Map(entries)
}

fn encode_script_item(item: &ScriptItem) -> CborValue {
    let mut entries = vec![
        ("line".into(), CborValue::UInt(item.line as u64)),
        ("statement".into(), CborValue::Text(item.statement.clone())),
    ];
    match &item.outcome {
        StatementOutcome::Empty => {
            entries.push(("kind".into(), CborValue::Text("empty".into())));
        }
        StatementOutcome::Defined {
            name,
            source,
            recursive,
        } => {
            entries.push(("kind".into(), CborValue::Text("defined".into())));
            entries.push(("name".into(), CborValue::Text(name.clone())));
            entries.push(("source".into(), CborValue::Text(source.clone())));
            entries.push(("recursive".into(), CborValue::Bool(*recursive)));
        }
        StatementOutcome::Evaluated(out) => {
            entries.push(("kind".into(), CborValue::Text("evaluated".into())));
            entries.push(("output".into(), CborValue::Text(out.output.clone())));
            entries.push((
                "aliases".into(),
                CborValue::Array(out.aliases.iter().cloned().map(CborValue::Text).collect()),
            ));
            entries.push(("stats".into(), encode_stats(out.stats)));
            encode_numeral_fields(&mut entries, out.numeral);
        }
        StatementOutcome::CommandOutput(text) => {
            entries.push(("kind".into(), CborValue::Text("command".into())));
            entries.push(("output".into(), CborValue::Text(text.clone())));
        }
        StatementOutcome::Quit => {
            entries.push(("kind".into(), CborValue::Text("quit".into())));
        }
    }
    CborValue::Map(entries)
}

/// Transition function: resets and configures the linear-memory session.
///
/// # Errors
/// Returns an error string if the CBOR request is malformed.
pub fn session_init(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let req = decode_map_or_empty(bytes)?;
    let with_prelude = req
        .get("prelude")
        .and_then(CborValue::as_bool)
        .unwrap_or(true);
    let mut next = if with_prelude {
        Session::new()
    } else {
        Session::bare()
    };
    *next.config_mut() = apply_config_overrides(&req, default_typst_config());
    *next.format_mut() = parse_format(&req)?;
    SESSION.with(|cell| {
        *cell.borrow_mut() = next;
    });
    Ok(Vec::new())
}

/// Transition function: executes a `.lc` script of definitions/commands on the
/// linear-memory session.
///
/// # Errors
/// Returns an error string if UTF-8 decoding or script execution fails.
pub fn session_exec(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let script = std::str::from_utf8(bytes).map_err(|_| "script must be valid UTF-8".to_owned())?;
    SESSION.with(|cell| {
        let mut session = cell.borrow_mut();
        session.execute_script(script).map_err(|e| e.to_string())?;
        Ok(Vec::new())
    })
}

/// Pure query: evaluates an expression against the current (or overridden)
/// session.
///
/// # Errors
/// Returns an error string on invalid CBOR, parse errors, or evaluation
/// failures.
pub fn eval(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let req = decode_map_or_empty(bytes)?;
    let code = require_str(&req, "code")?;
    let format = parse_format(&req)?;
    let include_ast = req
        .get("include_ast")
        .and_then(CborValue::as_bool)
        .unwrap_or(false);
    with_effective_session(&req, |session| {
        let cfg = apply_config_overrides(&req, *session.config());
        let outcome = session
            .eval_expr(code, Some(&cfg), format, include_ast)
            .map_err(|e| e.to_string())?;
        Ok(cbor::encode(&encode_eval_outcome(&outcome)))
    })
}

/// Pure query: runs a multi-statement script on a clone of the current session.
///
/// # Errors
/// Returns an error string on invalid CBOR or failing script statements.
pub fn run(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let req = decode_map_or_empty(bytes)?;
    let script = require_str(&req, "script")?;
    let format = parse_format(&req)?;
    with_effective_session(&req, |session| {
        let mut cloned = session.clone();
        *cloned.config_mut() = apply_config_overrides(&req, *session.config());
        *cloned.format_mut() = format;
        let items = cloned.execute_script(script).map_err(|e| e.to_string())?;
        let encoded = CborValue::Array(items.iter().map(encode_script_item).collect());
        Ok(cbor::encode(&encoded))
    })
}

/// Pure query: traces normal-order reduction step by step.
///
/// # Errors
/// Returns an error string on invalid CBOR, parse errors, or tracing failures.
pub fn trace(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let req = decode_map_or_empty(bytes)?;
    let code = require_str(&req, "code")?;
    let mode = match req.get("mode").and_then(CborValue::as_str) {
        None | Some("canonical") => TraceMode::Canonical,
        Some("named") => TraceMode::Named,
        Some(other) => {
            return Err(format!(
                "unknown trace mode '{other}' (expected 'canonical' or 'named')"
            ));
        }
    };
    let max_steps = req
        .get("max_steps")
        .and_then(CborValue::as_usize)
        .unwrap_or(DEFAULT_TYPST_TRACE_STEPS);
    let highlight_redex = req
        .get("highlight")
        .and_then(CborValue::as_bool)
        .unwrap_or(true);
    let options = TraceOptions {
        mode,
        max_steps,
        format: parse_format(&req)?,
        highlight_redex,
    };
    with_effective_session(&req, |session| {
        let outcome = session.trace(code, &options).map_err(|e| e.to_string())?;
        let resp = CborValue::Map(vec![
            (
                "steps".into(),
                CborValue::Array(outcome.steps.iter().map(encode_trace_step).collect()),
            ),
            ("completed".into(), CborValue::Bool(outcome.completed)),
            (
                "aliases".into(),
                CborValue::Array(
                    outcome
                        .aliases
                        .iter()
                        .cloned()
                        .map(CborValue::Text)
                        .collect(),
                ),
            ),
        ]);
        Ok(cbor::encode(&resp))
    })
}

/// Pure query: lists defined symbols in the current session.
///
/// # Errors
/// Returns an error string on invalid CBOR input.
pub fn env(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let req = decode_map_or_empty(bytes)?;
    let include_prelude = req
        .get("include_prelude")
        .and_then(CborValue::as_bool)
        .unwrap_or(false);
    with_effective_session(&req, |session| {
        let defs = session
            .definitions(include_prelude)
            .into_iter()
            .map(|d| {
                CborValue::Map(vec![
                    ("name".into(), CborValue::Text(d.name)),
                    ("source".into(), CborValue::Text(d.source)),
                    ("is_prelude".into(), CborValue::Bool(d.is_prelude)),
                    ("is_normal_form".into(), CborValue::Bool(d.is_normal_form)),
                ])
            })
            .collect();
        Ok(cbor::encode(&CborValue::Array(defs)))
    })
}

/// Pure query: parses (and optionally normalizes) an expression into an AST.
///
/// # Errors
/// Returns an error string on invalid CBOR, parse errors, or evaluation
/// failures.
pub fn ast(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let req = decode_map_or_empty(bytes)?;
    let code = require_str(&req, "code")?;
    let normalize = req
        .get("normalize")
        .and_then(CborValue::as_bool)
        .unwrap_or(false);
    with_effective_session(&req, |session| {
        let node = session.ast(code, normalize).map_err(|e| e.to_string())?;
        Ok(cbor::encode(&encode_ast(&node)))
    })
}

/// Pure zero-CBOR convenience query: evaluates a UTF-8 expression directly.
///
/// # Errors
/// Returns an error string on invalid UTF-8, parse errors, or evaluation
/// errors.
pub fn eval_str(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let code =
        std::str::from_utf8(bytes).map_err(|_| "expression must be valid UTF-8".to_owned())?;
    SESSION.with(|cell| {
        let session = cell.borrow();
        let outcome = session
            .eval_expr(code, None, *session.format(), false)
            .map_err(|e| e.to_string())?;
        Ok(outcome.output.into_bytes())
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn eval_and_transition_round_trip() {
        session_init(&cbor::encode(&CborValue::Map(vec![(
            "prelude".into(),
            CborValue::Bool(true),
        )])))
        .unwrap();
        session_exec(b"sq = \\n. mul n n").unwrap();

        let req = cbor::encode(&CborValue::Map(vec![
            ("code".into(), CborValue::Text("sq 7".into())),
            ("include_ast".into(), CborValue::Bool(true)),
        ]));
        let resp = cbor::decode(&eval(&req).unwrap()).unwrap();
        assert_eq!(resp.get("output").and_then(CborValue::as_str), Some("49"));
        assert_eq!(resp.get("numeral").and_then(CborValue::as_u64), Some(49));
        assert!(resp.get("ast").is_some());

        assert_eq!(eval_str(b"sq 5").unwrap(), b"25");
    }

    #[test]
    fn trace_returns_redex_spans_and_supports_named_mode() {
        let req = cbor::encode(&CborValue::Map(vec![
            ("code".into(), CborValue::Text(r"(\x y. x) a b".into())),
            ("mode".into(), CborValue::Text("named".into())),
            ("highlight".into(), CborValue::Bool(true)),
        ]));
        let resp = cbor::decode(&trace(&req).unwrap()).unwrap();
        assert_eq!(
            resp.get("completed").and_then(CborValue::as_bool),
            Some(true)
        );
        let CborValue::Array(steps) = resp.get("steps").unwrap() else {
            panic!("expected steps array");
        };
        assert_eq!(steps.len(), 3);
        assert!(steps[0].get("redex").is_some());
        assert_eq!(
            steps[2].get("output").and_then(CborValue::as_str),
            Some("a")
        );
    }
}
