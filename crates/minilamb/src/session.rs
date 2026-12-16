//! Interpreter session: named definitions, evaluation and `:commands`.
//!
//! Names are resolved when a statement is parsed: a definition captures the
//! current meaning of every name it mentions, like a sequence of `let`s. A
//! definition that mentions its own name is recursive and is compiled to
//! `Y (\name. body)`.

use std::{cell::OnceCell, collections::BTreeMap, fmt::Write, rc::Rc};

use thiserror::Error;

use crate::{
    eval::{EvalConfig, EvaluationError, Machine, Stats},
    expr::Expr,
    parser::{
        ParseError, Statement, parse_statement, parse_statement_with, parse_term, parse_term_with,
    },
    print::{FormatConfig, render, render_with},
    term::{AstNode, Term, abstract_free},
    trace::{
        NamedBuilder, NamedExpr, Stepper, TraceMode, TraceOptions, TraceOutcome, trace_expr,
        trace_named,
    },
};

/// Source of the standard definitions loaded by [`Session::new`].
pub const PRELUDE: &str = include_str!("prelude.lc");

const HELP: &str = r"Syntax
  \x y. body       function of x and y (extends as far right as possible)
  f x y            application, left associative: (f x) y
  (expr)           grouping
  42               Church numeral
  name = expr      definition; may refer to itself for recursion
  -- text          comment
  Lines that start with whitespace continue the previous statement.

Commands
  :env             list defined names
  :show NAME       print the source of a definition
  :load FILE       run the statements in FILE
  :jets [on|off]   pattern-detected native arithmetic (default on)
  :sharing [on|off] reuse normal forms of duplicated closed terms (default on)
  :stats [on|off]  print step counts and time after each result
  :limit [N]       maximum number of reduction steps
  :help            this text
  :quit            leave";

/// Errors reported by [`Session::execute`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SessionError {
    #[error(transparent)]
    Parse(#[from] ParseError),
    #[error(transparent)]
    Eval(#[from] EvaluationError),
    #[error("{0}")]
    Command(String),
    #[error("cannot read {path}: {message}")]
    Io { path: String, message: String },
    #[error("{origin}:{line}: {source}")]
    Script {
        origin: String,
        line: usize,
        source: Box<Self>,
    },
}

/// What the caller should do after a statement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reply {
    /// Nothing to print (definitions, blank lines).
    Silent,
    /// Text to print.
    Output(String),
    /// The user asked to leave.
    Quit,
}

/// Metadata for one defined symbol in a [`Session`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefinitionInfo {
    pub name: String,
    pub source: String,
    pub is_prelude: bool,
    pub is_normal_form: bool,
}

/// Structured evaluation outcome returned by [`Session::eval_expr`] and
/// [`Session::execute_structured`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalOutcome {
    pub output: String,
    pub numeral: Option<u64>,
    pub aliases: Vec<String>,
    pub stats: Stats,
    pub ast: Option<AstNode>,
}

/// Structured result of executing a single interpreter statement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StatementOutcome {
    Empty,
    Defined {
        name: String,
        source: String,
        recursive: bool,
    },
    Evaluated(EvalOutcome),
    CommandOutput(String),
    Quit,
}

/// One statement result from [`Session::execute_script`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptItem {
    pub line: usize,
    pub statement: String,
    pub outcome: StatementOutcome,
}

#[derive(Debug, Clone)]
struct Definition {
    term: Term,
    named: Rc<NamedExpr>,
    source: Rc<str>,
    is_prelude: bool,
}

thread_local! {
    static PRELUDE_DEFS: OnceCell<Rc<BTreeMap<String, Definition>>> = const { OnceCell::new() };
}

fn prelude_defs() -> Rc<BTreeMap<String, Definition>> {
    PRELUDE_DEFS.with(|cell| {
        Rc::clone(cell.get_or_init(|| {
            let mut map = BTreeMap::new();
            if let Ok(defs) = load_prelude_definitions(PRELUDE) {
                for (name, def) in defs {
                    map.insert(name, def);
                }
            }
            Rc::new(map)
        }))
    })
}

/// An interpreter session.
///
/// # Examples
/// ```
/// use minilamb::{Reply, Session};
///
/// let mut session = Session::new();
/// session.execute(r"fact = \n. if (iszero n) 1 (mul n (fact (pred n)))").unwrap();
/// assert_eq!(session.execute("fact 5").unwrap(), Reply::Output("120".into()));
/// ```
#[derive(Debug, Clone)]
pub struct Session {
    defs: Rc<BTreeMap<String, Definition>>,
    config: EvalConfig,
    format: FormatConfig,
    show_stats: bool,
}

impl Default for Session {
    fn default() -> Self {
        Self::new()
    }
}

impl Session {
    /// A session with the [`PRELUDE`] loaded.
    #[must_use]
    pub fn new() -> Self {
        Self {
            defs: prelude_defs(),
            config: EvalConfig::default(),
            format: FormatConfig::default(),
            show_stats: false,
        }
    }

    /// A session without any definitions.
    #[must_use]
    pub fn bare() -> Self {
        Self {
            defs: Rc::new(BTreeMap::new()),
            config: EvalConfig::default(),
            format: FormatConfig::default(),
            show_stats: false,
        }
    }

    #[must_use]
    pub const fn config(&self) -> &EvalConfig {
        &self.config
    }

    pub const fn config_mut(&mut self) -> &mut EvalConfig {
        &mut self.config
    }

    #[must_use]
    pub const fn format(&self) -> &FormatConfig {
        &self.format
    }

    pub const fn format_mut(&mut self) -> &mut FormatConfig {
        &mut self.format
    }

    pub const fn set_show_stats(&mut self, show: bool) {
        self.show_stats = show;
    }

    #[must_use]
    pub fn is_defined(&self, name: &str) -> bool {
        self.defs.contains_key(name)
    }

    /// Resets the session, optionally reloading [`PRELUDE`].
    pub fn reset(&mut self, with_prelude: bool) {
        self.defs = if with_prelude {
            prelude_defs()
        } else {
            Rc::new(BTreeMap::new())
        };
    }

    /// Lists defined symbols in alphabetical order.
    #[must_use]
    pub fn definitions(&self, include_prelude: bool) -> Vec<DefinitionInfo> {
        self.defs
            .iter()
            .filter(|(_, def)| include_prelude || !def.is_prelude)
            .map(|(name, def)| DefinitionInfo {
                name: name.clone(),
                source: def.source.to_string(),
                is_prelude: def.is_prelude,
                is_normal_form: def.term.nf(),
            })
            .collect()
    }

    /// Looks up metadata for a single definition.
    #[must_use]
    pub fn definition(&self, name: &str) -> Option<DefinitionInfo> {
        self.defs.get(name).map(|def| DefinitionInfo {
            name: name.to_owned(),
            source: def.source.to_string(),
            is_prelude: def.is_prelude,
            is_normal_form: def.term.nf(),
        })
    }

    /// Exports non-prelude definitions as standalone `.lc` statements.
    #[must_use]
    pub fn export_user_definitions(&self) -> String {
        let mut out = String::new();
        for (name, def) in self.defs.iter().filter(|(_, d)| !d.is_prelude) {
            if !out.is_empty() {
                out.push('\n');
            }
            let _ = write!(out, "{name} = {}", render(&def.term));
        }
        out
    }

    /// Defines or overwrites `name = expr_source`, returning whether the
    /// definition is recursive.
    ///
    /// # Errors
    /// Returns [`SessionError`] if `name` is invalid or `expr_source` fails to
    /// parse.
    pub fn define(&mut self, name: &str, expr_source: &str) -> Result<bool, SessionError> {
        let mut chars = name.chars();
        let valid_name = chars
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '\'');
        if !valid_name {
            return Err(SessionError::Command(format!(
                "invalid definition name '{name}'"
            )));
        }
        let statement = format!("{name} = {expr_source}");
        match self.execute_structured(&statement)? {
            StatementOutcome::Defined { recursive, .. } => Ok(recursive),
            _ => Err(SessionError::Command(format!(
                "expected definition for '{name}'"
            ))),
        }
    }

    /// Removes a definition, returning `true` if it existed.
    pub fn undefine(&mut self, name: &str) -> bool {
        Rc::make_mut(&mut self.defs).remove(name).is_some()
    }

    /// Evaluates an expression without mutating the session.
    ///
    /// # Errors
    /// Returns [`SessionError`] if parsing or evaluation fails.
    pub fn eval_expr(
        &self,
        input: &str,
        config_override: Option<&EvalConfig>,
        format: FormatConfig,
        include_ast: bool,
    ) -> Result<EvalOutcome, SessionError> {
        let term = parse_term(input, &|name| self.defs.get(name).map(|d| d.term.clone()))?;
        let config = config_override.unwrap_or(&self.config);
        Ok(self.evaluate_term(&term, config, format, include_ast)?.0)
    }

    /// Executes a single statement and returns a structured
    /// [`StatementOutcome`].
    ///
    /// # Errors
    /// Parse and evaluation errors, unknown commands, and unreadable files.
    pub fn execute_structured(&mut self, input: &str) -> Result<StatementOutcome, SessionError> {
        if let Some(command) = input.trim().strip_prefix(':') {
            return match self.command(command)? {
                Reply::Silent => Ok(StatementOutcome::Empty),
                Reply::Output(text) => Ok(StatementOutcome::CommandOutput(text)),
                Reply::Quit => Ok(StatementOutcome::Quit),
            };
        }
        let statement = {
            let defs = &self.defs;
            parse_statement(input, &|name| defs.get(name).map(|d| d.term.clone()))?
        };
        match statement {
            None => Ok(StatementOutcome::Empty),
            Some(Statement::Define(name, body)) => {
                let named_stmt = {
                    let defs = &self.defs;
                    parse_statement_with(
                        input,
                        &mut NamedBuilder(&|n| defs.get(n).map(|d| (*d.named).clone())),
                    )?
                };
                let (term, recursive) = close_recursion(&name, body);
                let named = match named_stmt {
                    Some(Statement::Define(_, named_body)) => {
                        NamedExpr::close_recursion(&name, named_body)
                    }
                    _ => NamedExpr::Free(name.clone()),
                };
                let source: Rc<str> = Rc::from(input.trim());
                let def = Definition {
                    term,
                    named: Rc::new(named),
                    source: Rc::clone(&source),
                    is_prelude: false,
                };
                Rc::make_mut(&mut self.defs).insert(name.clone(), def);
                Ok(StatementOutcome::Defined {
                    name,
                    source: source.to_string(),
                    recursive,
                })
            }
            Some(Statement::Eval(term)) => {
                let (outcome, _) = self.evaluate_term(&term, &self.config, self.format, false)?;
                Ok(StatementOutcome::Evaluated(outcome))
            }
        }
    }

    /// Executes a multi-statement script from source text in memory.
    ///
    /// # Errors
    /// Returns [`SessionError::Script`] on the first failing statement.
    pub fn execute_script(&mut self, source: &str) -> Result<Vec<ScriptItem>, SessionError> {
        let mut items = Vec::new();
        for (line, statement) in statements(source) {
            let outcome =
                self.execute_structured(&statement)
                    .map_err(|error| SessionError::Script {
                        origin: "<script>".into(),
                        line,
                        source: Box::new(error),
                    })?;
            let quit = matches!(outcome, StatementOutcome::Quit);
            items.push(ScriptItem {
                line,
                statement,
                outcome,
            });
            if quit {
                break;
            }
        }
        Ok(items)
    }

    /// Runs one statement: a definition, an expression or a `:command`.
    ///
    /// # Errors
    /// Parse and evaluation errors, unknown commands and unreadable files.
    pub fn execute(&mut self, input: &str) -> Result<Reply, SessionError> {
        let timer = Timer::start();
        match self.execute_structured(input)? {
            StatementOutcome::Empty | StatementOutcome::Defined { .. } => Ok(Reply::Silent),
            StatementOutcome::CommandOutput(text) => Ok(Reply::Output(text)),
            StatementOutcome::Quit => Ok(Reply::Quit),
            StatementOutcome::Evaluated(outcome) => {
                let elapsed = timer.elapsed();
                let mut out = outcome.output;
                if !outcome.aliases.is_empty() {
                    out.push_str("  -- ");
                    out.push_str(&outcome.aliases.join(", "));
                }
                if self.show_stats {
                    out.push('\n');
                    out.push_str(&format_stats(outcome.stats, elapsed));
                }
                Ok(Reply::Output(out))
            }
        }
    }

    /// Parses `input` with the session's definitions inlined, without
    /// evaluating it.
    ///
    /// # Errors
    /// Parse errors, or a numeral too large for an [`Expr`].
    pub fn resolve(&self, input: &str) -> Result<Expr, SessionError> {
        let term = parse_term(input, &|name| self.defs.get(name).map(|d| d.term.clone()))?;
        Ok(term.to_expr()?)
    }

    /// Parses (and optionally normalizes) `input` into a structured
    /// [`AstNode`].
    ///
    /// # Errors
    /// Returns [`SessionError`] on parse or evaluation errors.
    pub fn ast(&self, input: &str, normalize: bool) -> Result<AstNode, SessionError> {
        let term = parse_term(input, &|name| self.defs.get(name).map(|d| d.term.clone()))?;
        if normalize {
            let mut machine = Machine::new(&self.config);
            let result = machine.normalize(&term)?;
            Ok(result.to_ast())
        } else {
            Ok(term.to_ast())
        }
    }

    /// Creates an incremental [`Stepper`] for `input` using the session's
    /// definitions.
    ///
    /// # Errors
    /// Returns [`SessionError`] if `input` fails to parse or cannot expand to
    /// an `Expr` in [`TraceMode::Canonical`].
    pub fn create_stepper(&self, input: &str, mode: TraceMode) -> Result<Stepper, SessionError> {
        match mode {
            TraceMode::Canonical => Ok(Stepper::canonical(&self.resolve(input)?)),
            TraceMode::Named => {
                let named = parse_term_with(
                    input,
                    &mut NamedBuilder(&|name| self.defs.get(name).map(|d| (*d.named).clone())),
                )?;
                Ok(Stepper::named(&named))
            }
        }
    }

    /// Traces leftmost-outermost normal-order reduction of `input` without
    /// mutating the session.
    ///
    /// # Errors
    /// Returns [`SessionError`] on parse or tracing errors.
    pub fn trace(&self, input: &str, options: &TraceOptions) -> Result<TraceOutcome, SessionError> {
        let mut outcome = match options.mode {
            TraceMode::Canonical => {
                let expr = self.resolve(input)?;
                trace_expr(&expr, options)?
            }
            TraceMode::Named => {
                let named = parse_term_with(
                    input,
                    &mut NamedBuilder(&|name| self.defs.get(name).map(|d| (*d.named).clone())),
                )?;
                trace_named(&named, options)?
            }
        };
        if outcome.completed {
            let mut stepper = self.create_stepper(input, options.mode)?;
            for _ in 0..options.max_steps {
                if !stepper.advance()? {
                    break;
                }
            }
            if stepper.is_done()
                && let Some(term) = stepper.current_term()
            {
                outcome.aliases = self.aliases_for(&term);
            }
        }
        Ok(outcome)
    }

    fn aliases_for(&self, result: &Term) -> Vec<String> {
        self.defs
            .iter()
            .filter(|(_, def)| def.term.nf() && def.term == *result)
            .map(|(name, _)| name.clone())
            .collect()
    }

    fn evaluate_term(
        &self,
        term: &Term,
        config: &EvalConfig,
        format: FormatConfig,
        include_ast: bool,
    ) -> Result<(EvalOutcome, Term), SessionError> {
        let mut machine = Machine::new(config);
        let result = machine.normalize(term)?;
        let output = render_with(&result, format);
        let numeral = result.as_num();
        let aliases = self.aliases_for(&result);
        let ast = include_ast.then(|| result.to_ast());
        Ok((
            EvalOutcome {
                output,
                numeral,
                aliases,
                stats: machine.stats,
                ast,
            },
            result,
        ))
    }

    fn command(&mut self, command: &str) -> Result<Reply, SessionError> {
        let (name, arg) = command
            .trim()
            .split_once(char::is_whitespace)
            .map_or_else(|| (command.trim(), ""), |(name, arg)| (name, arg.trim()));
        let output = match name {
            "help" | "h" | "?" => HELP.to_owned(),
            "quit" | "q" => return Ok(Reply::Quit),
            "env" => self.defs.keys().cloned().collect::<Vec<_>>().join(" "),
            "show" => self
                .defs
                .get(arg)
                .map(|def| def.source.to_string())
                .ok_or_else(|| SessionError::Command(format!("'{arg}' is not defined")))?,
            "load" => return self.load(arg),
            "jets" => toggle("jets", arg, &mut self.config.jets)?,
            "sharing" => toggle("sharing", arg, &mut self.config.sharing)?,
            "stats" => toggle("stats", arg, &mut self.show_stats)?,
            "limit" => {
                if !arg.is_empty() {
                    self.config.max_steps = arg.parse().map_err(|_| {
                        SessionError::Command(format!("':limit' expects a number, got '{arg}'"))
                    })?;
                }
                format!("limit: {} steps", self.config.max_steps)
            }
            _ => {
                return Err(SessionError::Command(format!(
                    "unknown command ':{name}' (try :help)"
                )));
            }
        };
        Ok(Reply::Output(output))
    }

    #[cfg_attr(
        target_arch = "wasm32",
        allow(
            clippy::unused_self,
            clippy::needless_pass_by_ref_mut,
            clippy::missing_const_for_fn
        )
    )]
    fn load(&mut self, path: &str) -> Result<Reply, SessionError> {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = path;
            Err(SessionError::Command(
                "':load' is not supported on wasm32; pass script contents directly".into(),
            ))
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let source = std::fs::read_to_string(path).map_err(|e| SessionError::Io {
                path: path.to_owned(),
                message: e.to_string(),
            })?;
            let mut outputs = Vec::new();
            for (line, statement) in statements(&source) {
                match self.execute(&statement) {
                    Ok(Reply::Output(text)) => outputs.push(text),
                    Ok(Reply::Silent | Reply::Quit) => {}
                    Err(error) => {
                        return Err(SessionError::Script {
                            origin: path.to_owned(),
                            line,
                            source: Box::new(error),
                        });
                    }
                }
            }
            Ok(if outputs.is_empty() {
                Reply::Silent
            } else {
                Reply::Output(outputs.join("\n"))
            })
        }
    }
}

fn toggle(label: &str, arg: &str, flag: &mut bool) -> Result<String, SessionError> {
    match arg {
        "" => {}
        "on" => *flag = true,
        "off" => *flag = false,
        _ => {
            return Err(SessionError::Command(format!(
                "':{label}' expects 'on' or 'off', got '{arg}'"
            )));
        }
    }
    Ok(format!("{label}: {}", if *flag { "on" } else { "off" }))
}

fn format_stats(stats: Stats, elapsed: Option<std::time::Duration>) -> String {
    let mut out = format!(
        "-- {} beta steps, {} jet hits, {} shared",
        stats.beta_steps, stats.jet_hits, stats.memo_hits
    );
    if let Some(elapsed) = elapsed {
        let micros = elapsed.as_secs_f64() * 1e6;
        if micros < 1e3 {
            let _ = write!(out, ", {micros:.1} µs");
        } else if micros < 1e6 {
            let _ = write!(out, ", {:.2} ms", micros / 1e3);
        } else {
            let _ = write!(out, ", {:.2} s", micros / 1e6);
        }
    }
    out
}

/// `Instant::now` panics on `wasm32-unknown-unknown`, so timing is native only.
struct Timer(#[cfg(not(target_arch = "wasm32"))] std::time::Instant);

impl Timer {
    #[cfg_attr(target_arch = "wasm32", allow(clippy::missing_const_for_fn))]
    fn start() -> Self {
        Self(
            #[cfg(not(target_arch = "wasm32"))]
            std::time::Instant::now(),
        )
    }

    #[allow(clippy::unnecessary_wraps)]
    #[cfg_attr(
        target_arch = "wasm32",
        allow(clippy::unused_self, clippy::missing_const_for_fn)
    )]
    fn elapsed(&self) -> Option<std::time::Duration> {
        #[cfg(not(target_arch = "wasm32"))]
        return Some(self.0.elapsed());
        #[cfg(target_arch = "wasm32")]
        return None;
    }
}

fn fixpoint() -> Term {
    // \f. (\x. f (x x)) (\x. f (x x))
    let half = Term::abs(Term::app(
        Term::var(2),
        vec![Term::app(Term::var(1), vec![Term::var(1)])],
    ));
    Term::abs(Term::app(half.clone(), vec![half]))
}

/// Turns a self-referencing definition into `Y (\name. body)`.
fn close_recursion(name: &str, body: Term) -> (Term, bool) {
    abstract_free(&body, name, 0).map_or((body, false), |open| {
        (Term::app(fixpoint(), vec![Term::abs(open)]), true)
    })
}

fn load_prelude_definitions(source: &str) -> Result<Vec<(String, Definition)>, SessionError> {
    let mut defs: Vec<(String, Definition)> = Vec::new();
    for (line, statement) in statements(source) {
        let lookup = |name: &str| {
            defs.iter()
                .rev()
                .find(|(n, ..)| n == name)
                .map(|(_, d)| d.term.clone())
        };
        let parsed = parse_statement(&statement, &lookup).map_err(|e| SessionError::Script {
            origin: "prelude".into(),
            line,
            source: Box::new(e.into()),
        })?;
        if let Some(Statement::Define(name, body)) = parsed {
            let named_stmt = parse_statement_with(
                &statement,
                &mut NamedBuilder(&|n| {
                    defs.iter()
                        .rev()
                        .find(|(k, ..)| k == n)
                        .map(|(_, d)| (*d.named).clone())
                }),
            )
            .map_err(|e| SessionError::Script {
                origin: "prelude".into(),
                line,
                source: Box::new(e.into()),
            })?;
            let (term, _) = close_recursion(&name, body);
            let named = match named_stmt {
                Some(Statement::Define(_, named_body)) => {
                    NamedExpr::close_recursion(&name, named_body)
                }
                _ => NamedExpr::Free(name.clone()),
            };
            defs.push((
                name,
                Definition {
                    term,
                    named: Rc::new(named),
                    source: Rc::from(statement.trim()),
                    is_prelude: true,
                },
            ));
        }
    }
    Ok(defs)
}

/// Parses a file of definitions, as used for the prelude and jet patterns.
pub(crate) fn load_definitions(source: &str) -> Result<Vec<(String, Term, String)>, SessionError> {
    let mut defs: Vec<(String, Term, String)> = Vec::new();
    for (line, statement) in statements(source) {
        let lookup = |name: &str| {
            defs.iter()
                .rev()
                .find(|(n, ..)| n == name)
                .map(|(_, t, _)| t.clone())
        };
        let parsed = parse_statement(&statement, &lookup).map_err(|e| SessionError::Script {
            origin: "prelude".into(),
            line,
            source: Box::new(e.into()),
        })?;
        if let Some(Statement::Define(name, body)) = parsed {
            let (term, _) = close_recursion(&name, body);
            defs.push((name, term, statement.trim().to_owned()));
        }
    }
    Ok(defs)
}

/// Paren nesting at the end of `src`, ignoring comments.
fn paren_depth(src: &str) -> i64 {
    let mut depth = 0;
    for line in src.lines() {
        let code = line.split_once("--").map_or(line, |(code, _)| code);
        for c in code.chars() {
            match c {
                '(' => depth += 1,
                ')' => depth -= 1,
                _ => {}
            }
        }
    }
    depth
}

/// True when `src` has unclosed parentheses, so an interactive reader should
/// ask for another line.
#[must_use]
pub fn is_incomplete(src: &str) -> bool {
    paren_depth(src) > 0
}

/// Splits a script into statements with their 1-based starting line. A
/// statement continues on lines that are indented or while parentheses are
/// open.
#[must_use]
pub fn statements(src: &str) -> Vec<(usize, String)> {
    let mut result = Vec::new();
    let mut current = String::new();
    let mut start = 1;
    for (index, line) in src.lines().enumerate() {
        let indented = line.starts_with(char::is_whitespace);
        if !current.is_empty() && (indented || is_incomplete(&current)) {
            current.push('\n');
            current.push_str(line);
            continue;
        }
        if !current.trim().is_empty() {
            result.push((start, std::mem::take(&mut current)));
        }
        line.clone_into(&mut current);
        start = index + 1;
    }
    if !current.trim().is_empty() {
        result.push((start, current));
    }
    result
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn out(session: &mut Session, src: &str) -> String {
        match session.execute(src).unwrap() {
            Reply::Output(text) => text,
            other => panic!("expected output for {src}, got {other:?}"),
        }
    }

    #[test]
    fn prelude_loads() {
        let defs = load_definitions(PRELUDE).unwrap();
        assert!(defs.len() > 40);
        let session = Session::new();
        for name in ["Y", "add", "div", "range", "sum"] {
            assert!(session.is_defined(name), "{name}");
        }
    }

    #[test]
    fn definitions_and_evaluation() {
        let mut s = Session::bare();
        assert_eq!(s.execute(r"twice = \f x. f (f x)").unwrap(), Reply::Silent);
        assert_eq!(out(&mut s, "twice g y"), "g (g y)");
        assert_eq!(out(&mut s, "twice"), "2  -- twice");
    }

    #[test]
    fn arithmetic_with_prelude() {
        let mut s = Session::new();
        assert_eq!(out(&mut s, "add 2 3"), "5");
        assert_eq!(out(&mut s, "mul 12 12"), "144");
        assert_eq!(out(&mut s, "pow 2 10"), "1024");
        assert_eq!(out(&mut s, "sub 3 5"), "0  -- false");
        assert_eq!(out(&mut s, "div 17 5"), "3");
        assert_eq!(out(&mut s, "mod 17 5"), "2");
        assert_eq!(out(&mut s, "sum (range 0 5)"), "10");
        assert_eq!(out(&mut s, "length (map succ (range 0 4))"), "4");
        assert_eq!(out(&mut s, "eq 3 3"), r"\a b. a  -- K, const, true");
    }

    #[test]
    fn jets_do_not_change_results() {
        let mut s = Session::new();
        let programs = [
            "pow 3 4",
            "div 20 6",
            "sum (filter (\\n. lt n 3) (range 0 6))",
            "max (add 2 2) (pred 7)",
        ];
        for program in programs {
            *s.config_mut() = EvalConfig::default();
            let fast = out(&mut s, program);
            *s.config_mut() = EvalConfig::plain(10_000_000);
            let slow = out(&mut s, program);
            assert_eq!(fast, slow, "{program}");
        }
    }

    #[test]
    fn recursion_sugar() {
        let mut s = Session::new();
        s.execute(r"fact = \n. if (iszero n) 1 (mul n (fact (pred n)))")
            .unwrap();
        assert_eq!(out(&mut s, "fact 10"), "3628800");
        s.execute(r"fib = \n. if (lt n 2) n (add (fib (pred n)) (fib (sub n 2)))")
            .unwrap();
        assert_eq!(out(&mut s, "fib 15"), "610");
    }

    #[test]
    fn definitions_capture_current_meaning() {
        let mut s = Session::bare();
        s.execute("a = x").unwrap();
        s.execute("b = a").unwrap();
        s.execute("a = y").unwrap();
        assert_eq!(out(&mut s, "b"), "x  -- b");
    }

    #[test]
    fn free_names_stay_symbolic() {
        let mut s = Session::new();
        assert_eq!(out(&mut s, "add 2 n"), r"\a b. a (a (n a b))");
    }

    #[test]
    fn commands() {
        let mut s = Session::new();
        assert_eq!(out(&mut s, ":jets off"), "jets: off");
        assert_eq!(out(&mut s, ":sharing"), "sharing: on");
        assert!(!s.config().jets);
        assert_eq!(out(&mut s, ":limit 50"), "limit: 50 steps");
        assert!(matches!(
            s.execute("Y I"),
            Err(SessionError::Eval(EvaluationError::ReductionLimitExceeded(
                50
            )))
        ));
        assert_eq!(out(&mut s, ":show succ"), r"succ = \n f x. f (n f x)");
        assert!(out(&mut s, ":env").contains("succ"));
        assert!(out(&mut s, ":help").contains(":load"));
        assert_eq!(s.execute(":q").unwrap(), Reply::Quit);
        assert!(s.execute(":nope").is_err());
        assert!(s.execute(":stats maybe").is_err());
        assert!(s.execute(":show missing").is_err());
    }

    #[test]
    fn stats_output() {
        let mut s = Session::new();
        s.execute(":stats on").unwrap();
        let text = out(&mut s, "mul 3 4");
        assert!(text.starts_with("12\n-- "), "{text}");
        assert!(text.contains("1 jet hits"), "{text}");
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn load_reports_line_numbers() {
        let dir = std::env::temp_dir().join(format!("minilamb-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("script.lc");
        std::fs::write(&path, "x = \\a. a\nx y\n\n(x\n  z)\nbad )\n").unwrap();
        let mut s = Session::bare();
        let err = s.execute(&format!(":load {}", path.display())).unwrap_err();
        let SessionError::Script { line, .. } = err else {
            panic!("expected script error, got {err:?}");
        };
        assert_eq!(line, 6);
        assert!(s.execute(":load /nonexistent/file.lc").is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn statement_splitting() {
        let src = "a = 1\nb =\n  2\n-- note\nc = (f\nx)\n\nd";
        let lines: Vec<usize> = statements(src).iter().map(|(l, _)| *l).collect();
        assert_eq!(lines, vec![1, 2, 4, 5, 8]);
        assert!(is_incomplete("(f (x)"));
        assert!(!is_incomplete("f -- ("));
    }

    #[test]
    fn resolve_inlines_definitions() {
        let s = Session::new();
        assert_eq!(s.resolve("I").unwrap(), crate::parse(r"\x. x").unwrap());
    }

    #[test]
    fn structured_script_and_trace_modes() {
        let mut s = Session::new();
        let items = s.execute_script("sq = \\n. mul n n\nsq 4\n").unwrap();
        assert_eq!(items.len(), 2);
        assert!(matches!(
            &items[0].outcome,
            StatementOutcome::Defined { name, recursive: false, .. } if name == "sq"
        ));
        assert!(matches!(
            &items[1].outcome,
            StatementOutcome::Evaluated(out) if out.output == "16" && out.numeral == Some(16)
        ));

        let traced = s
            .trace(
                "(\\x. add x 1) 2",
                &TraceOptions {
                    mode: TraceMode::Named,
                    ..TraceOptions::default()
                },
            )
            .unwrap();
        assert!(traced.completed);
        assert_eq!(traced.steps.last().unwrap().output, "3");

        // Verify realistic prelude programs run cleanly under WASM resource
        // bounds.
        *s.config_mut() = EvalConfig::wasm();
        assert_eq!(out(&mut s, "sum (range 0 50)"), "1225");
        assert_eq!(out(&mut s, "div 1071 21"), "51");
    }
}
