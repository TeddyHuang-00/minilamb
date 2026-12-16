//! Interpreter session: named definitions, evaluation and `:commands`.
//!
//! Names are resolved when a statement is parsed: a definition captures the
//! current meaning of every name it mentions, like a sequence of `let`s. A
//! definition that mentions its own name is recursive and is compiled to
//! `Y (\name. body)`.

use std::{collections::BTreeMap, fmt::Write};

use thiserror::Error;

use crate::{
    eval::{EvalConfig, EvaluationError, Machine, Stats},
    expr::Expr,
    parser::{ParseError, Statement, parse_statement, parse_term},
    print::render,
    term::{Term, abstract_free},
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

#[derive(Debug, Clone)]
struct Definition {
    term: Term,
    source: String,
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
    defs: BTreeMap<String, Definition>,
    config: EvalConfig,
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
        let mut session = Self::bare();
        // The prelude is part of the crate and covered by tests.
        if let Ok(defs) = load_definitions(PRELUDE) {
            for (name, term, source) in defs {
                session.defs.insert(name, Definition { term, source });
            }
        }
        session
    }

    /// A session without any definitions.
    #[must_use]
    pub fn bare() -> Self {
        Self {
            defs: BTreeMap::new(),
            config: EvalConfig::default(),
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

    pub const fn set_show_stats(&mut self, show: bool) {
        self.show_stats = show;
    }

    #[must_use]
    pub fn is_defined(&self, name: &str) -> bool {
        self.defs.contains_key(name)
    }

    /// Runs one statement: a definition, an expression or a `:command`.
    ///
    /// # Errors
    /// Parse and evaluation errors, unknown commands and unreadable files.
    pub fn execute(&mut self, input: &str) -> Result<Reply, SessionError> {
        if let Some(command) = input.trim().strip_prefix(':') {
            return self.command(command);
        }
        let statement = {
            let defs = &self.defs;
            parse_statement(input, &|name| defs.get(name).map(|d| d.term.clone()))?
        };
        match statement {
            None => Ok(Reply::Silent),
            Some(Statement::Define(name, body)) => {
                let term = close_recursion(&name, body);
                let source = input.trim().to_owned();
                self.defs.insert(name, Definition { term, source });
                Ok(Reply::Silent)
            }
            Some(Statement::Eval(term)) => self.evaluate(&term).map(Reply::Output),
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

    fn evaluate(&self, term: &Term) -> Result<String, SessionError> {
        let timer = Timer::start();
        let mut machine = Machine::new(&self.config);
        let result = machine.normalize(term)?;
        let elapsed = timer.elapsed();
        let mut out = render(&result);
        let aliases: Vec<&str> = self
            .defs
            .iter()
            .filter(|(_, def)| def.term.nf() && def.term == result)
            .map(|(name, _)| name.as_str())
            .collect();
        if !aliases.is_empty() {
            out.push_str("  -- ");
            out.push_str(&aliases.join(", "));
        }
        if self.show_stats {
            out.push('\n');
            out.push_str(&format_stats(machine.stats, elapsed));
        }
        Ok(out)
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
                .map(|def| def.source.clone())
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

    fn load(&mut self, path: &str) -> Result<Reply, SessionError> {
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
    fn start() -> Self {
        Self(
            #[cfg(not(target_arch = "wasm32"))]
            std::time::Instant::now(),
        )
    }

    #[allow(clippy::unnecessary_wraps)]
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
fn close_recursion(name: &str, body: Term) -> Term {
    abstract_free(&body, name, 0).map_or(body, |open| Term::app(fixpoint(), vec![Term::abs(open)]))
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
            let term = close_recursion(&name, body);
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
}
