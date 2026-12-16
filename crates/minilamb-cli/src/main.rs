//! `minilamb`: run lambda calculus scripts or an interactive session.

use std::{
    io::{self, BufRead, IsTerminal, Write},
    process::ExitCode,
    thread,
};

use anyhow::{Context, Result, bail};
use minilamb::{EvalConfig, Reply, Session, SessionError, session};

const USAGE: &str = "usage: minilamb [options] [FILE...]

Runs each FILE, then starts an interactive session if no FILE or -e was
given (or -i was). Reads a script from standard input when it is not a
terminal.

options:
  -e EXPR        evaluate EXPR and print the result (repeatable)
  -i             start an interactive session after FILEs and -e
  --no-prelude   start without the standard definitions
  --no-jets      disable pattern-detected native arithmetic
  --no-sharing   disable reuse of normal forms of duplicated terms
  --stats        print step counts and time after each result
  --limit N      maximum reduction steps per evaluation
  -h, --help     show this help";

// Normalization recurses over the term and dropping a deep term recurses too,
// so large results need far more than the default 8 MiB main-thread stack.
const STACK_SIZE: usize = 1 << 30;

struct Options {
    files: Vec<String>,
    exprs: Vec<String>,
    interactive: bool,
    prelude: bool,
    stats: bool,
    config: EvalConfig,
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Option<Options>> {
    let mut options = Options {
        files: Vec::new(),
        exprs: Vec::new(),
        interactive: false,
        prelude: true,
        stats: false,
        config: EvalConfig::default(),
    };
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(None),
            "-e" => options
                .exprs
                .push(args.next().context("-e needs an expression")?),
            "-i" => options.interactive = true,
            "--no-prelude" => options.prelude = false,
            "--no-jets" => options.config.jets = false,
            "--no-sharing" => options.config.sharing = false,
            "--stats" => options.stats = true,
            "--limit" => {
                let value = args.next().context("--limit needs a number")?;
                options.config.max_steps = value.parse().context("--limit needs a number")?;
            }
            _ if arg.starts_with('-') && arg.len() > 1 => bail!("unknown option {arg}"),
            _ => options.files.push(arg),
        }
    }
    Ok(Some(options))
}

fn main() -> ExitCode {
    let worker = thread::Builder::new()
        .stack_size(STACK_SIZE)
        .spawn(|| run(std::env::args().skip(1)));
    match worker.map(thread::JoinHandle::join) {
        Ok(Ok(Ok(code))) => code,
        Ok(Ok(Err(error))) => {
            eprintln!("error: {error:#}");
            ExitCode::from(2)
        }
        _ => {
            eprintln!("error: interpreter thread failed");
            ExitCode::FAILURE
        }
    }
}

fn run(args: impl Iterator<Item = String>) -> Result<ExitCode> {
    let Some(options) = parse_args(args)? else {
        println!("{USAGE}");
        return Ok(ExitCode::SUCCESS);
    };
    let mut session = if options.prelude {
        Session::new()
    } else {
        Session::bare()
    };
    *session.config_mut() = options.config;
    session.set_show_stats(options.stats);

    for path in &options.files {
        let source =
            std::fs::read_to_string(path).with_context(|| format!("cannot read {path}"))?;
        if !run_script(&mut session, &source, path) {
            return Ok(ExitCode::FAILURE);
        }
    }
    for expr in &options.exprs {
        if !run_statement(&mut session, expr, "-e", 1) {
            return Ok(ExitCode::FAILURE);
        }
    }

    let batch = !options.files.is_empty() || !options.exprs.is_empty();
    if batch && !options.interactive {
        return Ok(ExitCode::SUCCESS);
    }
    let stdin = io::stdin();
    if stdin.is_terminal() {
        repl(&mut session, stdin.lock())?;
        Ok(ExitCode::SUCCESS)
    } else {
        let source = io::read_to_string(stdin).context("cannot read standard input")?;
        Ok(if run_script(&mut session, &source, "<stdin>") {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        })
    }
}

/// Runs every statement, stopping at the first error. Returns false on error.
fn run_script(session: &mut Session, source: &str, origin: &str) -> bool {
    for (line, statement) in session::statements(source) {
        if !run_statement(session, &statement, origin, line) {
            return false;
        }
    }
    true
}

fn run_statement(session: &mut Session, statement: &str, origin: &str, line: usize) -> bool {
    match session.execute(statement) {
        Ok(Reply::Output(text)) => println!("{text}"),
        Ok(Reply::Silent | Reply::Quit) => {}
        Err(error) => {
            report(&error, statement, Some((origin, line)));
            return false;
        }
    }
    true
}

/// Prints an error; parse errors get the offending line and a caret.
fn report(error: &SessionError, statement: &str, location: Option<(&str, usize)>) {
    let SessionError::Parse(parse) = error else {
        match location {
            Some((origin, line)) => eprintln!("{origin}:{line}: error: {error}"),
            None => eprintln!("error: {error}"),
        }
        return;
    };
    let offset = parse.position();
    let before: String = statement.chars().take(offset).collect();
    let line_offset = before.matches('\n').count();
    let column = before.rsplit('\n').next().map_or(0, |s| s.chars().count());
    let text = statement.lines().nth(line_offset).unwrap_or("");
    match location {
        Some((origin, line)) => eprintln!("{origin}:{}: error: {parse}", line + line_offset),
        None => eprintln!("error: {parse}"),
    }
    eprintln!("  {text}\n  {}^", " ".repeat(column));
}

fn repl(session: &mut Session, mut input: impl BufRead) -> Result<()> {
    println!(
        "minilamb {} -- :help for syntax and commands",
        env!("CARGO_PKG_VERSION")
    );
    let mut buffer = String::new();
    loop {
        print!("{}", if buffer.is_empty() { "> " } else { ". " });
        io::stdout().flush()?;
        let mut line = String::new();
        if input.read_line(&mut line)? == 0 {
            println!();
            return Ok(());
        }
        buffer.push_str(&line);
        if session::is_incomplete(&buffer) {
            continue;
        }
        let statement = std::mem::take(&mut buffer);
        match session.execute(&statement) {
            Ok(Reply::Output(text)) => println!("{text}"),
            Ok(Reply::Silent) => {}
            Ok(Reply::Quit) => return Ok(()),
            Err(error) => report(&error, statement.trim_end(), None),
        }
    }
}
