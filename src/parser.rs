//! Parser for the one supported surface syntax.
//!
//! ```text
//! expr   := '\' name+ '.' expr          abstraction, extends as far right as possible
//!         | atom+ [ '\' name+ '.' expr ] application (left associative)
//! atom   := name | numeral | '(' expr ')'
//! name   := [A-Za-z_][A-Za-z0-9_']*
//! numeral:= [0-9]+                     Church numeral: 2 = \f x. f (f x)
//! ```
//!
//! `--` starts a comment that runs to the end of the line. Statements for the
//! interpreter additionally allow `name = expr`.

use std::rc::Rc;

use thiserror::Error;

use crate::{
    expr::Expr,
    term::{Term, shift},
};

/// A parse failure. `position` is a 0-based character offset into the input.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ParseError {
    #[error("unexpected character '{ch}' at column {}", position + 1)]
    UnexpectedChar { ch: char, position: usize },
    #[error("expected {expected} but found {found} at column {}", position + 1)]
    UnexpectedToken {
        expected: &'static str,
        found: String,
        position: usize,
    },
    #[error("numeral at column {} is too large", position + 1)]
    NumeralTooLarge { position: usize },
}

impl ParseError {
    /// 0-based character offset of the error.
    #[must_use]
    pub const fn position(&self) -> usize {
        match self {
            Self::UnexpectedChar { position, .. }
            | Self::UnexpectedToken { position, .. }
            | Self::NumeralTooLarge { position } => *position,
        }
    }
}

/// Parses an expression into a public [`Expr`].
///
/// Names bound by an enclosing `\` become De Bruijn indices, all other names
/// become free variables, and numerals become Church numerals.
///
/// # Errors
/// Returns a [`ParseError`] for malformed input or a numeral that is too large
/// to expand into an `Expr`.
///
/// # Examples
/// ```
/// use minilamb::{Expr, abs, app, parse};
///
/// assert_eq!(parse(r"\x y. x").unwrap(), abs!(2, 2));
/// assert_eq!(parse(r"\x. f x").unwrap(), abs!(1, app!("f", 1)));
/// assert_eq!(parse("1").unwrap(), abs!(2, app!(2, 1)));
/// ```
pub fn parse(input: &str) -> Result<Expr, ParseError> {
    let term = parse_term(input, &|_| None)?;
    term.to_expr()
        .map_err(|_| ParseError::NumeralTooLarge { position: 0 })
}

/// A top-level interpreter statement.
pub(crate) enum Statement {
    Define(String, Term),
    Eval(Term),
}

pub(crate) type Resolver<'a> = dyn Fn(&str) -> Option<Term> + 'a;

/// Parses an expression, inlining free names that `resolve` knows.
pub(crate) fn parse_term(input: &str, resolve: &Resolver) -> Result<Term, ParseError> {
    let mut parser = Parser::new(input, resolve, None)?;
    let term = parser.expr()?;
    parser.expect_end()?;
    Ok(term)
}

/// Parses `name = expr` or `expr`. Returns `None` for blank input. Inside a
/// definition the defined name is never resolved, so the caller can detect
/// recursion.
pub(crate) fn parse_statement(
    input: &str,
    resolve: &Resolver,
) -> Result<Option<Statement>, ParseError> {
    let tokens = lex(input)?;
    match tokens.as_slice() {
        [(Token::Eof, _)] => Ok(None),
        [(Token::Ident(name), _), (Token::Equals, _), ..] => {
            let name = name.clone();
            let mut parser = Parser {
                tokens,
                pos: 2,
                binders: Vec::new(),
                resolve,
                exclude: Some(name.clone()),
            };
            let body = parser.expr()?;
            parser.expect_end()?;
            Ok(Some(Statement::Define(name, body)))
        }
        _ => {
            let mut parser = Parser {
                tokens,
                pos: 0,
                binders: Vec::new(),
                resolve,
                exclude: None,
            };
            let body = parser.expr()?;
            parser.expect_end()?;
            Ok(Some(Statement::Eval(body)))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Token {
    Lambda,
    Dot,
    LParen,
    RParen,
    Equals,
    Ident(String),
    Num(u64),
    Eof,
}

impl Token {
    fn describe(&self) -> String {
        match self {
            Self::Lambda => "'\\'".into(),
            Self::Dot => "'.'".into(),
            Self::LParen => "'('".into(),
            Self::RParen => "')'".into(),
            Self::Equals => "'='".into(),
            Self::Ident(name) => format!("name '{name}'"),
            Self::Num(n) => format!("numeral {n}"),
            Self::Eof => "end of input".into(),
        }
    }
}

const fn is_name_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}

const fn is_name_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '\''
}

fn lex(input: &str) -> Result<Vec<(Token, usize)>, ParseError> {
    let chars: Vec<char> = input.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let start = i;
        let token = match c {
            _ if c.is_whitespace() => {
                i += 1;
                continue;
            }
            '-' if chars.get(i + 1) == Some(&'-') => {
                while i < chars.len() && chars[i] != '\n' {
                    i += 1;
                }
                continue;
            }
            '\\' => Token::Lambda,
            '.' => Token::Dot,
            '(' => Token::LParen,
            ')' => Token::RParen,
            '=' => Token::Equals,
            _ if c.is_ascii_digit() => {
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                if i < chars.len() && is_name_char(chars[i]) {
                    return Err(ParseError::UnexpectedChar {
                        ch: chars[i],
                        position: i,
                    });
                }
                let digits: String = chars[start..i].iter().collect();
                let n = digits
                    .parse()
                    .map_err(|_| ParseError::NumeralTooLarge { position: start })?;
                tokens.push((Token::Num(n), start));
                continue;
            }
            _ if is_name_start(c) => {
                while i < chars.len() && is_name_char(chars[i]) {
                    i += 1;
                }
                tokens.push((Token::Ident(chars[start..i].iter().collect()), start));
                continue;
            }
            _ => return Err(ParseError::UnexpectedChar { ch: c, position: i }),
        };
        tokens.push((token, start));
        i += 1;
    }
    tokens.push((Token::Eof, chars.len()));
    Ok(tokens)
}

struct Parser<'a> {
    tokens: Vec<(Token, usize)>,
    pos: usize,
    binders: Vec<String>,
    resolve: &'a Resolver<'a>,
    exclude: Option<String>,
}

impl<'a> Parser<'a> {
    fn new(
        input: &str,
        resolve: &'a Resolver<'a>,
        exclude: Option<String>,
    ) -> Result<Self, ParseError> {
        Ok(Self {
            tokens: lex(input)?,
            pos: 0,
            binders: Vec::new(),
            resolve,
            exclude,
        })
    }

    fn peek(&self) -> &Token {
        // lex always ends with Eof and the parser never advances past it
        &self.tokens[self.pos.min(self.tokens.len() - 1)].0
    }

    fn position(&self) -> usize {
        self.tokens[self.pos.min(self.tokens.len() - 1)].1
    }

    const fn advance(&mut self) {
        if self.pos < self.tokens.len() - 1 {
            self.pos += 1;
        }
    }

    fn error(&self, expected: &'static str) -> ParseError {
        ParseError::UnexpectedToken {
            expected,
            found: self.peek().describe(),
            position: self.position(),
        }
    }

    fn expect_end(&self) -> Result<(), ParseError> {
        if *self.peek() == Token::Eof {
            Ok(())
        } else {
            Err(self.error("end of input"))
        }
    }

    fn expr(&mut self) -> Result<Term, ParseError> {
        if *self.peek() == Token::Lambda {
            return self.lambda();
        }
        let head = self.atom()?;
        let mut args = Vec::new();
        loop {
            match self.peek() {
                Token::Ident(_) | Token::Num(_) | Token::LParen => args.push(self.atom()?),
                Token::Lambda => {
                    args.push(self.lambda()?);
                    break;
                }
                _ => break,
            }
        }
        Ok(Term::app(head, args))
    }

    fn lambda(&mut self) -> Result<Term, ParseError> {
        self.advance();
        let mut count = 0;
        while let Token::Ident(name) = self.peek() {
            self.binders.push(name.clone());
            count += 1;
            self.advance();
        }
        if count == 0 {
            return Err(self.error("a parameter name"));
        }
        if *self.peek() != Token::Dot {
            return Err(self.error("'.'"));
        }
        self.advance();
        let mut body = self.expr()?;
        for _ in 0..count {
            self.binders.pop();
            body = Term::abs(body);
        }
        Ok(body)
    }

    fn atom(&mut self) -> Result<Term, ParseError> {
        match self.peek().clone() {
            Token::Ident(name) => {
                self.advance();
                Ok(self.name(&name))
            }
            Token::Num(n) => {
                self.advance();
                Ok(Term::num(n))
            }
            Token::LParen => {
                self.advance();
                let inner = self.expr()?;
                if *self.peek() != Token::RParen {
                    return Err(self.error("')'"));
                }
                self.advance();
                Ok(inner)
            }
            _ => Err(self.error("an expression")),
        }
    }

    fn name(&self, name: &str) -> Term {
        if let Some(i) = self.binders.iter().rev().position(|b| b == name) {
            return Term::var(i + 1);
        }
        if self.exclude.as_deref() != Some(name)
            && let Some(term) = (self.resolve)(name)
        {
            // Definitions are closed, so this shift is normally a no-op.
            return shift(&term, self.binders.len(), 0);
        }
        Term::free(Rc::from(name))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::{abs, app};

    fn p(src: &str) -> Expr {
        parse(src).unwrap()
    }

    #[test]
    fn variables() {
        assert_eq!(p("x"), Expr::FreeVar("x".into()));
        assert_eq!(p("x'"), Expr::FreeVar("x'".into()));
        assert_eq!(p("_long_Name2"), Expr::FreeVar("_long_Name2".into()));
    }

    #[test]
    fn abstractions() {
        assert_eq!(p(r"\x. x"), abs!(1, 1));
        assert_eq!(p(r"\x y z. x"), abs!(3, 3));
        assert_eq!(p(r"\x. \y. y"), abs!(2, 1));
        // inner binder shadows the outer one
        assert_eq!(p(r"\x. \x. x"), abs!(2, 1));
        assert_eq!(
            p(r"\x y. x (\x. x y)"),
            abs!(2, app!(2, abs!(1, app!(1, 2))))
        );
    }

    #[test]
    fn applications_are_left_associative() {
        assert_eq!(p("f x y"), app!("f", "x", "y"));
        assert_eq!(p("f (x y)"), app!("f", app!("x", "y")));
        assert_eq!(p("(f x) y"), app!("f", "x", "y"));
    }

    #[test]
    fn lambda_extends_right() {
        assert_eq!(p(r"\x. x y"), abs!(1, app!(1, "y")));
        assert_eq!(p(r"f \x. x y"), app!("f", abs!(1, app!(1, "y"))));
        assert_eq!(p(r"(\x. x) y"), app!(abs!(1, 1), "y"));
    }

    #[test]
    fn numerals() {
        assert_eq!(p("0"), abs!(2, 1));
        assert_eq!(p("2"), abs!(2, app!(2, app!(2, 1))));
        assert_eq!(p(r"\f x. f (f x)"), p("2"));
    }

    #[test]
    fn comments_and_whitespace() {
        assert_eq!(p("  f\n  x -- the argument"), app!("f", "x"));
    }

    #[test]
    fn errors() {
        let cases = [
            ("", 0),
            (r"\. x", 1),
            (r"\x x", 4),
            ("(x", 2),
            ("x)", 1),
            ("f = x", 2),
            ("x # y", 2),
            ("2x", 1),
            ("99999999999999999999999", 0),
        ];
        for (src, position) in cases {
            let err = parse(src).unwrap_err();
            assert_eq!(err.position(), position, "{src}: {err}");
        }
    }

    #[test]
    fn error_messages() {
        let err = parse(r"\x y x").unwrap_err();
        assert_eq!(
            err.to_string(),
            "expected '.' but found end of input at column 7"
        );
    }

    #[test]
    fn statements() {
        let none = |_: &str| None;
        assert!(parse_statement("  -- nothing", &none).unwrap().is_none());
        let Some(Statement::Define(name, body)) = parse_statement("id = \\x. x", &none).unwrap()
        else {
            panic!("expected definition");
        };
        assert_eq!(name, "id");
        assert_eq!(body.to_expr().unwrap(), abs!(1, 1));
        assert!(matches!(
            parse_statement("f x", &none).unwrap(),
            Some(Statement::Eval(_))
        ));
    }

    #[test]
    fn resolver_inlines_definitions() {
        let id = parse_term(r"\x. x", &|_| None).unwrap();
        let resolve = |name: &str| (name == "id").then(|| id.clone());
        let term = parse_term(r"\a. id a", &resolve).unwrap();
        assert_eq!(term.to_expr().unwrap(), abs!(1, app!(abs!(1, 1), 1)));
    }

    #[test]
    fn definitions_do_not_resolve_their_own_name() {
        let resolve = |_: &str| Some(Term::num(0));
        let Some(Statement::Define(_, body)) = parse_statement("f = f g", &resolve).unwrap() else {
            panic!("expected definition");
        };
        assert_eq!(
            body.to_expr().unwrap(),
            app!("f", abs!(2, 1)),
            "own name stays free, other names resolve"
        );
    }
}
