//! Renders terms in the same syntax the parser accepts, so every printed
//! result can be pasted back as input.
//!
//! Binders are named by depth (`a`, `b`, ...), skipping any name that occurs
//! free in the term. Two binders that are both in scope therefore always get
//! different names, which rules out variable capture.

use std::{collections::HashSet, fmt::Write};

use crate::{
    reference::index_to_name,
    term::{Kind, Term},
};

/// Maximum numeral expanded into explicit `\f x. f (... x)` form when
/// [`FormatConfig::numerals`] is `false`.
pub(crate) const MAX_EXPANDED_NUMERAL_PRINT: u64 = 1_000;

/// Notation style for printed lambda abstractions and variables.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum LambdaNotation {
    /// Surface ASCII syntax: `\x. x`.
    #[default]
    Ascii,
    /// Unicode lambda syntax: `λx. x`.
    Unicode,
    /// De Bruijn syntax: `λ. 1`.
    DeBruijn,
}

/// Formatting options for rendering terms and reduction steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FormatConfig {
    pub notation: LambdaNotation,
    /// Render Church numerals as decimal digits (`0`, `1`, ...).
    pub numerals: bool,
}

impl Default for FormatConfig {
    fn default() -> Self {
        Self {
            notation: LambdaNotation::Ascii,
            numerals: true,
        }
    }
}

/// Renders `term` using the default ASCII surface syntax.
#[must_use]
pub fn render(term: &Term) -> String {
    render_with(term, FormatConfig::default())
}

/// Renders `term` using `config`.
#[must_use]
pub fn render_with(term: &Term, config: FormatConfig) -> String {
    let mut taken = HashSet::new();
    if config.notation != LambdaNotation::DeBruijn {
        collect_free(term, &mut taken);
    }
    let mut printer = Printer {
        taken,
        names: Vec::new(),
        next_candidate: 0,
        config,
        out: String::new(),
    };
    printer.term(term, 0);
    printer.out
}

pub(crate) fn dangling_name(k: usize, depth: usize) -> String {
    index_to_name(k - depth - 1)
}

fn collect_free(root: &Term, taken: &mut HashSet<String>) {
    let mut stack = vec![(root, 0usize)];
    while let Some((term, depth)) = stack.pop() {
        match term.kind() {
            Kind::Var(k) if *k > depth => {
                taken.insert(dangling_name(*k, depth));
            }
            Kind::Free(name) => {
                taken.insert(name.to_string());
            }
            Kind::Var(_) | Kind::Num(_) => {}
            Kind::Abs(body) => stack.push((body, depth + 1)),
            Kind::App(head, args) => {
                stack.push((head, depth));
                for arg in args {
                    stack.push((arg, depth));
                }
            }
        }
    }
}

pub(crate) fn write_expanded_numeral_body(out: &mut String, f: &str, x: &str, n: u64) {
    if n == 0 {
        out.push_str(x);
        return;
    }
    for i in 0..n {
        if i > 0 {
            out.push('(');
        }
        out.push_str(f);
        out.push(' ');
    }
    out.push_str(x);
    for _ in 1..n {
        out.push(')');
    }
}

struct Printer {
    taken: HashSet<String>,
    /// `names[d]` is the name of the binder at depth `d`.
    names: Vec<String>,
    next_candidate: usize,
    config: FormatConfig,
    out: String,
}

impl Printer {
    fn binder(&mut self, depth: usize) -> &str {
        while self.names.len() <= depth {
            let name = loop {
                let name = index_to_name(self.next_candidate);
                self.next_candidate += 1;
                if !self.taken.contains(&name) {
                    break name;
                }
            };
            self.names.push(name);
        }
        &self.names[depth]
    }

    const fn lambda_char(&self) -> char {
        match self.config.notation {
            LambdaNotation::Ascii => '\\',
            LambdaNotation::Unicode | LambdaNotation::DeBruijn => 'λ',
        }
    }

    fn is_rendered_abs(&self, term: &Term) -> bool {
        match term.kind() {
            Kind::Abs(_) => true,
            Kind::Num(n) => !self.config.numerals && *n <= MAX_EXPANDED_NUMERAL_PRINT,
            _ => false,
        }
    }

    fn term(&mut self, term: &Term, depth: usize) {
        match term.kind() {
            Kind::Var(k) if self.config.notation == LambdaNotation::DeBruijn => {
                let _ = write!(self.out, "{k}");
            }
            Kind::Var(k) if *k <= depth => {
                let name = self.binder(depth - k).to_owned();
                self.out.push_str(&name);
            }
            Kind::Var(k) => self.out.push_str(&dangling_name(*k, depth)),
            Kind::Free(name) => self.out.push_str(name),
            Kind::Num(n) if self.config.numerals || *n > MAX_EXPANDED_NUMERAL_PRINT => {
                let _ = write!(self.out, "{n}");
            }
            Kind::Num(n) => self.abs_chain(term, depth, Some(*n)),
            Kind::Abs(_) => self.abs_chain(term, depth, None),
            Kind::App(..) => {
                let (head, args) = term.spine();
                self.atom(head, depth, self.is_rendered_abs(head));
                for arg in args {
                    self.out.push(' ');
                    let parens = self.is_rendered_abs(arg) || matches!(arg.kind(), Kind::App(..));
                    self.atom(arg, depth, parens);
                }
            }
        }
    }

    fn abs_chain(&mut self, term: &Term, depth: usize, direct_num: Option<u64>) {
        if self.config.notation == LambdaNotation::DeBruijn {
            let mut count = 0usize;
            let mut t = term;
            while let Kind::Abs(body) = t.kind() {
                count += 1;
                t = body;
            }
            let num = direct_num.or_else(|| {
                t.as_num()
                    .filter(|n| !self.config.numerals && *n <= MAX_EXPANDED_NUMERAL_PRINT)
            });
            if num.is_some() {
                count += 2;
            }
            for _ in 0..count {
                self.out.push('λ');
            }
            self.out.push_str(". ");
            if let Some(n) = num {
                write_expanded_numeral_body(&mut self.out, "2", "1", n);
            } else {
                self.term(t, depth + count);
            }
            return;
        }

        self.out.push(self.lambda_char());
        let mut t = term;
        let mut d = depth;
        while let Kind::Abs(body) = t.kind() {
            if d > depth {
                self.out.push(' ');
            }
            let name = self.binder(d).to_owned();
            self.out.push_str(&name);
            d += 1;
            t = body;
        }
        let num = direct_num.or_else(|| {
            t.as_num()
                .filter(|n| !self.config.numerals && *n <= MAX_EXPANDED_NUMERAL_PRINT)
        });
        if let Some(n) = num {
            let f = self.binder(d).to_owned();
            let x = self.binder(d + 1).to_owned();
            if d > depth {
                self.out.push(' ');
            }
            self.out.push_str(&f);
            self.out.push(' ');
            self.out.push_str(&x);
            self.out.push_str(". ");
            write_expanded_numeral_body(&mut self.out, &f, &x, n);
        } else {
            self.out.push_str(". ");
            self.term(t, d);
        }
    }

    fn atom(&mut self, term: &Term, depth: usize, parens: bool) {
        if parens {
            self.out.push('(');
        }
        self.term(term, depth);
        if parens {
            self.out.push(')');
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::parser::parse_term;

    fn round(src: &str) -> String {
        render(&parse_term(src, &|_| None).unwrap())
    }

    #[test]
    fn formats() {
        assert_eq!(round(r"\x. x"), r"\a. a");
        assert_eq!(round(r"\x y z. x z (y z)"), r"\a b c. a c (b c)");
        assert_eq!(round(r"(\x. x) (\y. y)"), r"(\a. a) (\a. a)");
        assert_eq!(round("f (g x) y"), "f (g x) y");
        assert_eq!(round(r"\f x. f (f (f x))"), "3");
        assert_eq!(round(r"\p. p 0 12"), r"\a. a 0 12");
    }

    #[test]
    fn avoids_free_names() {
        assert_eq!(round(r"\x. a x"), r"\b. a b");
        assert_eq!(round(r"\x y. b x y"), r"\a c. b a c");
    }

    #[test]
    fn printed_terms_parse_back() {
        for src in [
            r"\x y. x (\z. z y) a",
            r"(\x. x x) (\x. x x)",
            r"\f. (\x. f (x x)) (\x. f (x x))",
            r"f (\x. x) 3 (g 0)",
            r"\a b c d e. e d c b a z",
        ] {
            let term = parse_term(src, &|_| None).unwrap();
            let printed = render(&term);
            assert_eq!(parse_term(&printed, &|_| None).unwrap(), term, "{printed}");
        }
    }

    #[test]
    fn unicode_debruijn_and_expanded_numerals() {
        let term = parse_term(r"\x y. x 2", &|_| None).unwrap();
        assert_eq!(
            render_with(
                &term,
                FormatConfig {
                    notation: LambdaNotation::Unicode,
                    numerals: true,
                },
            ),
            "λa b. a 2"
        );
        assert_eq!(
            render_with(
                &term,
                FormatConfig {
                    notation: LambdaNotation::DeBruijn,
                    numerals: true,
                },
            ),
            "λλ. 2 2"
        );
        assert_eq!(
            render_with(
                &parse_term("2", &|_| None).unwrap(),
                FormatConfig {
                    notation: LambdaNotation::Ascii,
                    numerals: false,
                },
            ),
            r"\a b. a (a b)"
        );
        assert_eq!(
            render_with(
                &parse_term("2", &|_| None).unwrap(),
                FormatConfig {
                    notation: LambdaNotation::DeBruijn,
                    numerals: false,
                },
            ),
            "λλ. 2 (2 1)"
        );
    }
}
