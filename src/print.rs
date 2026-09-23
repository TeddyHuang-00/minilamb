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

pub fn render(term: &Term) -> String {
    let mut taken = HashSet::new();
    collect_free(term, 0, &mut taken);
    let mut printer = Printer {
        taken,
        names: Vec::new(),
        next_candidate: 0,
        out: String::new(),
    };
    printer.term(term, 0);
    printer.out
}

fn dangling_name(k: usize, depth: usize) -> String {
    index_to_name(k - depth - 1)
}

fn collect_free(term: &Term, depth: usize, taken: &mut HashSet<String>) {
    match term.kind() {
        Kind::Var(k) if *k > depth => {
            taken.insert(dangling_name(*k, depth));
        }
        Kind::Free(name) => {
            taken.insert(name.to_string());
        }
        Kind::Var(_) | Kind::Num(_) => {}
        Kind::Abs(body) => collect_free(body, depth + 1, taken),
        Kind::App(head, args) => {
            collect_free(head, depth, taken);
            for arg in args {
                collect_free(arg, depth, taken);
            }
        }
    }
}

struct Printer {
    taken: HashSet<String>,
    /// `names[d]` is the name of the binder at depth `d`.
    names: Vec<String>,
    next_candidate: usize,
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

    fn term(&mut self, term: &Term, depth: usize) {
        match term.kind() {
            Kind::Var(k) if *k <= depth => {
                let name = self.binder(depth - k).to_owned();
                self.out.push_str(&name);
            }
            Kind::Var(k) => self.out.push_str(&dangling_name(*k, depth)),
            Kind::Free(name) => self.out.push_str(name),
            Kind::Num(n) => {
                let _ = write!(self.out, "{n}");
            }
            Kind::Abs(_) => {
                self.out.push('\\');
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
                self.out.push_str(". ");
                self.term(t, d);
            }
            Kind::App(..) => {
                let (head, args) = term.spine();
                self.atom(head, depth, matches!(head.kind(), Kind::Abs(_)));
                for arg in args {
                    self.out.push(' ');
                    let parens = matches!(arg.kind(), Kind::Abs(_) | Kind::App(..));
                    self.atom(arg, depth, parens);
                }
            }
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
}
