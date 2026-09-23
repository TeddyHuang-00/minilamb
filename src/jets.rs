//! Pattern detection for common Church-encoded arithmetic ("jets").
//!
//! With De Bruijn indices, alpha-equivalent terms are structurally equal, so a
//! combinator such as `\m n f x. m f (n f x)` can be recognised wherever it
//! appears, whatever its variables were called, by comparing the cached
//! structural hash and then the structure. When a recognised combinator is
//! applied to arguments that normalize to numerals, the evaluator replaces the
//! whole application with the result computed natively, so `mul 1000 1000`
//! costs one step instead of millions of beta reductions.
//!
//! The patterns are the prelude definitions, a few common alternative
//! encodings, and the beta-normal forms of all of them.

use std::{cell::OnceCell, collections::BTreeMap, rc::Rc};

use crate::{
    eval::{EvalConfig, Machine},
    parser::parse_term,
    session::{PRELUDE, load_definitions},
    term::{Kind, Term},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Jet {
    Succ,
    Pred,
    Add,
    Sub,
    Mul,
    Pow,
    IsZero,
    Leq,
    Lt,
    Eq,
    Div,
    Mod,
}

impl Jet {
    pub const fn arity(self) -> usize {
        match self {
            Self::Succ | Self::Pred | Self::IsZero => 1,
            _ => 2,
        }
    }

    /// Computes the result, or `None` when it does not fit in a `u64` or the
    /// Church definition would not terminate (division by zero). The caller
    /// then falls back to ordinary reduction.
    pub fn apply(self, args: &[u64]) -> Option<Term> {
        let (a, b) = (args[0], args.get(1).copied().unwrap_or(0));
        let value = match self {
            Self::Succ => a.checked_add(1)?,
            Self::Pred => a.saturating_sub(1),
            Self::Add => a.checked_add(b)?,
            Self::Sub => a.saturating_sub(b),
            Self::Mul => a.checked_mul(b)?,
            Self::Pow => a.checked_pow(u32::try_from(b).ok()?)?,
            Self::Div => a.checked_div(b)?,
            Self::Mod => a.checked_rem(b)?,
            Self::IsZero => return Some(boolean(a == 0)),
            Self::Leq => return Some(boolean(a <= b)),
            Self::Lt => return Some(boolean(a < b)),
            Self::Eq => return Some(boolean(a == b)),
        };
        Some(Term::num(value))
    }
}

fn boolean(value: bool) -> Term {
    // false is `\t f. f`, which is also the numeral 0
    let index = if value { 2 } else { 1 };
    Term::abs(Term::abs(Term::var(index)))
}

const NAMED: [(&str, Jet); 12] = [
    ("succ", Jet::Succ),
    ("pred", Jet::Pred),
    ("add", Jet::Add),
    ("sub", Jet::Sub),
    ("mul", Jet::Mul),
    ("pow", Jet::Pow),
    ("iszero", Jet::IsZero),
    ("leq", Jet::Leq),
    ("lt", Jet::Lt),
    ("eq", Jet::Eq),
    ("div", Jet::Div),
    ("mod", Jet::Mod),
];

// `pow = \b e. e b` is deliberately absent: that term is also the generic
// "apply argument to function" combinator, and treating every use of it as
// arithmetic would eagerly evaluate arguments of ordinary code.
const ALTERNATIVES: [(&str, Jet); 4] = [
    (r"\n f x. n f (f x)", Jet::Succ),
    (r"\m n f x. n f (m f x)", Jet::Add),
    (r"\m n. m succ n", Jet::Add),
    (r"\m n. m (add n) 0", Jet::Mul),
];

pub struct JetTable {
    /// One bit per `hash % 64` of every pattern, to reject most heads with a
    /// single AND before touching the pattern list.
    bloom: u64,
    patterns: Vec<(Term, Jet)>,
}

impl JetTable {
    fn build() -> Self {
        let mut table = Self {
            bloom: 0,
            patterns: Vec::new(),
        };
        let Ok(defs) = load_definitions(PRELUDE) else {
            return table;
        };
        let defs: BTreeMap<_, _> = defs
            .into_iter()
            .map(|(name, term, _)| (name, term))
            .collect();
        for (name, jet) in NAMED {
            if let Some(term) = defs.get(name) {
                table.add(term.clone(), jet);
            }
        }
        for (src, jet) in ALTERNATIVES {
            if let Ok(term) = parse_term(src, &|name| defs.get(name).cloned()) {
                table.add(term, jet);
            }
        }
        let config = EvalConfig::plain(1_000);
        let originals: Vec<_> = table.patterns.clone();
        for (term, jet) in originals {
            // Recursive definitions are `Y f` applications without a normal
            // form; trying to normalize them would only burn the budget.
            if !matches!(term.kind(), Kind::Abs(_)) {
                continue;
            }
            if let Ok(normal) = Machine::new(&config).normalize(&term) {
                table.add(normal, jet);
            }
        }
        table
    }

    fn add(&mut self, term: Term, jet: Jet) {
        if self.patterns.iter().any(|(t, _)| *t == term) {
            return;
        }
        self.bloom |= 1 << (term.hash() % 64);
        self.patterns.push((term, jet));
    }

    pub fn lookup(&self, head: &Term) -> Option<Jet> {
        if self.bloom & (1 << (head.hash() % 64)) == 0 {
            return None;
        }
        self.patterns
            .iter()
            .find(|(pattern, _)| pattern == head)
            .map(|(_, jet)| *jet)
    }

    #[cfg(test)]
    pub const fn len(&self) -> usize {
        self.patterns.len()
    }
}

thread_local! {
    static TABLE: OnceCell<Rc<JetTable>> = const { OnceCell::new() };
}

/// The pattern table, built once per thread on first use.
pub fn table() -> Rc<JetTable> {
    TABLE.with(|cell| Rc::clone(cell.get_or_init(|| Rc::new(JetTable::build()))))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn table_contains_prelude_and_alternatives() {
        let table = table();
        assert!(table.len() >= NAMED.len() + ALTERNATIVES.len());
    }

    #[test]
    fn detects_alpha_equivalent_definitions() {
        let user_add = parse_term(r"\a b s z. a s (b s z)", &|_| None).unwrap();
        assert_eq!(table().lookup(&user_add), Some(Jet::Add));
        let not_add = parse_term(r"\a b s z. b s (b s z)", &|_| None).unwrap();
        assert_eq!(table().lookup(&not_add), None);
    }

    #[test]
    fn arithmetic() {
        let num = |args: &[u64], jet: Jet| jet.apply(args).and_then(|t| t.as_num());
        assert_eq!(num(&[3, 4], Jet::Add), Some(7));
        assert_eq!(num(&[3, 4], Jet::Sub), Some(0));
        assert_eq!(num(&[2, 10], Jet::Pow), Some(1024));
        assert_eq!(num(&[0], Jet::Pred), Some(0));
        assert_eq!(num(&[7, 2], Jet::Div), Some(3));
        assert_eq!(num(&[7, 2], Jet::Mod), Some(1));
        assert!(Jet::Div.apply(&[1, 0]).is_none());
        assert!(Jet::Mul.apply(&[u64::MAX, 2]).is_none());
        assert_eq!(Jet::IsZero.apply(&[0]), Some(boolean(true)));
        assert_eq!(Jet::Eq.apply(&[1, 2]), Some(boolean(false)));
    }
}
