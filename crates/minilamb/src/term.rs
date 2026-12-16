//! Internal term representation used by the parser, the fast evaluator and the
//! interpreter.
//!
//! Compared to the public [`Expr`] tree, a [`Term`] is:
//! - shared: subterms are reference counted, so substituting a closed argument
//!   or an unchanged subtree is a pointer copy instead of a deep clone;
//! - annotated: every node caches the highest De Bruijn index that escapes it
//!   (`fv`), whether it is already in normal form (`nf`) and a structural hash.
//!   `fv` lets substitution and shifting skip whole subtrees in O(1), `nf` lets
//!   normalization skip finished work, and the hash makes pattern detection
//!   (see `jets`) a cheap integer comparison;
//! - canonical: Church numerals are stored as `Num(n)` and applications are
//!   flat spines, so structurally equal terms always have the same shape.

use std::rc::Rc;

use crate::{eval::EvaluationError, expr::Expr};

/// Largest numeral that is expanded back into an [`Expr`]. A Church numeral
/// `n` needs `n` nested nodes, so anything bigger only lives as `Num`.
pub const MAX_EXPR_NUMERAL: u64 = 1_000_000;

#[derive(Debug)]
pub enum Kind {
    /// Bound variable, 1-based De Bruijn index.
    Var(usize),
    Free(Rc<str>),
    /// Single-binder abstraction.
    Abs(Term),
    /// Application, `args` non-empty. The head is an `App` only for a shared
    /// closed spine (see [`Term::app`]).
    App(Term, Vec<Term>),
    /// Church numeral `\f x. f (f ... (f x))`.
    Num(u64),
}

/// Structured AST node suitable for serialization to WASM hosts without
/// expanding large Church numerals into unary chains.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AstNode {
    Bound(usize),
    Free(String),
    Abs {
        param: Option<String>,
        level: usize,
        body: Box<Self>,
    },
    App(Vec<Self>),
    Num(u64),
}

#[derive(Debug)]
struct Node {
    kind: Kind,
    fv: usize,
    nf: bool,
    hash: u64,
    depth: usize,
}

impl Drop for Node {
    // Iterative drop prevents deep terms (such as unfolded numerals or long
    // lists) from overflowing the small 1 MiB WASM shadow stack.
    fn drop(&mut self) {
        fn drain_children(kind: &mut Kind, stack: &mut Vec<Term>) {
            match std::mem::replace(kind, Kind::Num(0)) {
                Kind::Abs(body) => stack.push(body),
                Kind::App(head, args) => {
                    stack.push(head);
                    stack.extend(args);
                }
                Kind::Var(_) | Kind::Free(_) | Kind::Num(_) => {}
            }
        }

        let mut stack = Vec::new();
        drain_children(&mut self.kind, &mut stack);
        while let Some(child) = stack.pop() {
            if let Ok(mut node) = Rc::try_unwrap(child.0) {
                drain_children(&mut node.kind, &mut stack);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct Term(Rc<Node>);

const fn mix(h: u64, v: u64) -> u64 {
    (h.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95)
}

fn hash_str(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Counts the `f` applications in the body of `\f x. f (f ... x)`, where `f`
/// is index 2 and `x` is index 1.
fn numeral_body(mut t: &Term) -> Option<u64> {
    let mut n = 0;
    loop {
        match t.kind() {
            Kind::Var(1) => return Some(n),
            Kind::App(head, args) if args.len() == 1 && matches!(head.kind(), Kind::Var(2)) => {
                n += 1;
                t = &args[0];
            }
            _ => return None,
        }
    }
}

impl Term {
    fn make(kind: Kind, fv: usize, nf: bool, hash: u64, depth: usize) -> Self {
        Self(Rc::new(Node {
            kind,
            fv,
            nf,
            hash,
            depth,
        }))
    }

    pub fn var(k: usize) -> Self {
        Self::make(Kind::Var(k), k, true, mix(1, k as u64), 1)
    }

    pub fn free(name: Rc<str>) -> Self {
        let hash = mix(2, hash_str(&name));
        Self::make(Kind::Free(name), 0, true, hash, 1)
    }

    pub fn num(n: u64) -> Self {
        Self::make(Kind::Num(n), 0, true, mix(5, n), 1)
    }

    /// Builds `\. body`, turning numeral-shaped terms into `Num`.
    pub fn abs(body: Self) -> Self {
        if let Kind::Abs(inner) = body.kind()
            && let Some(n) = numeral_body(inner)
        {
            return Self::num(n);
        }
        let fv = body.fv().saturating_sub(1);
        let nf = body.nf();
        let hash = mix(3, body.hash());
        let depth = body.depth() + 1;
        Self::make(Kind::Abs(body), fv, nf, hash, depth)
    }

    /// Builds `head args...`, flattening nested spines.
    ///
    /// A shared closed spine is kept as a unit instead, so the evaluator can
    /// reduce it once for all of its copies. Hashing and equality treat both
    /// shapes the same.
    pub fn app(head: Self, mut args: Vec<Self>) -> Self {
        if args.is_empty() {
            return head;
        }
        let keep = head.fv() == 0 && head.is_shared();
        let head = match head.kind() {
            Kind::App(inner, first) if !keep => {
                let mut all = Vec::with_capacity(first.len() + args.len());
                all.extend(first.iter().cloned());
                all.append(&mut args);
                args = all;
                inner.clone()
            }
            _ => head,
        };
        let (mut nf, mut hash) = match head.kind() {
            Kind::Var(_) | Kind::Free(_) => (true, mix(4, head.hash())),
            // continue the hash of the inner spine, as if it were flattened
            Kind::App(..) => (head.nf(), head.hash()),
            Kind::Abs(_) | Kind::Num(_) => (false, mix(4, head.hash())),
        };
        let mut fv = head.fv();
        let mut max_child_depth = head.depth();
        for arg in &args {
            fv = fv.max(arg.fv());
            nf &= arg.nf();
            hash = mix(hash, arg.hash());
            max_child_depth = max_child_depth.max(arg.depth());
        }
        Self::make(Kind::App(head, args), fv, nf, hash, max_child_depth + 1)
    }

    /// The head and all arguments of an application, looking through spines
    /// kept intact by [`Term::app`].
    pub fn spine(&self) -> (&Self, Vec<&Self>) {
        let mut groups = Vec::new();
        let mut head = self;
        while let Kind::App(inner, args) = head.kind() {
            groups.push(args);
            head = inner;
        }
        let args = groups.into_iter().rev().flatten().collect();
        (head, args)
    }

    pub fn kind(&self) -> &Kind {
        &self.0.kind
    }

    /// Highest De Bruijn index escaping this term (0 means closed).
    pub fn fv(&self) -> usize {
        self.0.fv
    }

    /// True when the term contains no redex.
    pub fn nf(&self) -> bool {
        self.0.nf
    }

    pub fn hash(&self) -> u64 {
        self.0.hash
    }

    /// Structural AST depth of this term (leaves have depth 1).
    pub fn depth(&self) -> usize {
        self.0.depth
    }

    /// Identity of the shared node, for memoization keyed by sharing.
    pub fn id(&self) -> usize {
        Rc::as_ptr(&self.0) as usize
    }

    /// True when this node is referenced from more than one place.
    pub fn is_shared(&self) -> bool {
        Rc::strong_count(&self.0) > 1
    }

    pub fn as_num(&self) -> Option<u64> {
        match self.kind() {
            Kind::Num(n) => Some(*n),
            _ => None,
        }
    }

    /// Converts a public expression. Numeral-shaped abstractions become `Num`.
    ///
    /// # Errors
    /// Fails on index 0 or empty applications, which `Expr` can represent but
    /// are not lambda terms.
    pub fn from_expr(expr: &Expr) -> Result<Self, EvaluationError> {
        match expr {
            Expr::BoundVar(0) => Err(EvaluationError::InvalidExpression(
                "variable index 0 (indices are 1-based)".into(),
            )),
            Expr::BoundVar(k) => Ok(Self::var(*k)),
            Expr::FreeVar(name) => Ok(Self::free(name.as_str().into())),
            Expr::Abs(level, body) => {
                let mut total = *level;
                let mut cur = body.as_ref();
                while let Expr::Abs(inner_level, inner_body) = cur {
                    total += *inner_level;
                    cur = inner_body.as_ref();
                }
                let mut t = Self::from_expr(cur)?;
                for _ in 0..total {
                    t = Self::abs(t);
                }
                Ok(t)
            }
            Expr::App(items) => {
                let (head, args) = items.split_first().ok_or_else(|| {
                    EvaluationError::InvalidExpression("empty application".into())
                })?;
                let head = Self::from_expr(head)?;
                let args = args.iter().map(Self::from_expr).collect::<Result<_, _>>()?;
                Ok(Self::app(head, args))
            }
        }
    }

    /// Converts back to a public expression with compressed abstractions.
    ///
    /// # Errors
    /// Fails for numerals above [`MAX_EXPR_NUMERAL`].
    pub fn to_expr(&self) -> Result<Expr, EvaluationError> {
        match self.kind() {
            Kind::Var(k) => Ok(Expr::BoundVar(*k)),
            Kind::Free(name) => Ok(Expr::FreeVar(name.to_string())),
            Kind::Num(n) => {
                if *n > MAX_EXPR_NUMERAL {
                    return Err(EvaluationError::NumeralTooLarge(*n));
                }
                let mut body = Expr::BoundVar(1);
                for _ in 0..*n {
                    body = Expr::App(vec![Expr::BoundVar(2), body]);
                }
                Ok(Expr::Abs(2, Box::new(body)))
            }
            Kind::Abs(_) => {
                let mut level = 0;
                let mut t = self;
                while let Kind::Abs(body) = t.kind() {
                    level += 1;
                    t = body;
                }
                Ok(match t.to_expr()? {
                    Expr::Abs(inner, body) => Expr::Abs(level + inner, body),
                    body => Expr::Abs(level, Box::new(body)),
                })
            }
            Kind::App(..) => {
                let (head, args) = self.spine();
                let mut items = Vec::with_capacity(args.len() + 1);
                items.push(head.to_expr()?);
                for arg in args {
                    items.push(arg.to_expr()?);
                }
                Ok(Expr::App(items))
            }
        }
    }

    /// Converts to a structured [`AstNode`] without expanding [`Kind::Num`].
    #[must_use]
    pub fn to_ast(&self) -> AstNode {
        match self.kind() {
            Kind::Var(k) => AstNode::Bound(*k),
            Kind::Free(name) => AstNode::Free(name.to_string()),
            Kind::Num(n) => AstNode::Num(*n),
            Kind::Abs(_) => {
                let mut level = 0;
                let mut t = self;
                while let Kind::Abs(body) = t.kind() {
                    level += 1;
                    t = body;
                }
                match t.to_ast() {
                    AstNode::Abs {
                        param: None,
                        level: inner,
                        body,
                    } => AstNode::Abs {
                        param: None,
                        level: level + inner,
                        body,
                    },
                    other => AstNode::Abs {
                        param: None,
                        level,
                        body: Box::new(other),
                    },
                }
            }
            Kind::App(..) => {
                let (head, args) = self.spine();
                let mut items = Vec::with_capacity(args.len() + 1);
                items.push(head.to_ast());
                for arg in args {
                    items.push(arg.to_ast());
                }
                AstNode::App(items)
            }
        }
    }
}

impl PartialEq for Term {
    fn eq(&self, other: &Self) -> bool {
        if Rc::ptr_eq(&self.0, &other.0) {
            return true;
        }
        if self.hash() != other.hash() {
            return false;
        }
        match (self.kind(), other.kind()) {
            (Kind::Var(a), Kind::Var(b)) => a == b,
            (Kind::Free(a), Kind::Free(b)) => a == b,
            (Kind::Num(a), Kind::Num(b)) => a == b,
            (Kind::Abs(a), Kind::Abs(b)) => a == b,
            (Kind::App(..), Kind::App(..)) => {
                let (f, xs) = self.spine();
                let (g, ys) = other.spine();
                f == g && xs.len() == ys.len() && xs.iter().zip(ys).all(|(x, y)| *x == y)
            }
            _ => false,
        }
    }
}

impl Eq for Term {}

/// Adds `by` to every variable index above `cutoff`.
pub fn shift(t: &Term, by: usize, cutoff: usize) -> Term {
    if by == 0 || t.fv() <= cutoff {
        return t.clone();
    }
    match t.kind() {
        Kind::Var(k) => Term::var(k + by),
        Kind::Abs(body) => Term::abs(shift(body, by, cutoff + 1)),
        Kind::App(head, args) => Term::app(
            shift(head, by, cutoff),
            args.iter().map(|a| shift(a, by, cutoff)).collect(),
        ),
        Kind::Free(_) | Kind::Num(_) => t.clone(),
    }
}

/// Beta-reduces `(\. body) arg` in one pass: index `depth + 1` is replaced by
/// `arg` (shifted under the `depth` binders crossed) and indices above it are
/// decremented because the binder disappears.
pub fn subst(t: &Term, arg: &Term, depth: usize) -> Term {
    if t.fv() <= depth {
        return t.clone();
    }
    match t.kind() {
        Kind::Var(k) if *k == depth + 1 => shift(arg, depth, 0),
        Kind::Var(k) => Term::var(k - 1),
        Kind::Abs(body) => Term::abs(subst(body, arg, depth + 1)),
        Kind::App(head, args) => Term::app(
            subst(head, arg, depth),
            args.iter().map(|a| subst(a, arg, depth)).collect(),
        ),
        Kind::Free(_) | Kind::Num(_) => t.clone(),
    }
}

/// Replaces the free name `name` with a new outermost binder, returning
/// `None` when the name does not occur.
pub fn abstract_free(t: &Term, name: &str, depth: usize) -> Option<Term> {
    match t.kind() {
        Kind::Free(n) if &**n == name => Some(Term::var(depth + 1)),
        Kind::Var(_) | Kind::Free(_) | Kind::Num(_) => None,
        Kind::Abs(body) => abstract_free(body, name, depth + 1).map(Term::abs),
        Kind::App(head, args) => {
            let new_head = abstract_free(head, name, depth);
            let new_args: Vec<_> = args.iter().map(|a| abstract_free(a, name, depth)).collect();
            if new_head.is_none() && new_args.iter().all(Option::is_none) {
                return None;
            }
            let head = new_head.unwrap_or_else(|| shift(head, 1, depth));
            let args = new_args
                .into_iter()
                .zip(args)
                .map(|(new, old)| new.unwrap_or_else(|| shift(old, 1, depth)))
                .collect();
            Some(Term::app(head, args))
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::{abs, app};

    fn free(name: &str) -> Term {
        Term::free(name.into())
    }

    #[test]
    fn numerals_are_canonicalized() {
        let two = Term::abs(Term::abs(Term::app(
            Term::var(2),
            vec![Term::app(Term::var(2), vec![Term::var(1)])],
        )));
        assert_eq!(two.as_num(), Some(2));
        assert_eq!(Term::abs(Term::abs(Term::var(1))).as_num(), Some(0));
        assert_eq!(Term::abs(Term::abs(Term::var(2))).as_num(), None);
    }

    #[test]
    fn app_flattens_spines() {
        let inner = Term::app(free("f"), vec![free("a")]);
        let outer = Term::app(inner, vec![free("b")]);
        let flat = Term::app(free("f"), vec![free("a"), free("b")]);
        assert_eq!(outer, flat);
        assert_eq!(outer.hash(), flat.hash());
    }

    #[test]
    fn shared_closed_spines_stay_intact_but_compare_flat() {
        let inner = Term::app(free("f"), vec![free("a")]);
        let keep = inner.clone();
        let outer = Term::app(inner, vec![free("b")]);
        let Kind::App(head, _) = outer.kind() else {
            panic!("expected application");
        };
        assert!(Rc::ptr_eq(&head.0, &keep.0));
        let flat = Term::app(free("f"), vec![free("a"), free("b")]);
        assert_eq!(outer, flat);
        assert_eq!(outer.hash(), flat.hash());
        assert_eq!(outer.to_expr().unwrap(), flat.to_expr().unwrap());
    }

    #[test]
    fn annotations() {
        let t = Term::abs(Term::app(Term::var(1), vec![Term::var(3)]));
        assert_eq!(t.fv(), 2);
        assert!(t.nf());
        let redex = Term::app(Term::abs(Term::var(1)), vec![free("x")]);
        assert!(!redex.nf());
        assert!(!Term::abs(redex).nf());
    }

    #[test]
    fn subst_shifts_and_decrements() {
        // (\. \. 2 3) applied to index 5 => \. 6 2
        let body = Term::abs(Term::app(Term::var(2), vec![Term::var(3)]));
        let result = subst(&body, &Term::var(5), 0);
        let expected = Term::abs(Term::app(Term::var(6), vec![Term::var(2)]));
        assert_eq!(result, expected);
    }

    #[test]
    fn subst_shares_closed_subterms() {
        let closed = Term::abs(Term::var(1));
        let body = Term::app(Term::var(1), vec![closed.clone()]);
        let result = subst(&body, &free("x"), 0);
        let Kind::App(_, args) = result.kind() else {
            panic!("expected application");
        };
        assert!(Rc::ptr_eq(&args[0].0, &closed.0));
    }

    #[test]
    fn expr_round_trip() {
        let expr = abs!(3, app!(3, 1, app!(2, 1), "y"));
        let term = Term::from_expr(&expr).unwrap();
        assert_eq!(term.to_expr().unwrap(), expr);
    }

    #[test]
    fn invalid_exprs_are_rejected() {
        assert!(Term::from_expr(&Expr::BoundVar(0)).is_err());
        assert!(Term::from_expr(&Expr::App(vec![])).is_err());
    }

    #[test]
    fn huge_numerals_do_not_materialize() {
        assert!(Term::num(MAX_EXPR_NUMERAL + 1).to_expr().is_err());
    }

    #[test]
    fn abstract_free_binds_name() {
        let t = Term::abs(Term::app(free("f"), vec![Term::var(1)]));
        let abstracted = abstract_free(&t, "f", 0).unwrap();
        assert_eq!(
            abstracted,
            Term::abs(Term::app(Term::var(2), vec![Term::var(1)]))
        );
        assert!(abstract_free(&t, "g", 0).is_none());
    }

    #[test]
    fn iterative_drop_handles_deep_terms() {
        let mut t = Term::var(1);
        for _ in 0..50_000 {
            t = Term::abs(t);
        }
        drop(t);
    }
}
