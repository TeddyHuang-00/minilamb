//! Fast normal-order evaluator.
//!
//! The reference stepper (`reference::reduce_once`) clones the whole tree and
//! searches for the next redex from the root on every step. This evaluator
//! produces the same reduction sequence (leftmost-outermost) but:
//! - reduces the head of a spine in a loop and only then normalizes the
//!   arguments and bodies once, left to right, so it never re-scans finished
//!   parts of the term;
//! - performs each beta step with a single fused substitute-and-shift pass over
//!   shared `Term`s, skipping subtrees that cannot contain the variable;
//! - optionally applies jets (see `jets`): known arithmetic combinators applied
//!   to numerals are replaced by their result in one step;
//! - optionally shares work between copies of a closed subterm: normal order
//!   duplicates unevaluated arguments, and each copy would otherwise be reduced
//!   again. Weak head normal forms of shared closed applications and normal
//!   forms of closed terms are memoized (call-by-need for closed thunks).

use std::{collections::HashMap, rc::Rc};

use thiserror::Error;

use crate::{
    expr::Expr,
    jets::{self, JetTable},
    reference::simplify,
    term::{Kind, Term, shift, subst},
};

/// Errors that can occur during lambda calculus evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum EvaluationError {
    /// Evaluation exceeded the maximum number of reduction steps.
    #[error("Reduction limit of {0} steps exceeded")]
    ReductionLimitExceeded(usize),
    /// The expression is invalid or malformed.
    #[error("Invalid expression: {0}")]
    InvalidExpression(String),
    /// The result is a numeral too large to expand into an `Expr`.
    #[error("Numeral {0} is too large to expand into an expression")]
    NumeralTooLarge(u64),
    /// Evaluation exceeded the configured recursion depth limit.
    #[error("Recursion depth limit of {0} exceeded")]
    DepthLimitExceeded(usize),
}

/// Default memoization table capacity on native targets.
pub const DEFAULT_MEMO_LIMIT: usize = 1 << 20;

/// Conservative recursion depth limit for `wasm32` environments.
pub const WASM_MAX_DEPTH: usize = 256;

/// Conservative memoization capacity for `wasm32` environments.
pub const WASM_MEMO_LIMIT: usize = 1 << 16;

/// Evaluation settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvalConfig {
    /// Maximum number of reduction steps (beta steps plus jet applications).
    pub max_steps: usize,
    /// Replace recognised arithmetic combinators applied to numerals by their
    /// result. Jets evaluate the arguments of these combinators eagerly; see
    /// the crate documentation for the trade-off.
    pub jets: bool,
    /// Reuse the reduction of a closed subterm across all its copies. This
    /// does not change results or termination, only the number of steps.
    pub sharing: bool,
    /// Optional recursion depth limit to avoid overflowing small stacks such as
    /// WASM's 1 MiB shadow stack.
    pub max_depth: Option<usize>,
    /// Maximum entries kept in each sharing memo table before clearing.
    pub memo_limit: usize,
}

impl EvalConfig {
    /// Plain normal-order reduction: no jets and no sharing, so step counts
    /// match the reference stepper exactly.
    #[must_use]
    pub const fn plain(max_steps: usize) -> Self {
        Self {
            max_steps,
            jets: false,
            sharing: false,
            max_depth: None,
            memo_limit: DEFAULT_MEMO_LIMIT,
        }
    }

    /// Resource-bounded configuration tuned for `wasm32` environments (Typst
    /// plugins and browsers).
    #[must_use]
    pub const fn wasm() -> Self {
        Self {
            max_steps: 1_000_000,
            jets: true,
            sharing: true,
            max_depth: Some(WASM_MAX_DEPTH),
            memo_limit: WASM_MEMO_LIMIT,
        }
    }
}

impl Default for EvalConfig {
    fn default() -> Self {
        #[cfg(target_arch = "wasm32")]
        {
            Self::wasm()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self {
                max_steps: 10_000_000,
                jets: true,
                sharing: true,
                max_depth: None,
                memo_limit: DEFAULT_MEMO_LIMIT,
            }
        }
    }
}

/// Counters collected during one evaluation.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Stats {
    /// Beta reductions performed.
    pub beta_steps: usize,
    /// Jet applications performed (each replaces many beta steps).
    pub jet_hits: usize,
    /// Reductions answered from the sharing memo.
    pub memo_hits: usize,
}

/// Evaluates `expr` to normal form with the default optimizations.
///
/// # Errors
/// Returns [`EvaluationError::ReductionLimitExceeded`] when no normal form is
/// reached within `max_steps`, or another variant for malformed input.
///
/// # Examples
/// ```
/// use minilamb::{evaluate, parse};
///
/// let expr = parse(r"(\x. x) y").unwrap();
/// assert_eq!(evaluate(&expr, 100).unwrap(), parse("y").unwrap());
/// ```
pub fn evaluate(expr: &Expr, max_steps: usize) -> Result<Expr, EvaluationError> {
    let config = EvalConfig {
        max_steps,
        ..EvalConfig::default()
    };
    evaluate_with(expr, &config).map(|(expr, _)| expr)
}

/// Evaluates `expr` to normal form and reports reduction statistics.
///
/// # Errors
/// Same as [`evaluate`].
///
/// # Examples
/// ```
/// use minilamb::{EvalConfig, evaluate_with, parse};
///
/// let expr = parse(r"(\x y. x) a b").unwrap();
/// let config = EvalConfig::plain(100);
/// let (result, stats) = evaluate_with(&expr, &config).unwrap();
/// assert_eq!(result, parse("a").unwrap());
/// assert_eq!(stats.beta_steps, 2);
/// ```
pub fn evaluate_with(expr: &Expr, config: &EvalConfig) -> Result<(Expr, Stats), EvaluationError> {
    let term = Term::from_expr(expr)?;
    let mut machine = Machine::new(config);
    let result = machine.normalize(&term)?;
    Ok((simplify(&result.to_expr()?), machine.stats))
}

/// Memo from a node's address to (node, result). Holding the node keeps the
/// address from being reused by a different term while the entry exists.
type Memo = HashMap<usize, (Term, Term)>;

fn recall(memo: &Memo, term: &Term) -> Option<Term> {
    memo.get(&term.id()).map(|(_, result)| result.clone())
}

fn remember(memo: &mut Memo, limit: usize, term: &Term, result: &Term) {
    if limit == 0 {
        return;
    }
    if memo.len() >= limit {
        memo.clear();
    }
    memo.insert(term.id(), (term.clone(), result.clone()));
}

pub(crate) struct Machine {
    max_steps: usize,
    max_depth: Option<usize>,
    memo_limit: usize,
    steps: usize,
    jets: Option<Rc<JetTable>>,
    sharing: bool,
    /// Closed node to its normal form.
    normal_memo: Memo,
    /// Shared closed application to its weak head normal form.
    head_memo: Memo,
    pub stats: Stats,
}

impl Machine {
    pub(crate) fn new(config: &EvalConfig) -> Self {
        Self {
            max_steps: config.max_steps,
            max_depth: config.max_depth,
            memo_limit: config.memo_limit,
            steps: 0,
            jets: config.jets.then(jets::table),
            sharing: config.sharing,
            normal_memo: Memo::new(),
            head_memo: Memo::new(),
            stats: Stats::default(),
        }
    }

    const fn check_depth(&self, depth: usize) -> Result<(), EvaluationError> {
        if let Some(limit) = self.max_depth
            && depth > limit
        {
            return Err(EvaluationError::DepthLimitExceeded(limit));
        }
        Ok(())
    }

    const fn charge(&mut self, steps: usize) -> Result<(), EvaluationError> {
        self.steps += steps;
        if self.steps > self.max_steps {
            return Err(EvaluationError::ReductionLimitExceeded(self.max_steps));
        }
        Ok(())
    }

    /// Normalizes `term` in normal order: reduce the head, then normalize the
    /// body or the arguments left to right.
    pub(crate) fn normalize(&mut self, term: &Term) -> Result<Term, EvaluationError> {
        self.normalize_at(term, 0)
    }

    fn normalize_at(&mut self, term: &Term, depth: usize) -> Result<Term, EvaluationError> {
        self.check_depth(depth)?;
        self.check_depth(term.depth())?;
        if term.nf() {
            return Ok(term.clone());
        }
        // Substitution only shares a node between several places when it is
        // closed, so memo entries for open nodes would almost never hit.
        let memoize = self.sharing && term.fv() == 0;
        if memoize && let Some(normal) = recall(&self.normal_memo, term) {
            self.stats.memo_hits += 1;
            return Ok(normal);
        }
        let (head, mut stack) = self.head_reduce(term.clone(), Vec::new(), depth)?;
        let normal = if let Kind::Abs(body) = head.kind() {
            Term::abs(self.normalize_at(body, depth + 1)?)
        } else {
            let mut args = Vec::with_capacity(stack.len());
            while let Some(arg) = stack.pop() {
                args.push(self.normalize_at(&arg, depth + 1)?);
            }
            Term::app(head, args)
        };
        if memoize {
            remember(&mut self.normal_memo, self.memo_limit, term, &normal);
        }
        Ok(normal)
    }

    /// Reduces `head` applied to `stack` until the head is an abstraction with
    /// no arguments left, or a variable or numeral that cannot be reduced.
    ///
    /// `stack` holds the pending arguments in reverse order, so the next one
    /// to consume is always `stack.last()`.
    fn head_reduce(
        &mut self,
        mut head: Term,
        mut stack: Vec<Term>,
        depth: usize,
    ) -> Result<(Term, Vec<Term>), EvaluationError> {
        loop {
            if !stack.is_empty()
                && let Some(result) = self.try_jet(&head, &mut stack, depth)?
            {
                head = result;
                continue;
            }
            let next = match head.kind() {
                Kind::App(..) if self.sharing && head.fv() == 0 && head.is_shared() => {
                    // Normal order would reduce this spine to weak head normal
                    // form right now anyway, so doing it once for all copies
                    // never evaluates anything normal order would not.
                    let whnf = self.shared_whnf(&head, depth + 1)?;
                    if let Kind::App(inner, args) = whnf.kind() {
                        stack.extend(args.iter().rev().cloned());
                        inner.clone()
                    } else {
                        whnf
                    }
                }
                Kind::App(inner, args) => {
                    stack.extend(args.iter().rev().cloned());
                    inner.clone()
                }
                Kind::Abs(body) => {
                    let Some(arg) = stack.pop() else {
                        return Ok((head, stack));
                    };
                    self.charge(1)?;
                    self.stats.beta_steps += 1;
                    let next = subst(body, &arg, 0);
                    self.check_depth(next.depth())?;
                    next
                }
                Kind::Num(n) if !stack.is_empty() => {
                    let next = self.unfold(*n, &mut stack)?;
                    self.check_depth(next.depth())?;
                    next
                }
                Kind::Var(_) | Kind::Free(_) | Kind::Num(_) => return Ok((head, stack)),
            };
            head = next;
        }
    }

    fn shared_whnf(&mut self, term: &Term, depth: usize) -> Result<Term, EvaluationError> {
        self.check_depth(depth)?;
        if let Some(whnf) = recall(&self.head_memo, term) {
            self.stats.memo_hits += 1;
            return Ok(whnf);
        }
        let Kind::App(inner, args) = term.kind() else {
            return Ok(term.clone());
        };
        let stack = args.iter().rev().cloned().collect();
        let (head, stack) = self.head_reduce(inner.clone(), stack, depth)?;
        let whnf = Term::app(head, stack.into_iter().rev().collect());
        remember(&mut self.head_memo, self.memo_limit, term, &whnf);
        Ok(whnf)
    }

    /// Applies a compact numeral to the arguments on the stack. This performs
    /// the same one or two beta steps as the expanded `\f x. f (... x)` form.
    fn unfold(&mut self, n: u64, stack: &mut Vec<Term>) -> Result<Term, EvaluationError> {
        // Expansion allocates `n` nodes; bound it by the step budget (and depth
        // limit when configured) so a huge numeral fails cleanly instead of
        // exhausting memory or stack.
        let size = usize::try_from(n).unwrap_or(usize::MAX);
        if size > self.max_steps.saturating_sub(self.steps) {
            return Err(EvaluationError::ReductionLimitExceeded(self.max_steps));
        }
        if let Some(limit) = self.max_depth
            && size > limit
        {
            return Err(EvaluationError::DepthLimitExceeded(limit));
        }
        let Some(f) = stack.pop() else {
            return Ok(Term::num(n));
        };
        let (f, x, steps) = match stack.pop() {
            Some(x) => (f, x, 2),
            None => (shift(&f, 1, 0), Term::var(1), 1),
        };
        let mut body = x;
        for _ in 0..n {
            body = Term::app(f.clone(), vec![body]);
        }
        self.charge(steps)?;
        self.stats.beta_steps += steps;
        Ok(if steps == 1 { Term::abs(body) } else { body })
    }

    /// Replaces `head args...` by its value when `head` is a known combinator
    /// and its arguments evaluate to numerals.
    fn try_jet(
        &mut self,
        head: &Term,
        stack: &mut Vec<Term>,
        depth: usize,
    ) -> Result<Option<Term>, EvaluationError> {
        let Some(jet) = self.jets.as_ref().and_then(|table| table.lookup(head)) else {
            return Ok(None);
        };
        let arity = jet.arity();
        if stack.len() < arity {
            return Ok(None);
        }
        let mut values = [0; 2];
        for (i, value) in values.iter_mut().enumerate().take(arity) {
            let slot = stack.len() - 1 - i;
            let arg = &stack[slot];
            if arg.nf() && arg.as_num().is_none() {
                return Ok(None);
            }
            // Keeping the normalized argument is sound even when the jet does
            // not fire: it is a reduct of the original, so the final normal
            // form is unchanged and the work is not repeated later.
            let arg = self.normalize_at(arg, depth + 1)?;
            let Some(n) = arg.as_num() else {
                stack[slot] = arg;
                return Ok(None);
            };
            stack[slot] = arg;
            *value = n;
        }
        let Some(result) = jet.apply(&values[..arity]) else {
            return Ok(None);
        };
        self.charge(1)?;
        self.stats.jet_hits += 1;
        stack.truncate(stack.len() - arity);
        Ok(Some(result))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::{abs, app, parse, reference};

    fn run(src: &str, jets: bool) -> (Expr, Stats) {
        let config = EvalConfig {
            jets,
            ..EvalConfig::plain(100_000)
        };
        evaluate_with(&parse(src).unwrap(), &config).unwrap()
    }

    #[test]
    fn identity() {
        assert_eq!(run(r"(\x. x) y", false).0, parse("y").unwrap());
    }

    #[test]
    fn avoids_capture() {
        assert_eq!(run(r"(\x y. x) y", false).0, parse(r"\a. y").unwrap());
        assert_eq!(run(r"(\x y z. x) z", false).0, parse(r"\a b. z").unwrap());
    }

    #[test]
    fn reduces_under_binders() {
        assert_eq!(run(r"\a. (\x. x) a", false).0, parse(r"\a. a").unwrap());
    }

    #[test]
    fn normal_order_skips_divergent_argument() {
        let src = r"(\x y. y) ((\x. x x) (\x. x x)) z";
        assert_eq!(run(src, false).0, parse("z").unwrap());
    }

    #[test]
    fn omega_hits_limit() {
        let expr = parse(r"(\x. x x) (\x. x x)").unwrap();
        let err = evaluate(&expr, 50).unwrap_err();
        assert_eq!(err, EvaluationError::ReductionLimitExceeded(50));
    }

    #[test]
    fn step_counts_match_reference() {
        for src in [
            r"(\x y z. x z (y z)) (\x y. x) (\x y. x) a",
            r"(\n f x. f (n f x)) (\f x. f (f x))",
            r"(\m n f. m (n f)) 3 4",
            r"2 2 2",
            r"(\x. x x) (\x y. y x x) a",
        ] {
            let expr = parse(src).unwrap();
            let (expected, steps) = reference::evaluate_counting(&expr, 100_000).unwrap();
            let (result, stats) = run(src, false);
            assert_eq!(result, expected, "{src}");
            assert_eq!(stats.beta_steps, steps, "{src}");
        }
    }

    #[test]
    fn numeral_unfolding() {
        assert_eq!(run("3 f x", false).0, parse("f (f (f x))").unwrap());
        assert_eq!(run("2 f", false).0, parse(r"\a. f (f a)").unwrap());
        assert_eq!(run("0 f", false).0, parse(r"\a. a").unwrap());
    }

    #[test]
    fn unfolding_huge_numeral_respects_limit() {
        let config = EvalConfig::plain(1_000);
        let mut machine = Machine::new(&config);
        let term = Term::app(Term::num(1 << 40), vec![Term::free("f".into())]);
        assert!(machine.normalize(&term).is_err());
    }

    #[test]
    fn jets_match_plain_evaluation() {
        let add = r"(\m n f x. m f (n f x))";
        let mul = r"(\m n f. m (n f))";
        for src in [
            format!("{add} 3 4"),
            format!("{mul} 3 4"),
            format!("{mul} ({add} 2 3) 4"),
            format!(r"{add} 2 x"),
        ] {
            let (plain, _) = run(&src, false);
            let (jetted, stats) = run(&src, true);
            assert_eq!(plain, jetted, "{src}");
            if !src.ends_with('x') {
                assert!(stats.jet_hits > 0, "{src}");
            }
        }
    }

    #[test]
    fn sharing_reuses_normal_forms() {
        // `\x. f x x` duplicates the closed argument; its normal form is
        // only computed once with sharing on.
        let src = r"(\x. f x x) ((\y. y) (\z. z))";
        let plain = run(src, false);
        let config = EvalConfig {
            sharing: true,
            ..EvalConfig::plain(1_000)
        };
        let (shared, stats) = evaluate_with(&parse(src).unwrap(), &config).unwrap();
        assert_eq!(shared, plain.0);
        assert_eq!(stats.memo_hits, 1);
        assert!(stats.beta_steps < plain.1.beta_steps);
    }

    #[test]
    fn invalid_expression() {
        let err = evaluate(&Expr::App(vec![]), 10).unwrap_err();
        assert!(matches!(err, EvaluationError::InvalidExpression(_)));
    }

    #[test]
    fn dangling_indices_become_names() {
        let expr = app!(abs!(1, 1), 2);
        assert_eq!(evaluate(&expr, 10).unwrap(), Expr::FreeVar("b".into()));
    }

    #[test]
    fn wasm_config_runs_moderate_terms() {
        let wasm_cfg = EvalConfig::wasm();
        assert_eq!(
            evaluate_with(&parse("2 2 2").unwrap(), &wasm_cfg)
                .unwrap()
                .0,
            parse("16").unwrap()
        );
    }

    #[test]
    fn wasm_config_bounds_deep_reduction() {
        let wasm_cfg = EvalConfig::wasm();
        let deep_pure = parse("2 2 2 2").unwrap();
        assert_eq!(
            evaluate_with(&deep_pure, &wasm_cfg).unwrap_err(),
            EvaluationError::DepthLimitExceeded(WASM_MAX_DEPTH)
        );
    }

    #[test]
    fn wasm_config_bounds_unfolding_and_deep_ast() {
        let wasm_cfg = EvalConfig::wasm();
        let term = Term::app(
            Term::num(1000),
            vec![Term::free("f".into()), Term::free("x".into())],
        );
        let err = Machine::new(&wasm_cfg).normalize(&term).unwrap_err();
        assert_eq!(err, EvaluationError::DepthLimitExceeded(WASM_MAX_DEPTH));

        let deep_abs = Expr::Abs(300, Box::new(Expr::BoundVar(1)));
        let redex = Expr::App(vec![Expr::Abs(1, Box::new(Expr::BoundVar(1))), deep_abs]);
        let err = evaluate_with(&redex, &wasm_cfg).unwrap_err();
        assert_eq!(err, EvaluationError::DepthLimitExceeded(WASM_MAX_DEPTH));
    }
}
