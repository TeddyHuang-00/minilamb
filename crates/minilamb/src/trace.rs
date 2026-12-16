//! Step-by-step normal-order reduction tracing and redex highlighting.
//!
//! Supports two modes:
//! - [`TraceMode::Canonical`]: delegates reduction to
//!   [`crate::reference::reduce_once`] and renders canonical generated binder
//!   names (`a`, `b`, ...).
//! - [`TraceMode::Named`]: uses a De Bruijn AST annotated with original binder
//!   names (`NamedExpr`) so substitution remains capture-free while preserving
//!   user binder names (appending `'` only when capture or shadowing occurs).

use std::{collections::HashSet, fmt::Write};

use crate::{
    eval::EvaluationError,
    expr::Expr,
    parser::TermBuilder,
    print::{
        FormatConfig, LambdaNotation, MAX_EXPANDED_NUMERAL_PRINT, dangling_name,
        write_expanded_numeral_body,
    },
    reference::{index_to_name, reduce_once},
    term::{AstNode, Term},
};

/// Maximum numeral unfolded during step-by-step tracing in
/// [`TraceMode::Named`].
const MAX_TRACE_UNFOLD: u64 = 10_000;

/// Naming strategy for step-by-step reduction traces.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum TraceMode {
    /// Canonical generated binder names (`a`, `b`, ...).
    #[default]
    Canonical,
    /// Preserve original binder names, renaming with `'` on capture/shadowing.
    Named,
}

/// Half-open `[start, end)` offset range inside [`TraceStep::output`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

impl Span {
    /// Converts UTF-8 byte offsets into UTF-16 code-unit offsets (for JS
    /// `String.prototype.slice`).
    #[must_use]
    pub fn to_utf16(self, text: &str) -> Self {
        let start = text
            .get(..self.start)
            .map_or(0, |prefix| prefix.encode_utf16().count());
        let end = text
            .get(..self.end)
            .map_or(start, |prefix| prefix.encode_utf16().count());
        Self { start, end }
    }
}

/// Byte spans for the single leftmost-outermost redex `((\x. body) arg)` to be
/// contracted on the next step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RedexHighlight {
    pub redex: Span,
    pub lambda: Span,
    pub arg: Span,
}

impl RedexHighlight {
    /// Converts all spans from UTF-8 byte offsets to UTF-16 code-unit offsets.
    #[must_use]
    pub fn to_utf16(self, text: &str) -> Self {
        Self {
            redex: self.redex.to_utf16(text),
            lambda: self.lambda.to_utf16(text),
            arg: self.arg.to_utf16(text),
        }
    }
}

/// Configuration for [`trace_expr`], [`trace_named`], and `Session::trace`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceOptions {
    pub mode: TraceMode,
    pub max_steps: usize,
    pub format: FormatConfig,
    pub highlight_redex: bool,
}

impl Default for TraceOptions {
    fn default() -> Self {
        Self {
            mode: TraceMode::Canonical,
            max_steps: 200,
            format: FormatConfig::default(),
            highlight_redex: true,
        }
    }
}

/// One reduction state in a trace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceStep {
    pub step: usize,
    pub output: String,
    pub numeral: Option<u64>,
    pub next_redex: Option<RedexHighlight>,
}

/// Result of tracing an expression up to a step limit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceOutcome {
    pub steps: Vec<TraceStep>,
    /// `true` when normal form was reached within `max_steps`.
    pub completed: bool,
    /// Names of session definitions equal to the final normal form.
    pub aliases: Vec<String>,
}

/// De Bruijn expression annotated with preferred binder names for
/// [`TraceMode::Named`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NamedExpr {
    Bound(usize),
    Free(String),
    Abs { param: String, body: Box<Self> },
    App(Vec<Self>),
    Num(u64),
}

impl NamedExpr {
    #[must_use]
    pub fn abs(param: impl Into<String>, body: Self) -> Self {
        Self::Abs {
            param: param.into(),
            body: Box::new(body),
        }
    }

    #[must_use]
    pub fn app(head: Self, args: Vec<Self>) -> Self {
        if args.is_empty() {
            return head;
        }
        let mut items = match head {
            Self::App(existing) => existing,
            other => vec![other],
        };
        items.extend(args);
        Self::App(items)
    }

    #[must_use]
    pub fn from_num(n: u64) -> Self {
        let mut body = Self::Bound(1);
        for _ in 0..n {
            body = Self::App(vec![Self::Bound(2), body]);
        }
        Self::abs("f", Self::abs("x", body))
    }

    /// Detects whether this term has Church-numeral shape `\f x. f^n x`.
    #[must_use]
    pub fn as_num(&self) -> Option<u64> {
        match self {
            Self::Num(n) => Some(*n),
            Self::Abs { body, .. } => {
                let Self::Abs { body: inner, .. } = body.as_ref() else {
                    return None;
                };
                let mut cur = inner.as_ref();
                let mut n = 0u64;
                loop {
                    match cur {
                        Self::Bound(1) => return Some(n),
                        Self::App(items)
                            if items.len() == 2 && matches!(items[0], Self::Bound(2)) =>
                        {
                            n = n.checked_add(1)?;
                            cur = &items[1];
                        }
                        _ => return None,
                    }
                }
            }
            _ => None,
        }
    }

    #[must_use]
    pub fn shift(&self, by: usize, cutoff: usize) -> Self {
        if by == 0 {
            return self.clone();
        }
        match self {
            Self::Bound(k) => Self::Bound(if *k > cutoff { k + by } else { *k }),
            Self::Free(name) => Self::Free(name.clone()),
            Self::Num(n) => Self::Num(*n),
            Self::Abs { param, body } => Self::abs(param.clone(), body.shift(by, cutoff + 1)),
            Self::App(items) => {
                Self::App(items.iter().map(|item| item.shift(by, cutoff)).collect())
            }
        }
    }

    #[must_use]
    pub fn subst(&self, arg: &Self, depth: usize) -> Self {
        match self {
            Self::Bound(k) if *k == depth + 1 => arg.shift(depth, 0),
            Self::Bound(k) if *k > depth + 1 => Self::Bound(k - 1),
            Self::Bound(k) => Self::Bound(*k),
            Self::Free(name) => Self::Free(name.clone()),
            Self::Num(n) => Self::Num(*n),
            Self::Abs { param, body } => Self::abs(param.clone(), body.subst(arg, depth + 1)),
            Self::App(items) => {
                Self::App(items.iter().map(|item| item.subst(arg, depth)).collect())
            }
        }
    }

    #[must_use]
    pub fn abstract_free(&self, name: &str, depth: usize) -> Option<Self> {
        match self {
            Self::Free(n) if n == name => Some(Self::Bound(depth + 1)),
            Self::Bound(_) | Self::Free(_) | Self::Num(_) => None,
            Self::Abs { param, body } => body
                .abstract_free(name, depth + 1)
                .map(|b| Self::abs(param.clone(), b)),
            Self::App(items) => {
                let mapped: Vec<_> = items
                    .iter()
                    .map(|item| item.abstract_free(name, depth))
                    .collect();
                if mapped.iter().all(Option::is_none) {
                    return None;
                }
                let rebuilt = mapped
                    .into_iter()
                    .zip(items)
                    .map(|(new, old)| new.unwrap_or_else(|| old.shift(1, depth)))
                    .collect();
                Some(Self::App(rebuilt))
            }
        }
    }

    /// Compiles self-referencing definitions into `Y (\name. body)`.
    #[must_use]
    pub fn close_recursion(name: &str, body: Self) -> Self {
        let Some(open) = body.abstract_free(name, 0) else {
            return body;
        };
        let half = Self::abs(
            "x",
            Self::App(vec![
                Self::Bound(2),
                Self::App(vec![Self::Bound(1), Self::Bound(1)]),
            ]),
        );
        let fix = Self::abs("f", Self::App(vec![half.clone(), half]));
        Self::App(vec![fix, Self::abs(name, open)])
    }

    /// Converts to a fast-evaluator [`Term`].
    #[must_use]
    pub(crate) fn to_term(&self) -> Term {
        match self {
            Self::Bound(k) => Term::var(*k),
            Self::Free(name) => Term::free(name.as_str().into()),
            Self::Num(n) => Term::num(*n),
            Self::Abs { body, .. } => Term::abs(body.to_term()),
            Self::App(items) => {
                let Some((head, args)) = items.split_first() else {
                    return Term::free("".into());
                };
                Term::app(head.to_term(), args.iter().map(Self::to_term).collect())
            }
        }
    }

    /// Converts to a structured [`AstNode`] keeping parameter names.
    #[must_use]
    pub fn to_ast(&self) -> AstNode {
        match self {
            Self::Bound(k) => AstNode::Bound(*k),
            Self::Free(name) => AstNode::Free(name.clone()),
            Self::Num(n) => AstNode::Num(*n),
            Self::Abs { param, body } => AstNode::Abs {
                param: Some(param.clone()),
                level: 1,
                body: Box::new(body.to_ast()),
            },
            Self::App(items) => AstNode::App(items.iter().map(Self::to_ast).collect()),
        }
    }
}

pub(crate) struct NamedBuilder<'a>(pub(crate) &'a (dyn Fn(&str) -> Option<NamedExpr> + 'a));

impl TermBuilder for NamedBuilder<'_> {
    type Output = NamedExpr;

    fn var(&mut self, index: usize) -> Self::Output {
        NamedExpr::Bound(index)
    }

    fn free(&mut self, name: &str) -> Self::Output {
        NamedExpr::Free(name.to_owned())
    }

    fn num(&mut self, value: u64) -> Self::Output {
        NamedExpr::Num(value)
    }

    fn abs(&mut self, param: &str, body: Self::Output) -> Self::Output {
        NamedExpr::abs(param, body)
    }

    fn app(&mut self, head: Self::Output, args: Vec<Self::Output>) -> Self::Output {
        NamedExpr::app(head, args)
    }

    fn resolve(&mut self, name: &str, depth: usize) -> Option<Self::Output> {
        (self.0)(name).map(|expr| expr.shift(depth, 0))
    }
}

fn flatten_expr(expr: &Expr) -> Expr {
    match expr {
        Expr::BoundVar(k) => Expr::BoundVar(*k),
        Expr::FreeVar(name) => Expr::FreeVar(name.clone()),
        Expr::Abs(level, body) => Expr::Abs(*level, Box::new(flatten_expr(body))),
        Expr::App(items) => {
            let mut out = Vec::with_capacity(items.len());
            for (i, item) in items.iter().enumerate() {
                match flatten_expr(item) {
                    Expr::App(inner) if i == 0 => out.extend(inner),
                    other => out.push(other),
                }
            }
            Expr::App(out)
        }
    }
}

fn flatten_named(expr: &NamedExpr) -> NamedExpr {
    match expr {
        NamedExpr::Bound(k) => NamedExpr::Bound(*k),
        NamedExpr::Free(name) => NamedExpr::Free(name.clone()),
        NamedExpr::Num(n) => NamedExpr::Num(*n),
        NamedExpr::Abs { param, body } => NamedExpr::abs(param.clone(), flatten_named(body)),
        NamedExpr::App(items) => {
            let mut out = Vec::with_capacity(items.len());
            for (i, item) in items.iter().enumerate() {
                match flatten_named(item) {
                    NamedExpr::App(inner) if i == 0 => out.extend(inner),
                    other => out.push(other),
                }
            }
            NamedExpr::App(out)
        }
    }
}

fn detect_expr_numeral(expr: &Expr) -> Option<u64> {
    let mut outer = expr;
    let mut levels = 0usize;
    let mut inner_body = expr;
    while let Expr::Abs(lvl, body) = outer {
        levels += *lvl;
        inner_body = body;
        if levels >= 2 {
            break;
        }
        outer = body;
    }
    if levels != 2 {
        return None;
    }
    let mut cur = inner_body;
    let mut n = 0u64;
    loop {
        match cur {
            Expr::BoundVar(1) => return Some(n),
            Expr::App(items) if items.len() == 2 && matches!(items[0], Expr::BoundVar(2)) => {
                n = n.checked_add(1)?;
                cur = &items[1];
            }
            _ => return None,
        }
    }
}

/// Performs one leftmost-outermost beta step on a [`NamedExpr`].
///
/// # Errors
/// Returns [`EvaluationError::NumeralTooLarge`] when attempting to unfold a
/// numeral larger than `MAX_TRACE_UNFOLD`.
pub fn reduce_once_named(expr: &NamedExpr) -> Result<Option<NamedExpr>, EvaluationError> {
    match expr {
        NamedExpr::App(items) => {
            if items.len() < 2 {
                return Err(EvaluationError::InvalidExpression(
                    "application must have at least 2 expressions".into(),
                ));
            }
            match &items[0] {
                NamedExpr::Abs { body, .. } => {
                    let reduced = body.subst(&items[1], 0);
                    Ok(Some(if items.len() > 2 {
                        let mut rest = Vec::with_capacity(items.len() - 1);
                        rest.push(reduced);
                        rest.extend(items[2..].iter().cloned());
                        NamedExpr::App(rest)
                    } else {
                        reduced
                    }))
                }
                NamedExpr::Num(n) => {
                    if *n > MAX_TRACE_UNFOLD {
                        return Err(EvaluationError::NumeralTooLarge(*n));
                    }
                    let unfolded = NamedExpr::from_num(*n);
                    let NamedExpr::Abs { body, .. } = unfolded else {
                        return Ok(None);
                    };
                    let reduced = body.subst(&items[1], 0);
                    Ok(Some(if items.len() > 2 {
                        let mut rest = Vec::with_capacity(items.len() - 1);
                        rest.push(reduced);
                        rest.extend(items[2..].iter().cloned());
                        NamedExpr::App(rest)
                    } else {
                        reduced
                    }))
                }
                _ => {
                    for (i, item) in items.iter().enumerate() {
                        if let Some(reduced_item) = reduce_once_named(item)? {
                            let mut next = items.clone();
                            next[i] = reduced_item;
                            return Ok(Some(NamedExpr::App(next)));
                        }
                    }
                    Ok(None)
                }
            }
        }
        NamedExpr::Abs { param, body } => {
            Ok(reduce_once_named(body)?.map(|b| NamedExpr::abs(param.clone(), b)))
        }
        NamedExpr::Bound(_) | NamedExpr::Free(_) | NamedExpr::Num(_) => Ok(None),
    }
}

enum NodeView<'a, T> {
    Bound(usize),
    Free(&'a str),
    Num(u64),
    AbsChain {
        params: Vec<Option<&'a str>>,
        body: &'a T,
    },
    App(&'a [T]),
}

trait TraceTree: Sized {
    fn view(&self) -> NodeView<'_, Self>;
    fn is_redex_head(&self) -> bool;
    fn numeral_value(&self) -> Option<u64>;
    fn node_id(&self) -> usize {
        std::ptr::from_ref(self) as usize
    }
}

impl TraceTree for Expr {
    fn view(&self) -> NodeView<'_, Self> {
        match self {
            Self::BoundVar(k) => NodeView::Bound(*k),
            Self::FreeVar(name) => NodeView::Free(name),
            Self::Abs(..) => {
                let mut params = Vec::new();
                let mut cur = self;
                while let Self::Abs(level, body) = cur {
                    params.resize(params.len() + *level, None);
                    cur = body;
                }
                NodeView::AbsChain { params, body: cur }
            }
            Self::App(items) => NodeView::App(items),
        }
    }

    fn is_redex_head(&self) -> bool {
        matches!(self, Self::Abs(..))
    }

    fn numeral_value(&self) -> Option<u64> {
        detect_expr_numeral(self)
    }
}

impl TraceTree for NamedExpr {
    fn view(&self) -> NodeView<'_, Self> {
        match self {
            Self::Bound(k) => NodeView::Bound(*k),
            Self::Free(name) => NodeView::Free(name),
            Self::Num(n) => NodeView::Num(*n),
            Self::Abs { .. } => {
                let mut params = Vec::new();
                let mut cur = self;
                while let Self::Abs { param, body } = cur {
                    params.push(Some(param.as_str()));
                    cur = body;
                }
                NodeView::AbsChain { params, body: cur }
            }
            Self::App(items) => NodeView::App(items),
        }
    }

    fn is_redex_head(&self) -> bool {
        matches!(self, Self::Abs { .. } | Self::Num(_))
    }

    fn numeral_value(&self) -> Option<u64> {
        self.as_num()
    }
}

fn find_redex_id<T: TraceTree>(node: &T) -> Option<usize> {
    match node.view() {
        NodeView::App(items) => {
            if items.len() >= 2 && items[0].is_redex_head() {
                return Some(node.node_id());
            }
            for item in items {
                if let Some(id) = find_redex_id(item) {
                    return Some(id);
                }
            }
            None
        }
        NodeView::AbsChain { body, .. } => find_redex_id(body),
        NodeView::Bound(_) | NodeView::Free(_) | NodeView::Num(_) => None,
    }
}

fn collect_free_canonical<T: TraceTree>(root: &T, taken: &mut HashSet<String>) {
    let mut stack = vec![(root, 0usize)];
    while let Some((node, depth)) = stack.pop() {
        match node.view() {
            NodeView::Bound(k) if k > depth => {
                taken.insert(dangling_name(k, depth));
            }
            NodeView::Free(name) => {
                taken.insert(name.to_owned());
            }
            NodeView::Bound(_) | NodeView::Num(_) => {}
            NodeView::AbsChain { params, body } => {
                stack.push((body, depth + params.len()));
            }
            NodeView::App(items) => {
                for item in items {
                    stack.push((item, depth));
                }
            }
        }
    }
}

/// Collects all names occurring free inside `node` relative to `depth`
/// (including outer active binder names referenced by bound indices).
fn collect_blocked_names<T: TraceTree>(
    root: &T,
    base_depth: usize,
    active_names: &[String],
) -> HashSet<String> {
    let mut blocked = HashSet::new();
    let mut stack = vec![(root, base_depth)];
    while let Some((node, depth)) = stack.pop() {
        match node.view() {
            NodeView::Bound(k) => {
                if k > depth {
                    blocked.insert(dangling_name(k, depth));
                } else {
                    let target_depth = depth - k;
                    if target_depth < base_depth
                        && let Some(name) = active_names.get(target_depth)
                    {
                        blocked.insert(name.clone());
                    }
                }
            }
            NodeView::Free(name) => {
                blocked.insert(name.to_owned());
            }
            NodeView::Num(_) => {}
            NodeView::AbsChain { params, body } => {
                stack.push((body, depth + params.len()));
            }
            NodeView::App(items) => {
                for item in items {
                    stack.push((item, depth));
                }
            }
        }
    }
    blocked
}

fn fresh_prime_name(preferred: &str, blocked: &HashSet<String>) -> String {
    let mut candidate = preferred.to_owned();
    while blocked.contains(&candidate) {
        candidate.push('\'');
    }
    candidate
}

struct TracePrinter {
    format: FormatConfig,
    use_named: bool,
    taken: HashSet<String>,
    names: Vec<String>,
    next_candidate: usize,
    target_redex_id: Option<usize>,
    highlight: Option<RedexHighlight>,
    out: String,
}

impl TracePrinter {
    const fn lambda_char(&self) -> char {
        match self.format.notation {
            LambdaNotation::Ascii => '\\',
            LambdaNotation::Unicode | LambdaNotation::DeBruijn => 'λ',
        }
    }

    fn canonical_binder(&mut self, depth: usize) -> &str {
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

    fn is_rendered_abs<T: TraceTree>(&self, node: &T) -> bool {
        if let Some(n) = node.numeral_value()
            && self.format.numerals
            && n <= MAX_EXPANDED_NUMERAL_PRINT
        {
            return false;
        }
        match node.view() {
            NodeView::AbsChain { .. } => true,
            NodeView::Num(n) => !self.format.numerals && n <= MAX_EXPANDED_NUMERAL_PRINT,
            _ => false,
        }
    }

    fn render<T: TraceTree>(&mut self, node: &T, depth: usize) {
        if self.format.numerals
            && let Some(n) = node.numeral_value()
        {
            let _ = write!(self.out, "{n}");
            return;
        }

        match node.view() {
            NodeView::Bound(k) if self.format.notation == LambdaNotation::DeBruijn => {
                let _ = write!(self.out, "{k}");
            }
            NodeView::Bound(k) if k <= depth => {
                let name = if self.use_named {
                    self.names[depth - k].clone()
                } else {
                    self.canonical_binder(depth - k).to_owned()
                };
                self.out.push_str(&name);
            }
            NodeView::Bound(k) => self.out.push_str(&dangling_name(k, depth)),
            NodeView::Free(name) => self.out.push_str(name),
            NodeView::Num(n) => self.render_num(n, depth),
            NodeView::AbsChain { params, body } => self.render_abs_chain(&params, body, depth),
            NodeView::App(items) => self.render_app(node.node_id(), items, depth),
        }
    }

    fn render_num(&mut self, n: u64, depth: usize) {
        if self.format.numerals || n > MAX_EXPANDED_NUMERAL_PRINT {
            let _ = write!(self.out, "{n}");
            return;
        }
        if self.format.notation == LambdaNotation::DeBruijn {
            self.out.push_str("λλ. ");
            write_expanded_numeral_body(&mut self.out, "2", "1", n);
            return;
        }
        let saved_len = self.names.len();
        let (f, x) = if self.use_named {
            ("f".to_owned(), "x".to_owned())
        } else {
            (
                self.canonical_binder(depth).to_owned(),
                self.canonical_binder(depth + 1).to_owned(),
            )
        };
        self.out.push(self.lambda_char());
        self.out.push_str(&f);
        self.out.push(' ');
        self.out.push_str(&x);
        self.out.push_str(". ");
        write_expanded_numeral_body(&mut self.out, &f, &x, n);
        if self.use_named {
            self.names.truncate(saved_len);
        }
    }

    fn render_abs_chain<T: TraceTree>(&mut self, params: &[Option<&str>], body: &T, depth: usize) {
        if self.format.notation == LambdaNotation::DeBruijn {
            for _ in 0..params.len() {
                self.out.push('λ');
            }
            self.out.push_str(". ");
            self.render(body, depth + params.len());
            return;
        }
        self.out.push(self.lambda_char());
        let saved_len = self.names.len();
        if self.use_named {
            // For a multi-binder chain `\x y. body`, every binder must avoid
            // names free in `body` relative to the chain end, plus outer
            // binders referenced in `body`.
            let mut blocked = collect_blocked_names(body, depth + params.len(), &self.names);
            for (idx, param) in params.iter().enumerate() {
                if idx > 0 {
                    self.out.push(' ');
                }
                let preferred = param.unwrap_or("a");
                let chosen = fresh_prime_name(preferred, &blocked);
                blocked.insert(chosen.clone());
                self.out.push_str(&chosen);
                self.names.push(chosen);
            }
        } else {
            for idx in 0..params.len() {
                if idx > 0 {
                    self.out.push(' ');
                }
                let name = self.canonical_binder(depth + idx).to_owned();
                self.out.push_str(&name);
            }
        }
        self.out.push_str(". ");
        self.render(body, depth + params.len());
        if self.use_named {
            self.names.truncate(saved_len);
        }
    }

    fn render_app<T: TraceTree>(&mut self, node_id: usize, items: &[T], depth: usize) {
        let Some((head, args)) = items.split_first() else {
            return;
        };
        let is_target = self.target_redex_id == Some(node_id);
        let lambda_start = self.out.len();
        self.atom(head, depth, self.is_rendered_abs(head));
        let lambda_end = self.out.len();
        for (i, arg) in args.iter().enumerate() {
            self.out.push(' ');
            let parens = self.is_rendered_abs(arg) || matches!(arg.view(), NodeView::App(_));
            let arg_start = self.out.len();
            self.atom(arg, depth, parens);
            let arg_end = self.out.len();
            if is_target && i == 0 {
                self.highlight = Some(RedexHighlight {
                    redex: Span {
                        start: lambda_start,
                        end: arg_end,
                    },
                    lambda: Span {
                        start: lambda_start,
                        end: lambda_end,
                    },
                    arg: Span {
                        start: arg_start,
                        end: arg_end,
                    },
                });
            }
        }
    }

    fn atom<T: TraceTree>(&mut self, node: &T, depth: usize, parens: bool) {
        if parens {
            self.out.push('(');
        }
        self.render(node, depth);
        if parens {
            self.out.push(')');
        }
    }
}

fn render_step_node<T: TraceTree>(
    node: &T,
    use_named: bool,
    format: FormatConfig,
    highlight_redex: bool,
) -> (String, Option<u64>, Option<RedexHighlight>) {
    let mut taken = HashSet::new();
    if !use_named && format.notation != LambdaNotation::DeBruijn {
        collect_free_canonical(node, &mut taken);
    }
    let target_redex_id = if highlight_redex {
        find_redex_id(node)
    } else {
        None
    };
    let mut printer = TracePrinter {
        format,
        use_named,
        taken,
        names: Vec::new(),
        next_candidate: 0,
        target_redex_id,
        highlight: None,
        out: String::new(),
    };
    printer.render(node, 0);
    let numeral = node.numeral_value();
    (printer.out, numeral, printer.highlight)
}

/// Renders a [`NamedExpr`] with `format`.
#[must_use]
pub fn render_named(expr: &NamedExpr, format: FormatConfig) -> String {
    let flat = flatten_named(expr);
    render_step_node(&flat, true, format, false).0
}

/// Renders an [`Expr`] using `format`.
#[must_use]
pub fn render_expr(expr: &Expr, format: FormatConfig) -> String {
    let flat = flatten_expr(expr);
    render_step_node(&flat, false, format, false).0
}

fn trace_stepper(
    mut stepper: Stepper,
    options: &TraceOptions,
) -> Result<TraceOutcome, EvaluationError> {
    let mut steps = Vec::new();
    for _ in 0..=options.max_steps {
        steps.push(stepper.current(options.format, options.highlight_redex));
        if stepper.step_count() == options.max_steps || !stepper.advance()? {
            break;
        }
    }
    Ok(TraceOutcome {
        steps,
        completed: stepper.is_done(),
        aliases: Vec::new(),
    })
}

/// Traces normal-order reduction of an [`Expr`] in [`TraceMode::Canonical`].
///
/// # Errors
/// Returns [`EvaluationError`] if a step encounters an invalid expression or
/// exceeds unfolding bounds.
pub fn trace_expr(expr: &Expr, options: &TraceOptions) -> Result<TraceOutcome, EvaluationError> {
    trace_stepper(Stepper::canonical(expr), options)
}

/// Traces normal-order reduction of a [`NamedExpr`] in [`TraceMode::Named`].
///
/// # Errors
/// Returns [`EvaluationError`] if a step encounters an invalid expression or
/// exceeds unfolding bounds.
pub fn trace_named(
    expr: &NamedExpr,
    options: &TraceOptions,
) -> Result<TraceOutcome, EvaluationError> {
    trace_stepper(Stepper::named(expr), options)
}

#[derive(Debug, Clone)]
enum StepperState {
    Canonical(Expr),
    Named(NamedExpr),
}

/// Incremental single-step normal-order reduction cursor supporting both
/// [`TraceMode::Canonical`] and [`TraceMode::Named`].
#[derive(Debug, Clone)]
pub struct Stepper {
    state: StepperState,
    step: usize,
    done: bool,
}

impl Stepper {
    /// Creates a stepper in [`TraceMode::Canonical`].
    #[must_use]
    pub fn canonical(expr: &Expr) -> Self {
        let flat = flatten_expr(expr);
        let done = reduce_once(&flat).ok().flatten().is_none();
        Self {
            state: StepperState::Canonical(flat),
            step: 0,
            done,
        }
    }

    /// Creates a stepper in [`TraceMode::Named`].
    #[must_use]
    pub fn named(expr: &NamedExpr) -> Self {
        let flat = flatten_named(expr);
        let done = reduce_once_named(&flat).ok().flatten().is_none();
        Self {
            state: StepperState::Named(flat),
            step: 0,
            done,
        }
    }

    #[must_use]
    pub const fn step_count(&self) -> usize {
        self.step
    }

    #[must_use]
    pub const fn is_done(&self) -> bool {
        self.done
    }

    #[must_use]
    pub const fn mode(&self) -> TraceMode {
        match self.state {
            StepperState::Canonical(_) => TraceMode::Canonical,
            StepperState::Named(_) => TraceMode::Named,
        }
    }

    /// Renders the current state with optional redex highlighting.
    #[must_use]
    pub fn current(&self, format: FormatConfig, highlight_redex: bool) -> TraceStep {
        let (output, numeral, next_redex) = match &self.state {
            StepperState::Canonical(expr) => {
                render_step_node(expr, false, format, highlight_redex && !self.done)
            }
            StepperState::Named(expr) => {
                render_step_node(expr, true, format, highlight_redex && !self.done)
            }
        };
        TraceStep {
            step: self.step,
            output,
            numeral,
            next_redex: if self.done { None } else { next_redex },
        }
    }

    /// Returns the structured AST of the current state.
    #[must_use]
    pub fn current_ast(&self) -> AstNode {
        match &self.state {
            StepperState::Canonical(expr) => {
                Term::from_expr(expr).map_or_else(|_| AstNode::Bound(0), |t| t.to_ast())
            }
            StepperState::Named(expr) => expr.to_ast(),
        }
    }

    /// Converts the current state to a [`Term`] (for alias comparison).
    pub(crate) fn current_term(&self) -> Option<Term> {
        match &self.state {
            StepperState::Canonical(expr) => Term::from_expr(expr).ok(),
            StepperState::Named(expr) => Some(expr.to_term()),
        }
    }

    /// Advances by one beta step, returning `Ok(true)` if a step occurred or
    /// `Ok(false)` when already in normal form.
    ///
    /// # Errors
    /// Returns [`EvaluationError`] if reduction fails or exceeds unfolding
    /// caps.
    pub fn advance(&mut self) -> Result<bool, EvaluationError> {
        if self.done {
            return Ok(false);
        }
        let progressed = match &mut self.state {
            StepperState::Canonical(expr) => {
                let next = reduce_once(expr)
                    .map_err(|e| EvaluationError::InvalidExpression(e.to_string()))?;
                if let Some(reduced) = next {
                    *expr = flatten_expr(&reduced);
                    self.done = reduce_once(expr)
                        .map_err(|e| EvaluationError::InvalidExpression(e.to_string()))?
                        .is_none();
                    true
                } else {
                    self.done = true;
                    false
                }
            }
            StepperState::Named(expr) => {
                let next = reduce_once_named(expr)?;
                if let Some(reduced) = next {
                    *expr = flatten_named(&reduced);
                    self.done = reduce_once_named(expr)?.is_none();
                    true
                } else {
                    self.done = true;
                    false
                }
            }
        };
        if progressed {
            self.step += 1;
        }
        Ok(progressed)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::parser::{parse, parse_term_with};

    fn parse_named(src: &str) -> NamedExpr {
        parse_term_with(src, &mut NamedBuilder(&|_| None)).unwrap()
    }

    #[test]
    fn named_mode_preserves_names_and_avoids_capture() {
        let expr = parse_named(r"(\x y. x) y a");
        let trace = trace_named(
            &expr,
            &TraceOptions {
                mode: TraceMode::Named,
                ..TraceOptions::default()
            },
        )
        .unwrap();
        assert!(trace.completed);
        let outputs: Vec<&str> = trace.steps.iter().map(|s| s.output.as_str()).collect();
        assert_eq!(outputs, vec![r"(\x y. x) y a", r"(\y'. y) a", "y"]);

        // Outer binder `x` referenced inside inner binder `x` forces `x'`
        let shadow_ref = NamedExpr::abs(
            "x",
            NamedExpr::abs(
                "x",
                NamedExpr::App(vec![NamedExpr::Bound(1), NamedExpr::Bound(2)]),
            ),
        );
        assert_eq!(
            render_named(&shadow_ref, FormatConfig::default()),
            r"\x x'. x' x"
        );
        let shadow_num_shape = NamedExpr::abs(
            "x",
            NamedExpr::abs(
                "x",
                NamedExpr::App(vec![NamedExpr::Bound(2), NamedExpr::Bound(1)]),
            ),
        );
        assert_eq!(
            render_named(
                &shadow_num_shape,
                FormatConfig {
                    notation: LambdaNotation::Ascii,
                    numerals: false,
                },
            ),
            r"\x x'. x x'"
        );
    }

    #[test]
    fn redex_highlights_match_substrings() {
        let expr = parse_named(r"(\x y. x) (f z) b");
        let trace = trace_named(
            &expr,
            &TraceOptions {
                mode: TraceMode::Named,
                ..TraceOptions::default()
            },
        )
        .unwrap();
        let step0 = &trace.steps[0];
        let hl = step0.next_redex.unwrap();
        assert_eq!(
            &step0.output[hl.redex.start..hl.redex.end],
            r"(\x y. x) (f z)"
        );
        assert_eq!(&step0.output[hl.lambda.start..hl.lambda.end], r"(\x y. x)");
        assert_eq!(&step0.output[hl.arg.start..hl.arg.end], "(f z)");

        let step1 = &trace.steps[1];
        let hl1 = step1.next_redex.unwrap();
        assert_eq!(
            &step1.output[hl1.redex.start..hl1.redex.end],
            r"(\y. f z) b"
        );
        assert!(trace.steps[2].next_redex.is_none());
    }

    #[test]
    fn canonical_and_named_traces_match_step_count() {
        let src = r"(\n f x. f (n f x)) 2 a b";
        let canonical = trace_expr(&parse(src).unwrap(), &TraceOptions::default()).unwrap();
        let named = trace_named(
            &parse_named(src),
            &TraceOptions {
                mode: TraceMode::Named,
                ..TraceOptions::default()
            },
        )
        .unwrap();
        assert_eq!(canonical.steps.len(), named.steps.len());
        assert_eq!(
            canonical.steps.last().unwrap().output,
            named.steps.last().unwrap().output
        );
    }

    #[test]
    fn stepper_advances_incrementally() {
        let mut stepper = Stepper::named(&parse_named(r"(\x. x) ((\y. y) z)"));
        assert!(!stepper.is_done());
        assert_eq!(
            stepper.current(FormatConfig::default(), false).output,
            r"(\x. x) ((\y. y) z)"
        );
        assert!(stepper.advance().unwrap());
        assert_eq!(stepper.step_count(), 1);
        assert_eq!(
            stepper.current(FormatConfig::default(), false).output,
            r"(\y. y) z"
        );
        assert!(stepper.advance().unwrap());
        assert!(stepper.is_done());
        assert_eq!(stepper.current(FormatConfig::default(), false).output, "z");
        assert!(!stepper.advance().unwrap());
    }

    #[test]
    fn utf16_spans_account_for_unicode_lambda() {
        let expr = parse_named(r"(\x. x) y");
        let trace = trace_named(
            &expr,
            &TraceOptions {
                mode: TraceMode::Named,
                format: FormatConfig {
                    notation: LambdaNotation::Unicode,
                    numerals: true,
                },
                ..TraceOptions::default()
            },
        )
        .unwrap();
        let s0 = &trace.steps[0];
        let utf16 = s0.next_redex.unwrap().to_utf16(&s0.output);
        // "(λx. x) y" has 9 UTF-16 code units vs 10 UTF-8 bytes.
        assert_eq!(s0.next_redex.unwrap().redex, Span { start: 0, end: 10 });
        assert_eq!(utf16.redex, Span { start: 0, end: 9 });
    }
}
