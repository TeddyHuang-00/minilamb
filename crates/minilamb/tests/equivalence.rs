//! Randomized comparison of the fast evaluator against the reference stepper.

use minilamb::{EvalConfig, Expr, evaluate_with, parse, reference};

/// Small deterministic generator so failures are reproducible without extra
/// dependencies.
struct Rng(u64);

impl Rng {
    const fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    fn below(&mut self, n: u64) -> usize {
        usize::try_from(self.next() % n).unwrap_or(0)
    }
}

fn gen_term(rng: &mut Rng, depth: usize, size: usize) -> Expr {
    let leaf = size == 0 || rng.below(4) == 0;
    if leaf {
        return if depth > 0 && rng.below(4) != 0 {
            Expr::BoundVar(rng.below(depth as u64) + 1)
        } else {
            Expr::FreeVar(["x", "y", "z"][rng.below(3)].into())
        };
    }
    match rng.below(5) {
        0 | 1 => Expr::Abs(
            1 + rng.below(2),
            Box::new(gen_term(rng, depth + 1, size - 1)),
        ),
        2 => {
            // A redex: abstraction applied to arguments.
            let level = 1 + rng.below(2);
            let body = gen_term(rng, depth + level, size / 2);
            let mut items = vec![Expr::Abs(level, Box::new(body))];
            for _ in 0..=rng.below(2) {
                items.push(gen_term(rng, depth, size / 3));
            }
            Expr::App(items)
        }
        _ => {
            let mut items = vec![gen_term(rng, depth, size / 2)];
            for _ in 0..=rng.below(2) {
                items.push(gen_term(rng, depth, size / 3));
            }
            Expr::App(items)
        }
    }
}

#[test]
fn fast_evaluator_matches_reference() {
    let mut rng = Rng(0x5eed);
    let mut compared = 0;
    for case in 0..1500 {
        let expr = gen_term(&mut rng, 0, 10);
        let Ok((expected, steps)) = reference::evaluate_counting(&expr, 200) else {
            continue;
        };
        compared += 1;

        let plain = EvalConfig::plain(200);
        let (result, stats) = evaluate_with(&expr, &plain)
            .unwrap_or_else(|e| panic!("case {case}: {expr:?} failed: {e}"));
        assert_eq!(result, expected, "case {case}: {expr:?}");
        assert_eq!(stats.beta_steps, steps, "case {case}: {expr:?}");

        let jets = EvalConfig {
            max_steps: 10_000,
            ..EvalConfig::default()
        };
        let (jetted, _) = evaluate_with(&expr, &jets)
            .unwrap_or_else(|e| panic!("case {case}: {expr:?} failed with jets: {e}"));
        assert_eq!(jetted, expected, "case {case} with jets: {expr:?}");

        let printed = result.to_string();
        let reparsed = parse(&printed).unwrap_or_else(|e| panic!("{printed}: {e}"));
        assert_eq!(reparsed, result, "round trip of {printed}");
    }
    assert!(compared > 1000, "only {compared} terms normalized");
}

#[test]
fn church_arithmetic_matches_reference() {
    let defs = [
        ("succ", r"\n f x. f (n f x)"),
        ("pred", r"\n f x. n (\g h. h (g f)) (\u. x) (\u. u)"),
        ("add", r"\m n f x. m f (n f x)"),
        ("mul", r"\m n f. m (n f)"),
    ];
    let def = |name: &str| {
        defs.iter()
            .find(|(n, _)| *n == name)
            .map(|(_, src)| format!("({src})"))
            .unwrap_or_default()
    };
    let programs = [
        format!("{} 3 4", def("add")),
        format!("{} 3 4", def("mul")),
        format!("{} ({} 2 3) ({} 4)", def("mul"), def("add"), def("pred")),
        format!("{} ({} 5)", def("succ"), def("pred")),
    ];
    for program in programs {
        let expr = parse(&program).unwrap_or_else(|e| panic!("{program}: {e}"));
        let (expected, steps) = reference::evaluate_counting(&expr, 100_000)
            .unwrap_or_else(|e| panic!("{program}: {e}"));
        let plain = EvalConfig::plain(100_000);
        let (result, stats) = evaluate_with(&expr, &plain).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(result, expected, "{program}");
        assert_eq!(stats.beta_steps, steps, "{program}");
        let jets = EvalConfig {
            max_steps: 100_000,
            ..EvalConfig::default()
        };
        let (jetted, stats) = evaluate_with(&expr, &jets).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(jetted, expected, "{program}");
        assert!(stats.jet_hits > 0, "{program}");
    }
}
