//! Compares the original stepper with the new evaluator and each of its
//! optimizations. Run with `cargo bench`; pass a substring to filter
//! workloads, e.g. `cargo bench -- fib`.
//!
//! Every configuration must produce the same normal form; the harness
//! aborts if they disagree.

use std::{
    hint::black_box,
    time::{Duration, Instant},
};

use minilamb::{EvalConfig, Expr, Session, evaluate_with, reference};

struct Workload {
    name: &'static str,
    source: &'static str,
    /// The original stepper is quadratic or worse on large terms; only run it
    /// where it finishes in seconds.
    reference: bool,
    /// Some results (e.g. 20! as a unary numeral) are out of reach without
    /// jets; skip the jet-less configurations for those.
    plain: bool,
}

const DEFINITIONS: &[&str] = &[
    r"fact = \n. if (iszero n) 1 (mul n (fact (pred n)))",
    r"fib = \n. if (lt n 2) n (add (fib (pred n)) (fib (sub n 2)))",
    r"rev = \l. foldr (\x r. foldr cons (cons x nil) r) nil l",
];

const WORKLOADS: &[Workload] = &[
    Workload {
        name: "add 20 30",
        source: "add 20 30",
        reference: true,
        plain: true,
    },
    Workload {
        name: "mul 12 12",
        source: "mul 12 12",
        reference: true,
        plain: true,
    },
    Workload {
        name: "pow 3 5",
        source: "pow 3 5",
        reference: true,
        plain: true,
    },
    Workload {
        name: "sub 20 10",
        source: "sub 20 10",
        reference: true,
        plain: true,
    },
    Workload {
        name: "sub 50 20",
        source: "sub 50 20",
        reference: false,
        plain: true,
    },
    Workload {
        name: "fact 3",
        source: "fact 3",
        reference: true,
        plain: true,
    },
    Workload {
        name: "fact 6",
        source: "fact 6",
        reference: false,
        plain: true,
    },
    Workload {
        name: "fact 9",
        source: "fact 9",
        reference: false,
        plain: false,
    },
    Workload {
        name: "fib 6",
        source: "fib 6",
        reference: true,
        plain: true,
    },
    Workload {
        name: "fib 12",
        source: "fib 12",
        reference: false,
        plain: true,
    },
    Workload {
        name: "fib 20",
        source: "fib 20",
        reference: false,
        plain: false,
    },
    Workload {
        name: "sum (range 0 5)",
        source: "sum (range 0 5)",
        reference: true,
        plain: true,
    },
    Workload {
        name: "sum (range 0 100)",
        source: "sum (range 0 100)",
        reference: false,
        plain: true,
    },
    Workload {
        name: "rev of 3 symbols",
        source: "rev (cons a (cons b (cons c nil)))",
        reference: true,
        plain: true,
    },
    Workload {
        name: "rev of 8 symbols",
        source: "rev (cons a (cons b (cons c (cons d (cons e (cons f (cons g (cons h nil))))))))",
        reference: false,
        plain: true,
    },
    Workload {
        name: "2 2 2 (pure beta)",
        source: "2 2 2",
        reference: true,
        plain: true,
    },
    Workload {
        name: "2 2 2 2 (pure beta)",
        source: "2 2 2 2",
        reference: false,
        plain: true,
    },
];

const MAX_STEPS: usize = 50_000_000;

struct Engine {
    name: &'static str,
    config: Option<EvalConfig>,
}

const ENGINES: [Engine; 5] = [
    Engine {
        name: "reference",
        config: None,
    },
    Engine {
        name: "new, plain",
        config: Some(EvalConfig::plain(MAX_STEPS)),
    },
    Engine {
        name: "+sharing",
        config: Some(EvalConfig {
            jets: false,
            sharing: true,
            ..EvalConfig::plain(MAX_STEPS)
        }),
    },
    Engine {
        name: "+jets",
        config: Some(EvalConfig {
            jets: true,
            sharing: false,
            ..EvalConfig::plain(MAX_STEPS)
        }),
    },
    Engine {
        name: "+jets+sharing",
        config: Some(EvalConfig {
            jets: true,
            sharing: true,
            ..EvalConfig::plain(MAX_STEPS)
        }),
    },
];

struct Measurement {
    time: Duration,
    steps: usize,
    jets: usize,
    result: Expr,
}

fn run_once(expr: &Expr, engine: &Engine) -> (Expr, usize, usize) {
    engine.config.map_or_else(
        || {
            let (result, steps) = reference::evaluate_counting(expr, MAX_STEPS)
                .unwrap_or_else(|e| panic!("reference failed: {e}"));
            (result, steps, 0)
        },
        |config| {
            let (result, stats) = evaluate_with(expr, &config)
                .unwrap_or_else(|e| panic!("{} failed: {e}", engine.name));
            (result, stats.beta_steps, stats.jet_hits)
        },
    )
}

/// Median of repeated runs, repeating until ~0.5 s or 51 runs.
fn measure(expr: &Expr, engine: &Engine) -> Measurement {
    let (result, steps, jets) = run_once(expr, engine);
    let mut times = Vec::new();
    let budget = Duration::from_millis(500);
    let started = Instant::now();
    while times.len() < 51 && (times.len() < 3 || started.elapsed() < budget) {
        let t = Instant::now();
        black_box(run_once(black_box(expr), engine));
        times.push(t.elapsed());
        if times.len() == 1 && times[0] > Duration::from_secs(2) {
            break;
        }
    }
    times.sort();
    Measurement {
        time: times[times.len() / 2],
        steps,
        jets,
        result,
    }
}

fn format_time(d: Duration) -> String {
    let us = d.as_secs_f64() * 1e6;
    if us < 1e3 {
        format!("{us:.1} µs")
    } else if us < 1e6 {
        format!("{:.2} ms", us / 1e3)
    } else {
        format!("{:.2} s", us / 1e6)
    }
}

fn main() {
    let filter: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| !a.starts_with('-'))
        .collect();
    let worker = std::thread::Builder::new()
        .stack_size(1 << 30)
        .spawn(move || bench(&filter))
        .unwrap_or_else(|e| panic!("cannot spawn: {e}"));
    worker
        .join()
        .unwrap_or_else(|_| panic!("benchmark thread panicked"));
}

fn bench(filter: &[String]) {
    let mut session = Session::new();
    for def in DEFINITIONS {
        session
            .execute(def)
            .unwrap_or_else(|e| panic!("{def}: {e}"));
    }
    // Build the jet table outside the measurements.
    let warm = session.resolve("I").unwrap_or_else(|e| panic!("{e}"));
    let _ = evaluate_with(&warm, &EvalConfig::default());

    let header: Vec<&str> = ENGINES.iter().map(|e| e.name).collect();
    println!(
        "| workload | result | {} | best vs reference | best vs plain |",
        header.join(" | ")
    );
    println!("|---|---|{}---|---|", "---|".repeat(ENGINES.len()));
    for workload in WORKLOADS {
        if !filter.is_empty() && !filter.iter().any(|f| workload.name.contains(f.as_str())) {
            continue;
        }
        let expr = session
            .resolve(workload.source)
            .unwrap_or_else(|e| panic!("{}: {e}", workload.source));
        let mut cells = Vec::new();
        let mut expected: Option<Expr> = None;
        let mut times: Vec<Option<Duration>> = Vec::new();
        for engine in &ENGINES {
            let skip = engine.config.map_or(!workload.reference, |config| {
                !config.jets && !workload.plain
            });
            if skip {
                cells.push("—".to_owned());
                times.push(None);
                continue;
            }
            let m = measure(&expr, engine);
            if let Some(expected) = &expected {
                assert_eq!(
                    &m.result, expected,
                    "{} disagrees on {}",
                    engine.name, workload.name
                );
            } else {
                expected = Some(m.result.clone());
            }
            times.push(Some(m.time));
            let jets = if m.jets > 0 {
                format!(" + {} jets", m.jets)
            } else {
                String::new()
            };
            cells.push(format!("{} ({} β{jets})", format_time(m.time), m.steps));
        }
        let result = expected.map_or_else(String::new, |e| {
            let text = e.to_string();
            if text.len() > 16 {
                format!(
                    "{}…",
                    &text[..text.char_indices().nth(15).map_or(text.len(), |(i, _)| i)]
                )
            } else {
                text
            }
        });
        let best = times.iter().flatten().min().copied().unwrap_or_default();
        let ratio = |base: Option<Duration>| {
            base.map_or_else(
                || "—".to_owned(),
                |b| format!("{:.1}×", b.as_secs_f64() / best.as_secs_f64()),
            )
        };
        println!(
            "| {} | `{result}` | {} | {} | {} |",
            workload.name,
            cells.join(" | "),
            ratio(times[0]),
            ratio(times[1]),
        );
    }
}
