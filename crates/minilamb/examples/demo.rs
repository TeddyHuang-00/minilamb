//! Library tour: parsing, printing, evaluation and the interpreter session.

use minilamb::{EvalConfig, Reply, Session, evaluate, evaluate_with, parse};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // One syntax for input and output: printed terms parse back.
    let s = parse(r"\x y z. x z (y z)")?;
    println!("S combinator: {s}");
    println!("as De Bruijn: {s:?}");

    // Numerals are Church numerals.
    let two = parse(r"\f x. f (f x)")?;
    println!("\\f x. f (f x) prints as {two}");

    // Normal-order evaluation.
    let expr = parse(r"(\x y. x) a ((\x. x x) (\x. x x))")?;
    println!("K a omega => {}", evaluate(&expr, 1_000)?);

    // Jets: a hand-written multiplication is recognised structurally.
    let expr = parse(r"(\m n f. m (n f)) 30 40")?;
    for jets in [false, true] {
        let config = EvalConfig {
            jets,
            ..EvalConfig::default()
        };
        let (result, stats) = evaluate_with(&expr, &config)?;
        println!(
            "30 * 40 = {result} with jets {}: {} beta steps, {} jet hits",
            if jets { "on" } else { "off" },
            stats.beta_steps,
            stats.jet_hits
        );
    }

    // The interpreter: definitions, recursion by self-reference, prelude.
    let mut session = Session::new();
    session.execute(r"fact = \n. if (iszero n) 1 (mul n (fact (pred n)))")?;
    if let Reply::Output(text) = session.execute("fact 12")? {
        println!("fact 12 = {text}");
    }
    Ok(())
}
