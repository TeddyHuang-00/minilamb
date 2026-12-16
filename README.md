# minilamb

A minimal lambda calculus library and interpreter in Rust.

- One syntax for input and output: `\x y. body`. Every printed result can be pasted back in.
- Normal-order evaluation that is much faster than naive substitution, with step limits.
- Pattern detection ("jets"): it recognises Church arithmetic wherever it appears and computes it natively.
- An interpreter with named definitions, recursion by self-reference, a prelude and `:commands`.
- No `unsafe`, no panics in library code, dependencies limited to `thiserror` and `anyhow`.

## Syntax

```text
\x y. body       function of x and y (the body extends as far right as possible)
f x y            application, left associative: (f x) y
(expr)           grouping
42               Church numeral: \f x. f (f (... x))
name = expr      definition (interpreter only)
-- text          comment
```

Names are `[A-Za-z_][A-Za-z0-9_']*`. A name not bound by a `\` is a free variable. In the interpreter it can also refer to a definition. Results print with generated binder names (`a`, `b`, ...) and numerals print as digits, so `\f x. f (f x)` prints as `2` and `\t f. f` prints as `0`.

## Interpreter

```console
$ cargo install minilamb
$ minilamb
minilamb 0.2.0 -- :help for syntax and commands
> fact = \n. if (iszero n) 1 (mul n (fact (pred n)))
> fact 20
2432902008176640000
> not true
0  -- false
> S K K
\a. a  -- I, id
> :stats on
stats: on
> sum (map (\n. mul n n) (range 1 11))
385
-- 901 beta steps, 41 jet hits, 100 shared, 139.8 µs
```

- `minilamb FILE...` runs scripts (see `examples/lc/`). `-e EXPR` evaluates one expression. `-i` stays interactive afterwards. Piped stdin is read as a script.
- Options: `--no-prelude`, `--no-jets`, `--no-sharing`, `--stats`, `--limit N`.
- Commands: `:env`, `:show NAME`, `:load FILE`, `:jets`, `:sharing`, `:stats`, `:limit`, `:help`, `:quit`.
- In a file, an indented line continues the previous statement. Unclosed parentheses also continue onto the next line, in files and in the REPL.
- A definition captures the current meaning of the names it uses, like a chain of `let`s. If it mentions its own name, it is compiled to `Y (\name. body)`.
- When a result is equal to a definition, the names of those definitions are appended as a comment.

The prelude (`crates/minilamb/src/prelude.lc`) defines combinators (`I K S B C W Y`), booleans, pairs, Church arithmetic (`succ pred add sub mul pow iszero leq lt eq gt geq min max div mod`) and lists (`nil cons head tail isnil foldr map filter length sum product range`).

## Library

```rust
use minilamb::{EvalConfig, Reply, Session, evaluate, evaluate_with, parse};

let expr = parse(r"(\x y. x) a b")?;
assert_eq!(evaluate(&expr, 1_000)?.to_string(), "a");

let (result, stats) = evaluate_with(&parse(r"(\m n f. m (n f)) 30 40")?, &EvalConfig::default())?;
assert_eq!(result.to_string(), "1200");
assert_eq!(stats.jet_hits, 1);

let mut session = Session::new();
session.execute(r"square = \n. mul n n")?;
assert_eq!(session.execute("square 12")?, Reply::Output("144".into()));
```

`Expr` (`BoundVar`, `FreeVar`, `Abs`, `App`) and the `abs!`/`app!` macros are unchanged. `minilamb::reference` keeps the original single-step evaluator (`reduce_once`, `shift`, `substitute`, `replace`, `simplify`) for tracing and as a test oracle.

## How evaluation is optimized

There are three independent layers. Each one can be turned off, and each has been measured (see [Benchmarks](#benchmarks)).

1. **Engine** (always on). The original evaluator clones the whole term on every β-step and searches for the next redex from the root. The new evaluator produces the same leftmost-outermost reduction sequence; the randomized tests check that the β-step counts match exactly. It works differently:
   - Terms are `Rc`-shared. Each node caches the highest free De Bruijn index, so substituting a closed argument or skipping an untouched subtree costs O(1). Substitution and shifting are fused into one pass.
   - The head of a spine is reduced in a loop. Only after that are the body and the arguments normalized, each once.
   - Church numerals are stored compactly as `Num(n)`.
2. **Sharing** (`EvalConfig::sharing`). Normal order copies unevaluated arguments, so a list thunk `l` is rebuilt separately for each of `isnil l`, `head l` and `tail l`. The evaluator memoizes the weak head normal form of shared closed applications, and the normal form of closed terms. This is call-by-need restricted to closed thunks. Normal order would do exactly these reductions at that moment anyway, so results and termination are unchanged.
3. **Jets** (`EvalConfig::jets`). With De Bruijn indices, alpha-equivalent terms are structurally equal. Every node carries a structural hash, so recognising `\m n f x. m f (n f x)` under any variable names costs a 64-bit bloom-filter check, then a hash comparison, then a structural comparison. The pattern table holds the prelude's `succ pred add sub mul pow iszero leq lt eq div mod`, common alternative encodings, and the β-normal forms of all of them. When a recognised combinator is applied to arguments that normalize to numerals, the whole application is replaced by the result in one step.

### Trade-offs

- **Jets evaluate arguments eagerly.** To find out whether an argument is a numeral, the evaluator normalizes it. In a contrived term where an "arithmetic" combinator discards a divergent argument (for example `add (\f x. f) omega`), the attempt runs until the step limit even though plain normal order would terminate. `pow = \b e. e b` is deliberately not a pattern, because that term is also the generic "apply" combinator, and treating it as arithmetic would force evaluation in ordinary code. The prelude defines `pow` as `\m n. n (mul m) 1` instead. `mul` is structurally the same term as `B`/`compose`, so applying `compose` to two numerals multiplies them, which is correct.
- **Numerals and booleans overlap.** `false`, `0` and `nil`'s components are the same term. Results print as numerals, and the alias comment shows other names.
- **`Expr` has no numeral variant.** Converting a result to `Expr` expands numerals, so it fails above 1,000,000. The interpreter prints directly from the internal representation and has no such limit.
- **Deep terms need a deep stack.** Normalization recurses. The binary runs on a 1 GiB stack; library users who evaluate very deep terms should do the same.

## Benchmarks

`cargo bench` evaluates each workload in five configurations and checks that all of them return the same normal form. Times are medians, with β-steps and jet hits in parentheses. "reference" is the original evaluator. It is skipped (—) where it would take minutes, and jet-less configurations are skipped where the unary result is out of reach.

| workload | result | reference | new, plain | +sharing | +jets | +jets+sharing | best vs reference | best vs plain |
|---|---|---|---|---|---|---|---|---|
| add 20 30 | `50` | 87.3 µs (6 β) | 12.6 µs (6 β) | 12.6 µs (6 β) | 8.2 µs (0 β + 1 jets) | 8.6 µs (0 β + 1 jets) | 10.6× | 1.5× |
| mul 12 12 | `144` | 6.06 ms (27 β) | 46.7 µs (27 β) | 47.0 µs (27 β) | 15.8 µs (0 β + 1 jets) | 16.2 µs (0 β + 1 jets) | 382.9× | 3.0× |
| pow 3 5 | `243` | 675.33 ms (1093 β) | 93.4 µs (1093 β) | 78.7 µs (857 β) | 24.7 µs (0 β + 1 jets) | 24.5 µs (0 β + 1 jets) | 27570.3× | 3.8× |
| sub 20 10 | `10` | 71.41 ms (364 β) | 6.41 ms (364 β) | 6.41 ms (364 β) | 3.5 µs (0 β + 1 jets) | 3.5 µs (0 β + 1 jets) | 20133.0× | 1807.4× |
| sub 50 20 | `30` | — | 288.13 ms (1724 β) | 205.73 ms (1724 β) | 8.9 µs (0 β + 1 jets) | 10.5 µs (0 β + 1 jets) | — | 32385.3× |
| fact 3 | `6` | 130.18 ms (694 β) | 176.6 µs (694 β) | 136.6 µs (282 β) | 13.7 µs (33 β + 16 jets) | 13.5 µs (33 β + 10 jets) | 9632.6× | 13.1× |
| fact 6 | `720` | — | 630.65 ms (218878 β) | 643.70 ms (73418 β) | 91.7 µs (57 β + 49 jets) | 133.5 µs (57 β + 19 jets) | — | 6878.0× |
| fact 9 | `362880` | — | — | — | 297.57 ms (81 β + 100 jets) | 334.81 ms (81 β + 28 jets) | — | — |
| fib 6 | `8` | 867.47 ms (3408 β) | 3.00 ms (3408 β) | 2.79 ms (3088 β) | 88.2 µs (201 β + 163 jets) | 71.0 µs (163 β + 61 jets) | 12215.6× | 42.2× |
| fib 12 | `144` | — | 612.33 ms (160902 β) | 665.50 ms (146360 β) | 1.95 ms (3721 β + 5957 jets) | 908.8 µs (2815 β + 1161 jets) | — | 673.7× |
| fib 20 | `6765` | — | — | — | 138.64 ms (175129 β + 469946 jets) | 64.31 ms (131387 β + 54726 jets) | — | — |
| sum (range 0 5) | `10` | 424.52 ms (2815 β) | 173.1 µs (2815 β) | 69.0 µs (675 β) | 109.7 µs (892 β + 106 jets) | 43.2 µs (262 β + 16 jets) | 9824.4× | 4.0× |
| sum (range 0 100) | `4950` | — | 1.71 s (23886290 β) | 38.22 ms (425990 β) | 94.61 ms (245327 β + 353601 jets) | 1.31 ms (4727 β + 301 jets) | — | 1303.4× |
| rev of 3 symbols | `\d. d 0 (\e. e …` | 769.52 ms (1805 β) | 92.0 µs (1805 β) | 34.1 µs (319 β) | 133.4 µs (1805 β) | 54.6 µs (319 β) | 22597.7× | 2.7× |
| rev of 8 symbols | `\i. i 0 (\j. j …` | — | 56.25 ms (1372046 β) | 122.6 µs (1574 β) | 93.40 ms (1372046 β) | 265.5 µs (1574 β) | — | 458.8× |
| 2 2 2 (pure beta) | `16` | 229.3 µs (42 β) | 5.8 µs (42 β) | 7.2 µs (38 β) | 6.1 µs (42 β) | 7.2 µs (38 β) | 39.4× | 1.0× |
| 2 2 2 2 (pure beta) | `65536` | — | 123.30 ms (192756 β) | 89.49 ms (157551 β) | 138.37 ms (192756 β) | 114.32 ms (157551 β) | — | 1.4× |

Measured on x86-64 Linux, release build. For `fact 9`, almost all of the time goes into expanding 362880 into a unary `Expr`; the interpreter, which prints from the compact form, computes `fact 20` in about 0.2 ms.

Each layer pays off in a different place:

- **Engine alone:** 7× to 8000× over the reference, for exactly the same β-steps. The gap grows with term size, because the reference copies the term on every step.
- **Sharing:** helps where normal order duplicates work, i.e. data structures and recursion. `sum (range 0 100)` goes from 23.9M to 426k β-steps without jets.
- **Jets:** turn arithmetic from exponential or polynomial in the numeral values into constant cost: `sub 50 20` takes 9 µs instead of 288 ms. Combined with sharing, `fib 20` takes 64 ms; neither layer gets there alone.
- **No effect when there is nothing to detect:** `2 2 2 2` is pure β-reduction of numerals used as iterators, so jets have no effect there. The two combined layers can even add a little overhead on tiny inputs (`2 2 2`, `mul 12 12`).

## Development

```bash
cargo +nightly fmt   # rustfmt.toml uses nightly-only options
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace           # unit, integration, randomized equivalence, doc tests
cargo bench -p minilamb          # benchmark table above
```

## License

MIT or Apache-2.0, at your option.
