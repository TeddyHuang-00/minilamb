# minilamb (WebAssembly)

Minimal normal-order untyped lambda calculus evaluator, interpreter session, and step-by-step reducer compiled to WebAssembly (`minilamb_web_bg.wasm`).

## Usage

```ts
import init, { evaluate, trace, Session } from "minilamb";

await init();

// Stateless evaluation
const res = evaluate("(\\x y. x) a b");
console.log(res.output); // "a"

// Step-by-step beta reduction with UTF-16 redex highlights
const tr = trace("(λx y. x) (f z) b", { mode: "named", notation: "unicode" });
console.log(tr.steps);

// Stateful session with standard prelude
const session = new Session();
session.define("fact", "\\n. if (iszero n) 1 (mul n (fact (pred n)))");
console.log(session.eval("fact 20").output); // "2432902008176640000"
session.free();
```

## Subpath Exports

- `"minilamb"` — initializes WASM (`default`), exposes `Session`, `Stepper`, `evaluate`, `trace`, `parse`, `prelude`, `isIncomplete`, and `MinilambWorkerClient`.
- `"minilamb/wasm"` — raw `wasm-bindgen` entry module and `.wasm` asset.
- `"minilamb/worker"` / `"minilamb/worker-host"` — non-blocking, cancellable Web Worker client and worker host entrypoint.

## License

Dual-licensed under MIT or Apache-2.0 (`LICENSE-MIT`, `LICENSE-Apache`).
