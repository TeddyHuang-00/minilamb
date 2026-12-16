import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const targetPath =
  process.env.MINILAMB_WEB_MODULE ??
  path.resolve(import.meta.dirname, "../dist/index.js");
const lamb = await import(pathToFileURL(targetPath).href);

if (typeof lamb.initSync === "function") {
  const wasmPath =
    process.env.MINILAMB_WASM_PATH ??
    path.resolve(import.meta.dirname, "../pkg/minilamb_web_bg.wasm");
  lamb.initSync({ module: fs.readFileSync(wasmPath) });
}

// 1. Stateless evaluate
const evalRes = lamb.evaluate("(\\x y. x) a b", { includeAst: true });
assert.equal(evalRes.output, "a");
assert.deepEqual(evalRes.aliases, []);
assert.equal(evalRes.ast.kind, "free");
assert.equal(evalRes.stats.betaSteps, 2);
assert.ok(evalRes.stats.elapsedMs >= 0);

// 2. Unicode + DeBruijn + numeral expansion
assert.equal(lamb.evaluate("\\x. x", { notation: "unicode" }).output, "λa. a");
assert.equal(lamb.evaluate("\\x y. x", { notation: "debruijn" }).output, "λλ. 2");
assert.equal(lamb.evaluate("2", { numerals: false }).output, "\\a b. a (a b)");

// 3. Stateless trace (Named + Canonical) with UTF-16 redex slicing
const namedTrace = lamb.trace("(λx y. x) (f z) b", {
  mode: "named",
  notation: "unicode",
  highlightRedex: true,
});
assert.equal(namedTrace.completed, true);
assert.equal(namedTrace.steps.length, 3);
const s0 = namedTrace.steps[0];
assert.equal(
  s0.output.slice(s0.nextRedex.redex[0], s0.nextRedex.redex[1]),
  "(λx y. x) (f z)",
);
assert.equal(
  s0.output.slice(s0.nextRedex.lambda[0], s0.nextRedex.lambda[1]),
  "(λx y. x)",
);
assert.equal(
  s0.output.slice(s0.nextRedex.arg[0], s0.nextRedex.arg[1]),
  "(f z)",
);

const canonTrace = lamb.trace("(\\x y. x) a b", { mode: "canonical" });
assert.equal(canonTrace.steps[0].output, "(\\c d. c) a b");
assert.equal(canonTrace.steps[2].output, "a");

// 4. Parse, prelude, and incomplete check
const parsed = lamb.parse("λx. x");
assert.equal(parsed.formatted, "\\a. a");
assert.equal(parsed.ast.kind, "abs");
assert.ok(lamb.prelude().length > 40);
assert.equal(lamb.isIncomplete("(f (x)"), true);
assert.equal(lamb.isIncomplete("(f (x))"), false);

// 5. Session and 64-bit numeral precision
const session = new lamb.Session();
assert.equal(
  session.define("fact", "\\n. if (iszero n) 1 (mul n (fact (pred n)))")
    .recursive,
  true,
);
const fact20 = session.eval("fact 20");
assert.equal(fact20.output, "2432902008176640000");
assert.equal(fact20.numeral, "2432902008176640000");

const eqRes = session.eval("eq 3 3");
assert.deepEqual(eqRes.aliases, ["K", "const", "true"]);

const scriptItems = session.executeScript("sq = \\n. mul n n\nsq 12\n");
assert.equal(scriptItems.length, 2);
assert.equal(scriptItems[0].result.kind, "defined");
assert.equal(scriptItems[1].result.kind, "evaluated");
assert.equal(scriptItems[1].result.output, "144");

const exported = session.exportDefinitions();
const session2 = new lamb.Session();
session2.executeScript(exported);
assert.equal(session2.eval("sq 7").output, "49");
assert.equal(session2.eval("fact 5").output, "120");
session2.free();

// 6. Stepper
const stepper = session.createStepper("(\\x. add x 1) 2", { mode: "named" });
assert.equal(stepper.mode, "named");
assert.equal(stepper.isDone, false);
assert.equal(
  stepper.current().output,
  "(\\x. (\\m n f x. m f (n f x)) x 1) 2",
);
const remaining = stepper.stepMany(100);
assert.equal(stepper.isDone, true);
assert.equal(remaining[remaining.length - 1].output, "3");
stepper.free();

// 7. Structured errors
assert.throws(
  () => lamb.evaluate("a\n  )"),
  (err) =>
    err instanceof Error &&
    err.kind === "parse" &&
    err.line === 2 &&
    err.column === 3,
);
assert.throws(
  () => lamb.evaluate("(\\x. x x) (\\x. x x)", { maxSteps: 25 }),
  (err) => err instanceof Error && err.kind === "eval" && err.maxSteps === 25,
);
assert.throws(
  () => lamb.evaluate("2 2 2 2"),
  (err) => err instanceof Error && err.kind === "eval" && err.maxDepth === 256,
);

session.free();
console.log("ALL WEB WASM INTEGRATION ASSERTIONS PASSED");
