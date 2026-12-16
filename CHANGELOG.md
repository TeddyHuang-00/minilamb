# Changelog

All notable changes to this project will be documented in this file.

## [0.2.0] - 2026-12-16

### Features

- Add basic expression implementation
- Add beta reduction engine
- Add parser and example
- Add macros for easy creation of Abs and App
- Add free variable normalization in simplification pass
- Add `FreeVar` and rename `Var` to `BoundVar` for better clarity
- Add replace function for free variable replacing
- [**breaking**] Renovate inference engine; REPL; single syntax
- *(minilamb)* Add WASM limits, formatting options, AST/session APIs, and trace stepper
- *(typst)* Add minilamb-typst WASM plugin and Typst package
- *(web)* Add minilamb-web WASM bindings and npm package

### Bug Fixes

- Update the indices to be 1-based.
- Add more explanations for the test and function logic
- Allow free variable in parser
- Fix shift level cutoff in reduction
- Fix `Vec<Box<..>>` to `Vec<..>` in `Expr::App`
- Simplify will also convert free variable to correct named free variable

### Performance

- Compress consecutive abstractions
- Compress consecutive application

### Refactor

- Use thiserror for error handling
- Remove helper impl for Expr
- Organize functions and improve code structure
- [**breaking**] Convert repository to a virtual Cargo workspace
- Keep minilamb CLI binary inside minilamb crate

### Documentation

- Replace outdated WASM design doc
- Update README and simplify crates release workflow

### Testing

- Add complicated unit test for shift and substitute
- Add integration test

### Miscellaneous Tasks

- Init project
- Fix the comment style
- Update documentation and bump version
- Update demo
- Add WASM verification and tag-triggered release workflows

