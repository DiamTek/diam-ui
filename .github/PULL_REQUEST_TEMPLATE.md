## Summary
Describe the change clearly and link any relevant issue or spec section.

## Checklist
- [ ] Zero third-party runtime dependencies added (`cargo tree --edges normal`).
- [ ] Every new/modified `.rs` and `.js` file starts with the `// diam-ui` AGPLv3 copyright header.
- [ ] All files use UTF-8 without BOM, `LF` line endings, no trailing whitespace, and **no trailing newline at EOF**.
- [ ] `cargo +nightly miri test -p diam-ui-core` passes.
- [ ] `cargo test --workspace` and `cargo clippy --workspace --all-targets -- -D warnings` pass.
- [ ] `cargo check --target wasm32-unknown-unknown -p diam-ui` passes.
- [ ] Contributor License Agreement ([`CLA.md`](../CLA.md)) signed / acknowledged.