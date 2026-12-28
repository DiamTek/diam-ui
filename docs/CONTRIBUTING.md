# Contributing to `diam-ui`

Thank you for contributing to `diam-ui`. Please read this guide together with [`AGENTS.md`](../AGENTS.md) and [`CLA.md`](CLA.md) before opening a pull request.

## Licensing & CLA
`diam-ui` is dual-licensed under `AGPL-3.0-only OR LicenseRef-DiamTek-Commercial` (see [`LICENSE`](../LICENSE) and [`DIAMTEK-COMMERCIAL.txt`](../DIAMTEK-COMMERCIAL.txt)). All external contributions require a signed Contributor License Agreement ([`CLA.md`](CLA.md)).

## Architectural Rules
- **Zero Third-Party Runtime Dependencies:** Workspace crates may only depend on internal `diam-ui-*` crates.
- **Standard AGPLv3 Header:** Every `.rs` and `.js` file must start with `// diam-ui` and the `Copyright (C) 2026 DiamTek / Alexéy Shishkin` AGPLv3 header.
- **Repository Hygiene:** UTF-8 without BOM, `LF` line endings, no trailing spaces, and **no trailing newline at EOF** on every file.

## Local Verification
```powershell
cargo +nightly miri test -p diam-ui-core
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo check --target wasm32-unknown-unknown -p diam-ui
cargo package --workspace --no-verify --allow-dirty
```