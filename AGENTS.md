# Agent & Contributor Engineering Guide

This repository contains `diam-ui`, a zero-dependency, GPU-accelerated cross-platform Rust UI framework targeting Windows, Linux, macOS, Android, and WebAssembly. Every contributor and automated coding agent working in this workspace must follow the invariants below without exception.

## 1. Repository Layout & Crate Boundaries

```text
crates/
  diam-ui/           # Public umbrella facade, `App` lifecycle & event loop, `prelude` (`#![forbid(unsafe_code)]`)
  diam-ui-core/      # #![no_std] + alloc generational Arena, DirtyFlags, FrameArena, hit-test, 32x32 tile hasher, SensitiveBuffer
  diam-ui-reactive/  # #![no_std] + alloc Signal<T>, Memo<T>, Effect, topological flush, Context, ForEach/Show (`#![forbid(unsafe_code)]`)
  diam-ui-motion/    # #![no_std] + alloc analytical springs, Fluent 2 Bezier tweens, SoA MotionEngine, gesture inertia (isolated SIMD)
  diam-ui-layout/    # #![no_std] + alloc 2-pass measure/arrange solver, measure cache, LayoutSolver trait (isolated SIMD)
  diam-ui-text/      # #![no_std] + alloc zero-copy TTF/OTF parser, LRU R8 atlas, GlyphRun cache, 24B GlyphInstance (`#![forbid(unsafe_code)]`)
  diam-ui-fluent/    # Headless primitives + WinUI 3 / Fluent 2 & Liquid Glass controls, FluentTheme (`#![forbid(unsafe_code)]`)
  diam-ui-hal/       # Isolated extern "C" OS FFI: Win32/DWM, Wayland/X11, Cocoa, Android NDK, WASM JS glue, IME & A11y bridges
  diam-ui-gpu/       # RenderBackend, HardwareTier probe, frame-time governor, Vulkan 1.4/1.1, Metal 4/3, WebGPU/WebGL2, split SDF pipelines
  diam-ui-sw/        # Deterministic SIMD CPU rasterizer implementing RenderBackend for CI golden tests & GPU-less fallback
  diam-shader-pack/  # Offline dev-only CLI compiling/packaging verified `.duishader` bundles (`std` only)
```

Cross-crate architectural invariants:
- **Zero Third-Party Runtime Dependencies:** `[dependencies]` in runtime crates are strictly limited to workspace `diam-ui-*` crates. Never pull `winit`, `wgpu`, `naga`, `cosmic-text`, `harfbuzz`, `skia`, `taffy`, `accesskit`, `tokio`, `serde`, or C/C++ codec/UI libraries.
- **Zero Runtime Shader Compilation:** Never bundle `shaderc`, `glslang`, or `naga` at runtime. Compile shaders offline into SHA-256-verified `.duishader` bundles embedded via `include_bytes!`.
- **`#![no_std]` Core & Zero-Allocation Steady State:** `diam-ui-core`, `diam-ui-reactive`, `diam-ui-motion`, `diam-ui-layout`, `diam-ui-text`, and `diam-ui-sw` must compile cleanly under `--no-default-features` / `no-std`. Use `FrameArena` bump allocations, generational arenas, and SoA pools so steady-state rendered frames perform `0` heap allocations.
- **Adaptive Hardware Tiering:** Maintain the 4-tier architecture (`DiscreteUltra`, `ModernUMA`, `PotatoIGPU`, `SoftwareSW`), 32×32 spatial dirty-tile hashing, front-to-back Early-Z occlusion culling, frozen backdrop caching, and hollow-rim Liquid Glass meshing.

## 2. Toolchain & Licensing

- **Toolchain Pin:** The workspace requires Rust Edition 2024 pinned to `1.103.0-nightly` (`channel = "1.103.0-nightly"` in [`rust-toolchain.toml`](rust-toolchain.toml) with components `rust-src`, `rustfmt`, `clippy`, and `miri`). Targets: `x86_64-pc-windows-msvc`, `aarch64-pc-windows-msvc`, `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, `aarch64-apple-darwin`, `aarch64-linux-android`, and `wasm32-unknown-unknown`. Toolchain minor bumps require an explicit PR passing all CI, Miri, and benchmark gates.
- **Nightly Capabilities:** `-Z build-std=core,alloc,std`, `core::simd` (`portable_simd`), `trim-paths = "object"`, `#[optimize(speed)]` / `#[optimize(size)]`, and `-Z build-std-features=panic_immediate_abort` for `release-wasm`.
- **License:** Dual-licensed under `AGPL-3.0-only OR LicenseRef-DiamTek-Commercial` (see [`LICENSE`](LICENSE), [`DIAMTEK-COMMERCIAL.txt`](DIAMTEK-COMMERCIAL.txt), and [`docs/CLA.md`](docs/CLA.md)). Never reintroduce unauthorized license files or SPDX identifiers. External contributions require a signed CLA. Every source file (`.rs`, `.h`, `.py`, `.yml`) must start with the `Copyright (C) 2026 DiamTek / Alexéy Shishkin` and license notice header (`//` for C-style files, `#` for `#`-commented files).

## 3. Security, `unsafe`, and Panic Discipline

- **No `unsafe` in Logic, Parsers, Reactive, Text, Controls, or Facade:** `#![forbid(unsafe_code)]` must remain intact on `diam-ui`, `diam-ui-reactive`, `diam-ui-text`, `diam-ui-fluent`, and all safe modules of `diam-ui-core`.
- **Isolated `unsafe` Only:** `unsafe` is permitted solely inside `diam-ui-core::sensitive` (`SensitiveBuffer::zeroize`), OS/GPU FFI boundaries (`diam-ui-hal`, `diam-ui-gpu`), and runtime-detected SIMD kernels (`diam-ui-motion`, `diam-ui-layout`, `diam-ui-sw`). Every `unsafe` block must carry an explicit `// SAFETY:` comment proving the upheld invariant.
- **Zero Panics on Untrusted Inputs:** Root `Cargo.toml` configures `[workspace.lints]` inherited by all member crates (`[lints] workspace = true`), denying `clippy::pedantic`, `clippy::unwrap_used`, `clippy::expect_used`, `clippy::indexing_slicing`, `clippy::panic`, and `unused_must_use`, and warning on `missing_docs`. Use `.get()`, `.get_mut()`, checked arithmetic (`checked_*` / `saturating_*`), and typed `DiamUiError` returns (`DUI-E001`–`DUI-E999`).
- **Volatile Scrubbing:** `PasswordBox` and `SensitiveBuffer` must scrub bytes via `core::ptr::write_volatile` + `compiler_fence(Ordering::SeqCst)` on `Drop`, `clear()`, and growth reallocation, redact `Debug` output as `"[REDACTED]"`, and block A11y value queries (`is_password = true`).
- **Input Bounds & Fail-Closed Defaults:** Cap arena nodes (`1,048,576`), `FrameArena` (`8 MiB`), glyph atlas (`16 MiB`), clipboard paste (`4 MiB`), glyph contour points (`8,192`), `.duitheme` depth/size (`16` / `512 KiB`), and reactive flush passes (`64`). Verify `.duishader` SHA-256 before GPU upload; fail closed on invalid explicit config overrides.

## 4. Formatting & EOF Rule (Mandatory)

- **Zero Trailing Newlines or Blank Lines at EOF:** Every tracked file in this repository (`git ls-files`, including `.rs`, `.md`, `.toml`, `.yml`, `.c`, `.h`, `.gitignore`, `Cargo.lock`, and `LICENSE`) must end directly on the final non-empty character with **no trailing newline (`\n` or `\r\n`) or blank lines at EOF**, and **zero trailing whitespace** on any line.
- Run `cargo fmt --all` when reformatting Rust code, then strip the final trailing `\n` byte added by `rustfmt` from every `.rs` file before verification and staging.

## 5. Git, Copy, and Release Discipline (Mandatory)

- **NEVER run `git commit`, `git tag`, `git push`, live `cargo publish`, or `cargo release --execute`.** All commits and release tags require manual SSH-key signing by the maintainer (`release.toml` enforces `sign-commit = true` and `sign-tag = true`).
- When finishing a task, verify every check passes and stage only the specific files created or modified (`git add <file>`).
- Keep comments, docstrings, READMEs, CLI text, and error strings strictly release-ready and timeless: never write `MVP`, `Phase 1`, `WIP`, `TODO`, `FIXME`, internal milestone labels, or placeholder comments.

## 6. Verification Checklist

Every change must pass all of the following commands cleanly before staging:

```powershell
rustc --version
python -c "import pathlib, subprocess, sys; bin_ext = {'.png', '.jpg', '.jpeg', '.webp', '.avif', '.gif', '.ico', '.pdf', '.wasm', '.dll', '.so', '.dylib', '.exe', '.bin', '.duishader'}; files = [f for f in subprocess.check_output(['git', 'ls-files'], text=True, encoding='utf-8').splitlines() if pathlib.Path(f).exists() and pathlib.Path(f).suffix.lower() not in bin_ext]; bad = [f for f in files if (not (d := pathlib.Path(f).read_text(encoding='utf-8')) or d.endswith(('\n', '\r')) or any(l.endswith((' ', '\t')) for l in d.splitlines()) or (f.endswith('.rs') and d.replace('\r\n', '\n') != subprocess.check_output(['rustfmt', '--edition', '2024'], input=d, text=True, encoding='utf-8').replace('\r\n', '\n').rstrip('\r\n')))]; sys.exit(print('\n'.join(bad)) or 1) if bad else print(f'OK: {len(files)} files')"
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --release
cargo check -p diam-ui-core --no-default-features
cargo check -p diam-ui-reactive --no-default-features
cargo check -p diam-ui-motion --no-default-features
cargo check -p diam-ui-layout --no-default-features
cargo check -p diam-ui-text --no-default-features
cargo tree -p diam-ui --edges normal
$env:RUSTDOCFLAGS = "-D warnings"; cargo doc --workspace --no-deps
```