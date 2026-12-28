# Getting Started

This guide covers building `diam-ui`, running the bundled showcase and benchmark examples, and creating your first application with `diam_ui::prelude::*`.

## Prerequisites

- **Rust nightly toolchain** pinned by `rust-toolchain.toml` (`1.103.0-nightly`, Edition 2024) with `rust-src`, `rustfmt`, `clippy`, and `miri` components.
- **Zero third-party runtime dependencies:** `[dependencies]` and `[dev-dependencies]` across all 11 workspace crates reference only internal `diam-ui-*` crates.

Verify your toolchain:

```powershell
rustc --version
cargo --version
```

## Building the Workspace

```powershell
cargo build --workspace
```

For `#![no_std]` verification of core crates:

```powershell
cargo check -p diam-ui-core --no-default-features
cargo check -p diam-ui-reactive --no-default-features
cargo check -p diam-ui-motion --no-default-features
cargo check -p diam-ui-layout --no-default-features
cargo check -p diam-ui-text --no-default-features
```

## Running the Examples

Run the interactive WinUI 3 Fluent 2 + Liquid Glass desktop showcase:

```powershell
cargo run -p diam-ui --example fluent_showcase
```

Run in headless software mode (useful for CI and GPU-less environments):

```powershell
cargo run -p diam-ui --example fluent_showcase -- --headless
```

Run the benchmark suite:

```powershell
cargo run --release -p diam-ui --example diam_ui_bench
```

## Hello Fluent + Liquid Glass

Add `diam-ui` to your project and import `diam_ui::prelude::*`:

```rust
use diam_ui::prelude::*;

fn main() -> Result<(), DiamUiError> {
    let config = AppConfig::default();
    let app = App::new(config);
    let report = app.doctor_report();
    assert!(!report.backend.is_empty());
    Ok(())
}
```

`diam_ui::prelude` re-exports:

- `App`, `AppConfig`, `DoctorReport`, `EmbeddedFrameInput`, `EmbeddedFrameOutput`
- `DiamUiError`
- `Color`, `Constraints`, `Point`, `Rect`, `Size`
- `FluentTheme`, `SurfaceMaterial`, `ThemeMode`
- `HardwareTier`
- `BackdropMode`, `PowerState`

## Configuration Precedence

Explicit overrides follow strict highest-to-lowest precedence:

1. **Builder API** (`AppConfig` fields / builder methods)
2. **CLI flags** (e.g. `--headless`, backend/tier overrides)
3. **Environment variables** (`DIAM_UI_*`)
4. **Compiled defaults**

### Fail-Closed Validation (`DUI-E102`)

If an explicit configuration override is invalid or unrecognized, `diam-ui` fails closed by returning `DiamUiError::InvalidConfig` (`DUI-E102`) rather than silently falling back to an unintended default.

## Next Steps

- Read [Architecture](ARCHITECTURE.md) to understand the crate layout and frame pipeline.
- Read [Materials and Shaders](materials-and-shaders.md) for Fluent 2, Liquid Glass, and `.duishader` packing.
- Read [Embedding and Diagnostics](embedding-and-diagnostics.md) to inspect `DoctorReport` and `FlightRecorder`.