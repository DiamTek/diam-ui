# diam-ui

Zero-dependency, GPU-accelerated cross-platform Rust UI framework targeting Windows, Linux, macOS, Android, and WebAssembly (`v0.1.0`).

- **Zero third-party runtime dependencies** across all 11 workspace crates.
- **`#![no_std]` core crates** with zero steady-state heap allocations via `FrameArena`.
- **WinUI 3 Fluent 2 & Liquid Glass** materials with adaptive 4-tier GPU optimization (`HardwareTier`) and deterministic `diam-ui-sw` CPU fallback.
- **Offline SHA-256-verified shaders** via `diam-shader-pack` (`.duishader`).
- **Dual-licensed:** `AGPL-3.0-only OR LicenseRef-DiamTek-Commercial`.

## Quickstart

```powershell
# Run the Fluent 2 + Liquid Glass desktop showcase
cargo run -p diam-ui --example fluent_showcase

# Run headless (software rasterizer)
cargo run -p diam-ui --example fluent_showcase -- --headless

# Run benchmarks
cargo run --release -p diam-ui --example diam_ui_bench
```

See [docs/getting-started.md](docs/getting-started.md) for prerequisites, configuration precedence, and a starter walkthrough.

## Frame Pipeline

```mermaid
flowchart LR
    Input["Input Events"] --> Reactive["diam-ui-reactive"]
    Reactive --> Motion["diam-ui-motion"]
    Motion --> Layout["diam-ui-layout"]
    Layout --> Text["diam-ui-text"]
    Text --> Opt["SceneOptimizer & 32x32 TileGrid"]
    Opt --> Backend["Vulkan / Metal / WebGPU / diam-ui-sw"]
```

## Workspace Crates

| Crate | `no_std` | `unsafe` Policy | Description |
| :--- | :---: | :--- | :--- |
| [`diam-ui`](crates/diam-ui/README.md) | No | `#![forbid(unsafe_code)]` | Public umbrella facade, `App` lifecycle, `prelude`, `DoctorReport`, `FlightRecorder` |
| [`diam-ui-core`](crates/diam-ui-core/README.md) | Yes | Isolated (`sensitive`) | Generational arena, `FrameArena`, dirty-tile grid, geometry, `DiamUiError`, SHA-256 |
| [`diam-ui-reactive`](crates/diam-ui-reactive/README.md) | Yes | `#![forbid(unsafe_code)]` | Fine-grained `Signal<T>`, `Memo<T>`, `Effect`, 64-pass cycle breaker |
| [`diam-ui-motion`](crates/diam-ui-motion/README.md) | Yes | Isolated SIMD | Analytical springs, Fluent 2 Bézier tweens, SoA `MotionEngine` |
| [`diam-ui-layout`](crates/diam-ui-layout/README.md) | Yes | Isolated SIMD | Two-pass constraint layout (`StackPanel`, `Grid`, `DockPanel`, `Canvas`, `WrapPanel`) |
| [`diam-ui-text`](crates/diam-ui-text/README.md) | Yes | `#![forbid(unsafe_code)]` | Zero-copy TTF/OTF parser, `R8` glyph rasterizer, LRU guillotine atlas |
| [`diam-ui-fluent`](crates/diam-ui-fluent/README.md) | No | `#![forbid(unsafe_code)]` | WinUI 3 Fluent 2 & Liquid Glass controls, `FluentTheme` |
| [`diam-ui-gpu`](crates/diam-ui-gpu/README.md) | No | Isolated GPU FFI | `HardwareTier`, `FrameGovernor`, Vulkan 1.4/1.1, Metal 4/3, WebGPU/WebGL2 |
| [`diam-ui-hal`](crates/diam-ui-hal/README.md) | No | Isolated OS FFI | Win32/DWM, Wayland/X11, Cocoa, Android NDK, WASM bridge, A11y |
| [`diam-ui-sw`](crates/diam-ui-sw/README.md) | Yes | Isolated SIMD | Deterministic CPU software `RenderBackend` |
| [`diam-shader-pack`](crates/diam-shader-pack/README.md) | No (`std`) | Offline CLI | `.duishader` bundle packer and SHA-256 verifier |

## Documentation

Full documentation lives in [`docs/`](docs/README.md):

- [Getting Started](docs/getting-started.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Materials and Shaders](docs/materials-and-shaders.md)
- [Platforms and Backends](docs/platforms-and-backends.md)
- [Embedding and Diagnostics](docs/embedding-and-diagnostics.md)
- [Security and Licensing](docs/security-and-licensing.md)
- [Contributing](docs/CONTRIBUTING.md)
- [Security Policy](docs/SECURITY.md)
- [CLA](docs/CLA.md)
- [Changelog](docs/CHANGELOG.md)

## License

Dual-licensed under `AGPL-3.0-only OR LicenseRef-DiamTek-Commercial`. See [LICENSE](LICENSE), [DIAMTEK-COMMERCIAL.txt](DIAMTEK-COMMERCIAL.txt), and [docs/CLA.md](docs/CLA.md).