# diam-ui Documentation

Welcome to the official documentation for `diam-ui` (`v0.1.0`), a zero-dependency, GPU-accelerated cross-platform Rust UI framework targeting Windows, Linux, macOS, Android, and WebAssembly.

## Contents

- [Getting Started](getting-started.md) — Prerequisites, building the workspace, running `fluent_showcase` and `diam_ui_bench`, configuration precedence, and a starter walkthrough.
- [Architecture](ARCHITECTURE.md) — End-to-end frame pipeline across all 11 workspace crates, dependency graph, and `#![forbid(unsafe_code)]` vs isolated FFI boundaries.
- [Materials and Shaders](materials-and-shaders.md) — WinUI 3 Fluent 2 and Liquid Glass material rules, `.duitheme` schema, and the offline `diam-shader-pack` pipeline.
- [Platforms and Backends](platforms-and-backends.md) — Platform matrix, `HardwareTier` classification, native windowing/GPU backends, WASM bridge, and accessibility bridges.
- [Embedding and Diagnostics](embedding-and-diagnostics.md) — Embedding `diam-ui` inside custom engines, `DoctorReport`, `FlightRecorder`, and the `DUI-E*` error code catalog.
- [Security and Licensing](security-and-licensing.md) — Security invariants, volatile scrubbing, dual licensing (`AGPL-3.0-only OR LicenseRef-DiamTek-Commercial`), and contributor licensing (`CLA.md`).
- [Changelog](CHANGELOG.md) — Release notes and notable changes across `diam-ui` versions.

## Quick Links

- [Repository Root README](../README.md)
- [Contributing Guide](CONTRIBUTING.md)
- [Security Policy](SECURITY.md)
- [Contributor License Agreement](CLA.md)