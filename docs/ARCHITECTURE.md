# Architecture

`diam-ui` is organized as an 11-crate Rust workspace (10 runtime crates plus the offline `diam-shader-pack` CLI) with zero third-party runtime dependencies.

## End-to-End Frame Pipeline

```mermaid
flowchart LR
    Input["Input Events"] --> Reactive["diam-ui-reactive"]
    Reactive --> Motion["diam-ui-motion"]
    Motion --> Layout["diam-ui-layout"]
    Layout --> Text["diam-ui-text"]
    Text --> Opt["SceneOptimizer & 32x32 TileGrid"]
    Opt --> Backend["Vulkan / Metal / WebGPU / diam-ui-sw"]
```

Each rendered frame flows through the following deterministic stages:

1. **Core Arena & Geometry (`diam-ui-core`)** — Generational node arena, dirty-tile grid (`32×32` spatial hashing), bump-allocated `FrameArena` (zero steady-state heap allocations), GPU ABI types, `SensitiveBuffer`, and SHA-256 / `.duishader` verification.
2. **Reactive Graph (`diam-ui-reactive`)** — Glitch-free `Signal<T>`, `Memo<T>`, and `Effect` evaluation with topological flushing and a 64-pass cycle breaker (`DUI-E204`).
3. **Motion (`diam-ui-motion`)** — Closed-form analytical springs, Fluent 2 cubic Bézier curves, gesture inertia, and SoA `MotionEngine`.
4. **Layout (`diam-ui-layout`)** — Pruned two-pass measure/arrange solver supporting `StackPanel`, `Grid`, `DockPanel`, `Canvas`, and `WrapPanel`.
5. **Text (`diam-ui-text`)** — Zero-copy TTF/OTF parser, analytical `R8` glyph rasterizer, LRU guillotine atlas, and UTF-8 `GlyphRun` shaping.
6. **Optimization & GPU (`diam-ui-gpu`)** — `SceneOptimizer`, hollow-rim 9-slice splitting (`HollowRimSplit`), `TileGrid` `32×32` dirty-tile hashing, `FrameGovernor`, and hardware-tiered backends (Vulkan 1.4/1.1, Metal 4/3, WebGPU/WebGL2).
7. **Platform HAL & Software Fallback (`diam-ui-hal`, `diam-ui-sw`)** — Isolated OS windowing/input/accessibility FFI (`Win32`, `Wayland`, `X11`, `Cocoa`, `Android NDK`, `WASM`) and deterministic CPU software rasterizer implementing `RenderBackend`.
8. **Controls & Public Facade (`diam-ui-fluent`, `diam-ui`)** — Headless primitives, WinUI 3 / Fluent 2 and Liquid Glass controls, `FluentTheme`, `App` lifecycle, `DoctorReport`, and `FlightRecorder`.

## Workspace Crate Dependency & Safety Map

```mermaid
flowchart TD
    Core["diam-ui-core"]
    Reactive["diam-ui-reactive"] --> Core
    Motion["diam-ui-motion"] --> Core
    Layout["diam-ui-layout"] --> Core
    Text["diam-ui-text"] --> Core
    Sw["diam-ui-sw"] --> Core
    Sw --> Text
    Pack["diam-shader-pack"] --> Core
    Hal["diam-ui-hal"] --> Core
    Gpu["diam-ui-gpu"] --> Core
    Gpu --> Sw
    Gpu --> Hal
    Fluent["diam-ui-fluent"] --> Core
    Fluent --> Reactive
    Fluent --> Motion
    Fluent --> Layout
    Fluent --> Text
    App["diam-ui"] --> Fluent
    App --> Gpu
    App --> Hal
    App --> Sw
```

| Crate | `no_std` | `unsafe` Policy | Role |
| :--- | :---: | :--- | :--- |
| `diam-ui-core` | Yes | Isolated (`sensitive::zeroize` only) | Arena, `FrameArena`, geometry, GPU ABI, `DiamUiError`, SHA-256 |
| `diam-ui-reactive` | Yes | `#![forbid(unsafe_code)]` | `Signal<T>`, `Memo<T>`, `Effect`, topological flush |
| `diam-ui-motion` | Yes | Isolated SIMD kernels | Analytical springs, Bézier tweens, SoA `MotionEngine` |
| `diam-ui-layout` | Yes | Isolated SIMD kernels | Two-pass WinUI panel measure/arrange solvers |
| `diam-ui-text` | Yes | `#![forbid(unsafe_code)]` | Zero-copy TTF/OTF parser, `R8` atlas, `GlyphRun` |
| `diam-ui-sw` | Yes | Isolated SIMD kernels | Deterministic CPU software `RenderBackend` |
| `diam-ui-hal` | No | Isolated OS FFI | Win32, Wayland/X11, Cocoa, Android NDK, WASM bridge |
| `diam-ui-gpu` | No | Isolated GPU FFI | `HardwareTier`, `FrameGovernor`, Vulkan/Metal/WebGPU |
| `diam-ui-fluent` | No | `#![forbid(unsafe_code)]` | Fluent 2 & Liquid Glass controls, `FluentTheme` |
| `diam-ui` | No | `#![forbid(unsafe_code)]` | Public umbrella facade, `App`, `prelude` |
| `diam-shader-pack` | No (`std`) | Offline CLI only | `.duishader` packer & SHA-256 verifier |

## Architectural Invariants

- **Zero runtime shader compilation:** No `shaderc`, `glslang`, or `naga` at runtime. All shaders are packed offline into SHA-256-verified `.duishader` bundles.
- **Zero-allocation steady state:** Core structures reuse `FrameArena` bump memory and generational arenas so steady-state rendered frames perform `0` heap allocations.
- **Input bounds:** Hard caps protect against untrusted inputs (arena nodes `1,048,576`, `FrameArena` `8 MiB`, glyph atlas `16 MiB`, clipboard paste `4 MiB`, glyph contour points `8,192`, `.duitheme` depth/size `16` / `512 KiB`, reactive flush passes `64`).