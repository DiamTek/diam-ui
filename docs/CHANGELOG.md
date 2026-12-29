# Changelog

All notable changes to `diam-ui` are documented in this file.

## [v0.1.0] - 2026-12-28
### Added
- Real pure-Rust SPIR-V 1.6 emitters in `diam-shader-pack::spirv` for SDF rounded rectangles (per-corner radii, `smoothstep` AA, borders, Liquid Glass / Acrylic top-edge specular rim) and `R8_UNORM` textured glyph quads.
- Wired `diam-shader-pack` SPIR-V emitters into `VulkanBackend` with a 96-byte SDF push-constant block covering bounds, tint, corner radii, border color, material kind, and specular highlight.
- Zero-third-party-dependency workspace (`10` runtime crates + offline `diam-shader-pack` CLI).
- `#![no_std]` core crates (`diam-ui-core`, `diam-ui-reactive`, `diam-ui-motion`, `diam-ui-layout`, `diam-ui-text`, `diam-ui-sw`) with Miri-verified generational arena, `FrameArena`, and volatile `SensitiveBuffer`.
- WinUI 3 Fluent 2 + Liquid Glass material pipeline (`diam-ui-fluent`, `diam-ui-gpu`) with 15-point iGPU/dGPU optimization architecture and `FrameGovernor`.
- Dynamic Vulkan 1.4/1.1 `VulkanBackend` with swapchain creation, `vkCmdBeginRendering`, SPIR-V 1.6 `.duishader` loading, and automatic `SoftwareBackend` fallback.
- Native `Win32Window` (Windows) and `X11Window` / `WaylandConnection` (Linux) backends with live `App::run` event/present loop.
- Runnable `fluent_showcase` desktop showcase and `diam_ui_bench` benchmark examples.
- Full GitHub CI workflow, issue/PR templates, `CONTRIBUTING.md`, `SECURITY.md`, and `CLA.md`.