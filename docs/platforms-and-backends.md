# Platforms and Backends

`diam-ui` targets desktop, mobile, and browser platforms using isolated OS FFI boundaries (`diam-ui-hal`), tiered GPU backends (`diam-ui-gpu`), and a deterministic CPU software fallback (`diam-ui-sw`).

## Platform Matrix

| Platform | Windowing / OS Bridge (`diam-ui-hal`) | Primary GPU Backend (`diam-ui-gpu`) | Fallback |
| :--- | :--- | :--- | :--- |
| Windows | Win32 / DWM | Vulkan 1.4 / 1.1 | `diam-ui-sw` |
| Linux | Wayland / X11 | Vulkan 1.4 / 1.1 | `diam-ui-sw` |
| macOS | Cocoa | Metal 4 / 3 | `diam-ui-sw` |
| Android | Android NDK | Vulkan (TBDR) | `diam-ui-sw` |
| Browser (WASM) | `diam_ui_bridge.js` | WebGPU / WebGL2 | `diam-ui-sw` |

## Hardware Tiering (`HardwareTier`)

```mermaid
flowchart TD
    Native["Vulkan 1.4/1.1 | Metal 4/3 | WebGPU"] --> WebGL["WebGL2"]
    WebGL --> SW["diam-ui-sw (CPU Fallback)"]
    Tier0["Tier0DiscreteUltra"] --> Tier1["Tier1ModernUMA"]
    Tier1 --> Tier2["Tier2PotatoIGPU"]
    Tier2 --> Tier3["Tier3SoftwareSW"]
```

`diam-ui-gpu` classifies devices into four adaptive tiers to preserve smooth frame pacing across discrete GPUs, integrated laptops, and software renderers:

- `Tier0DiscreteUltra` — Full-resolution effects, Liquid Glass refraction, and Dual-Kawase blur.
- `Tier1ModernUMA` — Balanced passes with frozen backdrop caching and hollow-rim splitting.
- `Tier2PotatoIGPU` — Aggressive dirty-tile culling, reduced blur resolution, and simplified materials.
- `Tier3SoftwareSW` — Deterministic SIMD CPU rasterizer (`diam-ui-sw`) for CI golden tests and GPU-less environments.

## Accessibility Bridges

Native accessibility trees map semantic UI nodes to platform APIs:

- **Windows:** UI Automation (`UIA`)
- **Linux:** `AT-SPI`
- **macOS:** `NSAccessibility`
- **Android:** `AccessibilityNodeInfo`
- **Browser (WASM):** `ARIA`

Password fields enforce `SEC-PASS-01`: `is_password = true` blocks accessibility value queries so sensitive input is never leaked to assistive APIs.