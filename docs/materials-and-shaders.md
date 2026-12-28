# Materials and Shaders

`diam-ui` implements WinUI 3 Fluent 2 and Liquid Glass materials paired with an offline, SHA-256-verified `.duishader` pipeline.

## Fluent 2 & Liquid Glass Materials

Supported `SurfaceMaterial` modes include:

- **`Mica`** — Opaque, subtly tinted backdrop material sampled once from the desktop wallpaper or base canvas.
- **`Acrylic`** — Translucent surface combining Dual-Kawase blur, tint color, and subtle luminosity noise.
- **`LiquidGlass`** — Refractive, rim-lit glass surface designed for floating controls and chrome.

### Rendering Rules

- **Non-recursive glass-on-glass downgrade:** Nested `LiquidGlass` surfaces automatically downgrade inner layers to avoid recursive multi-pass backdrop sampling on integrated GPUs.
- **Hollow-rim 9-slice splitting:** Glass borders and specular highlights are split into hollow rims so flat interior pixels avoid redundant overdraw.
- **WCAG 2.2 AA contrast guard:** Foreground/background theme pairs maintain a `4.5:1` minimum contrast ratio guard.

## Theme Format (`.duitheme`)

Themes use a strict, C-locale JSON schema with enforced bounds:

- Maximum nesting depth: `16`
- Maximum file size: `512 KiB`
- Invalid schema or token value types fail closed with `DiamUiError::InvalidTheme` (`DUI-E103`).

## Offline Shader Pipeline (`diam-shader-pack`)

```mermaid
flowchart LR
    Src["WGSL / SPIR-V 1.6"] --> Pack["diam-shader-pack + SHA-256"]
    Pack --> Bundle["default.duishader"]
    Bundle --> Verify["parse_and_verify_shader_bundle"]
    Verify --> GPU["GPU Pipeline Upload"]
```

Runtime crates never compile shaders. Use the offline `diam-shader-pack` CLI to build and verify `.duishader` bundles embedded via `include_bytes!`.

### Commands

```powershell
# Build a .duishader bundle from compiled shader artifacts
cargo run -p diam-shader-pack -- build <input> <output.duishader>

# Generate the default verified bundle
cargo run -p diam-shader-pack -- build-default

# Verify bundle magic, version, bounds, and SHA-256 digest
cargo run -p diam-shader-pack -- verify <bundle.duishader>
cargo run -p diam-shader-pack -- verify --json <bundle.duishader>
```

### Exit Codes

| Exit Code | Meaning |
| :---: | :--- |
| `0` | Success / valid bundle |
| `1` | Verification failed (magic, version, bounds, or SHA-256 mismatch) |
| `2` | Invalid CLI arguments or usage error |
| `3` | I/O error reading or writing files |

### Integrity Verification

Every `.duishader` bundle carries a header with magic bytes, format version, bounded payload length, and a SHA-256 digest. Runtime loading verifies all invariants before GPU upload and returns `DiamUiError::InvalidShaderBundle` (`DUI-E104`) on any mismatch.