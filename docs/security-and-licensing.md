# Security and Licensing

This document summarizes the security invariants enforced across `diam-ui` and the dual-licensing terms governing its use and distribution.

## Security Invariants

- **`SEC-FONT-01` (Font Parsing):** `diam-ui-text` uses `#![forbid(unsafe_code)]`, checked arithmetic, and strict bounds caps (`8,192` contour points per glyph, `16 MiB` atlas cap), returning `DiamUiError::InvalidFont` (`DUI-E402`) on malformed or truncated font tables.
- **`SEC-THEME-01` (Theme Loading):** `.duitheme` parsing enforces maximum depth `16` and size `512 KiB`, failing closed with `DiamUiError::InvalidTheme` (`DUI-E103`) on invalid schema or token types.
- **`SEC-SHADER-01` (Shader Integrity):** Zero runtime shader compilation. `.duishader` bundles are verified for magic, version, bounds, and SHA-256 digest before GPU upload (`DUI-E104` on failure).
- **`SEC-PASS-01` (Sensitive Input):** `SensitiveBuffer` and password fields scrub bytes via `core::ptr::write_volatile` and `compiler_fence(Ordering::SeqCst)` on `Drop`, `clear()`, and growth reallocation, redact `Debug` output as `"[REDACTED]"`, and block accessibility value queries (`is_password = true`).
- **Safe Destructive Actions:** `ConfirmDialog` avoids defaulting keyboard focus to destructive buttons to prevent accidental confirmation.

For vulnerability reporting, see [SECURITY.md](SECURITY.md).

## Dual Licensing

`diam-ui` is dual-licensed under:

- **Open Source:** `AGPL-3.0-only` (see [`LICENSE`](../LICENSE))
- **Commercial:** `LicenseRef-DiamTek-Commercial` (see [`DIAMTEK-COMMERCIAL.txt`](../DIAMTEK-COMMERCIAL.txt))

Users may choose either license depending on their project requirements.

## Contributor License Agreement

External contributions require a signed Contributor License Agreement. See [`CLA.md`](CLA.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md) for details.