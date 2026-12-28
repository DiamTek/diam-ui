# Security Policy

## Supported Versions

Public community security and bugfix support covers the current minor release (`N`) and the previous minor release (`N-1`). Extended LTS support is governed by individual DiamTek commercial license agreements.

| Version | Supported |
| --- | --- |
| `0.1.x` | Yes |

## Reporting a Vulnerability

Please do **not** report security vulnerabilities through public issue trackers.

Report suspected vulnerabilities privately to the DiamTek maintainers with:

- A description of the issue and affected crate/module (`diam-ui-core`, `diam-ui-text`, `diam-ui-hal`, `diam-ui-gpu`, etc.).
- Minimal reproduction steps or a proof-of-concept input (e.g., crafted TTF/OTF font, `.duitheme`, or `.duishader`).
- Expected vs. actual behavior and target platform/toolchain version.

## Disclosure Timeline

DiamTek follows a **90-day coordinated vulnerability disclosure** process:

- Acknowledgment of receipt within 5 business days.
- Severity assessment and remediation plan shared privately with the reporter.
- Patched release, advisory, and SHA-256 / Minisign verification notes published upon fix verification or at the 90-day mark.

## Security Design Guarantees

- Zero third-party runtime Cargo dependencies (`cargo tree --edges normal`).
- `#![forbid(unsafe_code)]` across all logic, parser, reactive, text, control, and facade crates.
- Isolated `unsafe` only inside `SensitiveBuffer::zeroize`, OS/GPU FFI boundaries, and runtime-detected SIMD kernels.
- Zero outbound network sockets opened by the framework.