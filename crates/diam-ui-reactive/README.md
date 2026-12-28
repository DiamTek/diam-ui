# diam-ui-reactive

`#![no_std]`, `#![forbid(unsafe_code)]` fine-grained reactive runtime for `diam-ui` providing `Signal<T>`, `ReadSignal<T>`, `Memo<T>`, `Effect`, topological flush with a 64-pass cycle breaker (`DUI-E204`), scoped context, `Show`, and keyed list reconciliation.

Dual-licensed under `AGPL-3.0-only OR LicenseRef-DiamTek-Commercial`.