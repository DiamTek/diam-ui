# Embedding and Diagnostics

This guide documents how to embed `diam-ui` inside custom engines or games, inspect runtime health via `DoctorReport`, capture frame telemetry with `FlightRecorder`, and handle `DiamUiError` codes.

## Embedding in Custom Engines

```mermaid
sequenceDiagram
    participant Host as Host Engine
    participant UI as diam-ui App
    Host->>UI: EmbeddedFrameInput (dt, viewport, events)
    UI-->>Host: EmbeddedFrameOutput (wants_pointer, wants_keyboard)
```

Use `EmbeddedFrameInput` and `EmbeddedFrameOutput` (re-exported from `diam_ui::prelude`) to drive `diam-ui` as an overlay inside an existing host loop:

- **`EmbeddedFrameInput`** supplies frame timing, viewport dimensions, and input events from the host engine.
- **`EmbeddedFrameOutput`** returns `wants_pointer` and `wants_keyboard` flags so the host knows whether to forward or consume pointer and keyboard events.

## Runtime Diagnostics (`DoctorReport`)

`DoctorReport` exposes active backend, hardware tier, and environment diagnostics suitable for human logs or machine-readable `--json` output during support triage and CI runs.

## Telemetry (`FlightRecorder`)

`FlightRecorder` maintains a fixed-capacity ring buffer of `1,024` frames (`FLIGHT_RECORDER_CAPACITY`) recording `FlightFrame` entries with zero steady-state heap allocations.

## Error Code Catalog (`DUI-E*`)

All fallible APIs return `DiamUiError`, which provides `.code()` and `.message()` with static, release-ready diagnostics containing no user input:

| Code | Variant | Description |
| :--- | :--- | :--- |
| `DUI-E012` | `PlatformInitFailed` | Failed to initialize platform windowing backend |
| `DUI-E102` | `InvalidConfig` | Invalid explicit configuration override |
| `DUI-E103` | `InvalidTheme` | Invalid theme schema or token value type |
| `DUI-E104` | `InvalidShaderBundle` | Shader bundle failed magic, version, bounds, or SHA-256 verification |
| `DUI-E201` | `CapacityExceeded` | Hard arena or buffer capacity cap exceeded |
| `DUI-E202` | `OutOfMemory` | Fallible heap allocation failed |
| `DUI-E203` | `MaxDepthExceeded` | Maximum tree traversal depth exceeded |
| `DUI-E204` | `ReactiveCycle` | Reactive signal cycle exceeded 64-pass cap |
| `DUI-E205` | `InvalidHandle` | Invalid or retired generational handle |
| `DUI-E301` | `DeviceLost` | Graphics device lost |
| `DUI-E302` | `InvalidSwapchainIndex` | Swapchain image index out of bounds |
| `DUI-E402` | `InvalidFont` | Malformed or truncated font table |
| `DUI-E403` | `SensitiveCapacityExceeded` | Sensitive buffer capacity cap exceeded |