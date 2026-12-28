# diam-ui-gpu

Adaptive GPU rendering engine for `diam-ui`:
- `HardwareTier` classification (`Tier0DiscreteUltra`, `Tier1ModernUma`, `Tier2PotatoIGPU`, `Tier3SoftwareSW`).
- Rolling P95 `FrameGovernor` that dynamically steps down/recovers blur resolution and cadence based on frame-time budget and OS power state.
- `SceneOptimizer` with front-to-back opaque sorting, CPU occluder rejection, 9-slice hollow-rim Liquid Glass splitting, and frozen backdrop blur cache keying.
- `vulkan`: Dynamic `LoadLibraryW` (`vulkan-1.dll`) / `dlopen` (`libvulkan.so.1`) loader and atomic CRC32C-verified `VkPipelineCache` persistence.

Dual-licensed under `AGPL-3.0-only OR LicenseRef-DiamTek-Commercial`.