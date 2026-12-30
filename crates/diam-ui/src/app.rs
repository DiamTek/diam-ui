// diam-ui
// Copyright (C) 2026 DiamTek / Alexéy Shishkin
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU Affero General Public License as
// published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License
// along with this program.  If not, see [https://www.gnu.org/licenses/](https://www.gnu.org/licenses/).

//! Application lifecycle builder, strict fail-closed configuration precedence,
//! embedded frame passthrough, `DoctorReport`, and `1,024`-frame `FlightRecorder`.

use diam_ui_core::error::DiamUiError;
use diam_ui_fluent::ThemeMode;
use diam_ui_gpu::HardwareTier;
use diam_ui_hal::BackdropMode;
use diam_ui_hal::a11y::active_a11y_bridge_name;

/// Mutable window appearance state passed to [`App::run_interactive_window`] callbacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InteractiveWindowControl {
    /// Active theme polarity synchronized with native window chrome/DWM dark mode.
    pub theme: ThemeMode,
    /// Active OS backdrop mode synchronized with native window DWM backdrop state.
    pub backdrop: BackdropMode,
    /// `true` when the native window is currently maximized.
    pub maximized: bool,
    /// Optional caption action requested by the callback to run after frame submission.
    pub pending_action: Option<diam_ui_hal::WindowAction>,
    /// Optional idle redraw interval in milliseconds (for periodic animations such as caret blink).
    pub redraw_after_ms: Option<u64>,
}

/// Capacity of the in-memory [`FlightRecorder`] ring buffer.
pub const FLIGHT_RECORDER_CAPACITY: usize = 1_024;

/// Resolved application configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppConfig {
    /// Window title.
    pub title: String,
    /// Initial logical width.
    pub width: u32,
    /// Initial logical height.
    pub height: u32,
    /// Requested backdrop material mode.
    pub backdrop: BackdropMode,
    /// Active theme polarity.
    pub theme: ThemeMode,
    /// Optional explicit hardware tier override.
    pub hardware_tier: Option<HardwareTier>,
    /// Disable disk persistence of compiled GPU pipeline caches.
    pub disable_pipeline_cache: bool,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            title: String::from("diam-ui"),
            width: 1280,
            height: 720,
            backdrop: BackdropMode::Auto,
            theme: ThemeMode::Dark,
            hardware_tier: None,
            disable_pipeline_cache: false,
        }
    }
}

/// Builder configuring and running a `diam-ui` application.
#[derive(Clone, Debug)]
pub struct App {
    config: AppConfig,
}

impl App {
    /// Creates a new [`App`] builder with default settings.
    #[must_use]
    pub fn new(title: impl Into<String>) -> Self {
        Self {
            config: AppConfig {
                title: title.into(),
                ..AppConfig::default()
            },
        }
    }

    /// Sets the window backdrop mode.
    #[must_use]
    pub const fn backdrop(mut self, mode: BackdropMode) -> Self {
        self.config.backdrop = mode;
        self
    }

    /// Sets the theme polarity.
    #[must_use]
    pub const fn theme(mut self, mode: ThemeMode) -> Self {
        self.config.theme = mode;
        self
    }

    /// Sets the initial logical window dimensions.
    #[must_use]
    pub const fn size(mut self, width: u32, height: u32) -> Self {
        self.config.width = width;
        self.config.height = height;
        self
    }

    /// Overrides automatic [`HardwareTier`] detection.
    #[must_use]
    pub const fn hardware_tier(mut self, tier: HardwareTier) -> Self {
        self.config.hardware_tier = Some(tier);
        self
    }

    /// Disables persistent GPU pipeline caching on disk.
    #[must_use]
    pub const fn disable_pipeline_cache(mut self, disabled: bool) -> Self {
        self.config.disable_pipeline_cache = disabled;
        self
    }

    /// Parses explicit `DIAM_UI_*` environment values and CLI flags using strict
    /// precedence: `Builder API > CLI flags > DIAM_UI_* env vars > Compiled defaults`.
    /// Fails closed with [`DiamUiError::InvalidConfig`] (`DUI-E102`) on invalid overrides.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::InvalidConfig`] if an explicit flag or environment value is invalid.
    pub fn parse_env_args(
        mut self,
        env_tier: Option<&str>,
        cli_tier: Option<&str>,
    ) -> Result<Self, DiamUiError> {
        if self.config.hardware_tier.is_none() {
            if let Some(raw) = cli_tier {
                self.config.hardware_tier = Some(parse_hardware_tier(raw)?);
            } else if let Some(raw) = env_tier {
                self.config.hardware_tier = Some(parse_hardware_tier(raw)?);
            }
        }
        Ok(self)
    }

    /// Returns the resolved [`AppConfig`].
    #[must_use]
    pub const fn config(&self) -> &AppConfig {
        &self.config
    }

    /// Builds a diagnostic [`DoctorReport`] for the active configuration and host.
    #[must_use]
    pub fn doctor(&self) -> DoctorReport {
        DoctorReport {
            version: String::from(env!("CARGO_PKG_VERSION")),
            a11y_bridge: String::from(active_a11y_bridge_name()),
            hardware_tier: self.config.hardware_tier,
            pipeline_cache_disabled: self.config.disable_pipeline_cache,
        }
    }

    /// Opens a live platform window and runs an interactive event/render loop until close.
    /// The `build_frame` callback receives pending `InputEvent`s, viewport `(width, height)`,
    /// the current frame index, last `FrameStats`, and the active backend name (`"Vulkan"` or
    /// `"Software"`), returning the new `(instances, glyphs)` for the frame.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError`] if window creation, GPU initialization, or frame rendering fails.
    pub fn run_interactive<F>(self, mut build_frame: F) -> Result<FlightRecorder, DiamUiError>
    where
        F: FnMut(
            &[diam_ui_hal::InputEvent],
            u32,
            u32,
            u64,
            &diam_ui_gpu::FrameStats,
            &str,
        ) -> (
            Vec<diam_ui_core::gpu_types::UiInstance>,
            Vec<diam_ui_core::gpu_types::GlyphInstance>,
        ),
    {
        self.run_interactive_window(|events, w, h, frame_idx, last_stats, backend_name, _win| {
            build_frame(events, w, h, frame_idx, last_stats, backend_name)
        })
    }

    /// Opens a live platform window and runs an interactive event/render loop until close,
    /// allowing the callback to update [`InteractiveWindowControl`] (`theme` / `backdrop`)
    /// live on the native window.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError`] if window creation, GPU initialization, or frame rendering fails.
    #[allow(clippy::too_many_lines)]
    pub fn run_interactive_window<F>(
        self,
        mut build_frame: F,
    ) -> Result<FlightRecorder, DiamUiError>
    where
        F: FnMut(
            &[diam_ui_hal::InputEvent],
            u32,
            u32,
            u64,
            &diam_ui_gpu::FrameStats,
            &str,
            &mut InteractiveWindowControl,
        ) -> (
            Vec<diam_ui_core::gpu_types::UiInstance>,
            Vec<diam_ui_core::gpu_types::GlyphInstance>,
        ),
    {
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            use diam_ui_gpu::{FrameStats, RenderBackend};

            let width = self.config.width.max(1);
            let height = self.config.height.max(1);
            let mut recorder = FlightRecorder::new();
            let mut gpu = diam_ui_gpu::GpuContext::new(width, height, true)?;
            let last_stats = FrameStats::default();
            let mut win_ctrl = InteractiveWindowControl {
                theme: self.config.theme,
                backdrop: self.config.backdrop,
                maximized: false,
                pending_action: None,
                redraw_after_ms: None,
            };
            let (instances, glyphs) = build_frame(
                &[],
                width,
                height,
                0,
                &last_stats,
                "Software",
                &mut win_ctrl,
            );
            let packet = diam_ui_gpu::FramePacket {
                width,
                height,
                swapchain_image: 0,
                instances,
                glyphs,
            };
            let stats = gpu.render_frame(&packet)?;
            recorder.record(FlightFrame {
                frame_index: 0,
                frame_ms: stats.frame_ms,
                dirty_tiles: u32::try_from(stats.dirty_tiles).unwrap_or(u32::MAX),
            });
            return Ok(recorder);
        }

        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            use diam_ui_gpu::{FramePacket, FrameStats, GpuContext, RenderBackend};
            use diam_ui_hal::{InputEvent, PlatformWindow, WindowConfig};

            let win_cfg = WindowConfig {
                title: self.config.title.clone(),
                width: self.config.width,
                height: self.config.height,
                backdrop: self.config.backdrop,
                resizable: true,
            };

            #[cfg(target_os = "windows")]
            let mut window = diam_ui_hal::win32::Win32Window::new(&win_cfg)?;
            #[cfg(target_os = "linux")]
            let mut window = diam_ui_hal::x11::X11Window::new(&win_cfg)?;

            window.set_dark_mode(self.config.theme == ThemeMode::Dark);
            let mut win_ctrl = InteractiveWindowControl {
                theme: self.config.theme,
                backdrop: self.config.backdrop,
                maximized: window.is_maximized(),
                pending_action: None,
                redraw_after_ms: None,
            };

            let (mut width, mut height) = window.physical_size();
            let handle = window.native_handle();
            let mut gpu = GpuContext::new_with_handle(width.max(1), height.max(1), handle, true)?;
            let backend_name = if gpu.software_rgba8().is_some() {
                "Software"
            } else {
                "Vulkan 1.3"
            };
            let mut recorder = FlightRecorder::new();
            let mut frame_index: u64 = 0;
            let mut last_stats = FrameStats::default();
            let mut dirty = true;
            let mut last_render_instant = std::time::Instant::now();

            loop {
                let events = window.poll_events();
                let mut should_close = false;
                let mut has_input = false;
                for ev in &events {
                    match *ev {
                        InputEvent::CloseRequested => should_close = true,
                        InputEvent::Resize {
                            width: nw,
                            height: nh,
                            ..
                        } => {
                            width = nw;
                            height = nh;
                            if width > 0 && height > 0 {
                                let _ = gpu.resize(width, height);
                                dirty = true;
                            }
                        }
                        InputEvent::PointerButton { .. }
                        | InputEvent::PointerMove { .. }
                        | InputEvent::Scroll { .. }
                        | InputEvent::Key { .. } => {
                            has_input = true;
                            dirty = true;
                        }
                    }
                }
                if should_close {
                    break;
                }
                let (live_w, live_h) = window.physical_size();
                if live_w > 0 && live_h > 0 && (live_w != width || live_h != height) {
                    width = live_w;
                    height = live_h;
                    let _ = gpu.resize(width, height);
                    dirty = true;
                }
                if (dirty || has_input) && width > 0 && height > 0 {
                    let prev_ctrl = win_ctrl;
                    win_ctrl.maximized = window.is_maximized();
                    win_ctrl.pending_action = None;
                    let (instances, glyphs) = build_frame(
                        &events,
                        width,
                        height,
                        frame_index,
                        &last_stats,
                        backend_name,
                        &mut win_ctrl,
                    );
                    if win_ctrl.theme != prev_ctrl.theme {
                        window.set_dark_mode(win_ctrl.theme == ThemeMode::Dark);
                    }
                    if win_ctrl.backdrop != prev_ctrl.backdrop {
                        window.set_backdrop_mode(win_ctrl.backdrop);
                    }
                    if let Some(action) = win_ctrl.pending_action.take() {
                        window.perform_window_action(action);
                    }
                    let packet = FramePacket {
                        width,
                        height,
                        swapchain_image: usize::try_from(frame_index % 2).unwrap_or(0),
                        instances,
                        glyphs,
                    };
                    let stats = gpu.render_frame(&packet)?;
                    if let Some(rgba) = gpu.software_rgba8() {
                        window.present_software_rgba(width, height, &rgba);
                    }
                    last_stats = stats;
                    recorder.record(FlightFrame {
                        frame_index,
                        frame_ms: stats.frame_ms,
                        dirty_tiles: u32::try_from(stats.dirty_tiles).unwrap_or(u32::MAX),
                    });
                    frame_index = frame_index.saturating_add(1);
                    dirty = false;
                    last_render_instant = std::time::Instant::now();
                } else {
                    if let Some(wait_ms) = win_ctrl.redraw_after_ms
                        && last_render_instant.elapsed()
                            >= std::time::Duration::from_millis(wait_ms)
                    {
                        dirty = true;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(8));
                }
            }
            let _ = win_cfg;
            Ok(recorder)
        }
    }

    /// Opens a live platform window and runs the event/present loop until close,
    /// rendering both panel `UiInstance` geometry and `GlyphInstance` text emitted by `root`.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError`] if window creation, GPU initialization, or frame rendering fails.
    #[allow(clippy::too_many_lines)]
    pub fn run_scene<F>(self, root: F) -> Result<FlightRecorder, DiamUiError>
    where
        F: FnOnce(
            &AppConfig,
        ) -> (
            Vec<diam_ui_core::gpu_types::UiInstance>,
            Vec<diam_ui_core::gpu_types::GlyphInstance>,
        ),
    {
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            use diam_ui_gpu::RenderBackend;

            let width = self.config.width.max(1);
            let height = self.config.height.max(1);
            let (instances, glyphs) = root(&self.config);
            let mut recorder = FlightRecorder::new();
            let mut gpu = diam_ui_gpu::GpuContext::new(width, height, true)?;
            let packet = diam_ui_gpu::FramePacket {
                width,
                height,
                swapchain_image: 0,
                instances,
                glyphs,
            };
            let stats = gpu.render_frame(&packet)?;
            recorder.record(FlightFrame {
                frame_index: 0,
                frame_ms: stats.frame_ms,
                dirty_tiles: u32::try_from(stats.dirty_tiles).unwrap_or(u32::MAX),
            });
            return Ok(recorder);
        }

        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            use diam_ui_gpu::{FramePacket, GpuContext, RenderBackend};
            use diam_ui_hal::{InputEvent, PlatformWindow, WindowConfig};

            let win_cfg = WindowConfig {
                title: self.config.title.clone(),
                width: self.config.width,
                height: self.config.height,
                backdrop: self.config.backdrop,
                resizable: true,
            };

            #[cfg(target_os = "windows")]
            let mut window = diam_ui_hal::win32::Win32Window::new(&win_cfg)?;
            #[cfg(target_os = "linux")]
            let mut window = diam_ui_hal::x11::X11Window::new(&win_cfg)?;

            window.set_dark_mode(self.config.theme == ThemeMode::Dark);
            let (mut width, mut height) = window.physical_size();
            let handle = window.native_handle();
            let mut gpu = GpuContext::new_with_handle(width.max(1), height.max(1), handle, true)?;
            let (instances, glyphs) = root(&self.config);
            let mut recorder = FlightRecorder::new();
            let mut frame_index: u64 = 0;
            let mut dirty = true;

            loop {
                let events = window.poll_events();
                let mut should_close = false;
                for ev in events {
                    match ev {
                        InputEvent::CloseRequested => should_close = true,
                        InputEvent::Resize {
                            width: nw,
                            height: nh,
                            ..
                        } => {
                            width = nw;
                            height = nh;
                            if width > 0 && height > 0 {
                                let _ = gpu.resize(width, height);
                                dirty = true;
                            }
                        }
                        InputEvent::PointerButton { .. }
                        | InputEvent::Scroll { .. }
                        | InputEvent::Key { .. } => {
                            dirty = true;
                        }
                        InputEvent::PointerMove { .. } => {}
                    }
                }
                if should_close {
                    break;
                }
                if dirty && width > 0 && height > 0 {
                    let packet = FramePacket {
                        width,
                        height,
                        swapchain_image: usize::try_from(frame_index % 2).unwrap_or(0),
                        instances: instances.clone(),
                        glyphs: glyphs.clone(),
                    };
                    let stats = gpu.render_frame(&packet)?;
                    if let Some(rgba) = gpu.software_rgba8() {
                        window.present_software_rgba(width, height, &rgba);
                    }
                    recorder.record(FlightFrame {
                        frame_index,
                        frame_ms: stats.frame_ms,
                        dirty_tiles: u32::try_from(stats.dirty_tiles).unwrap_or(u32::MAX),
                    });
                    frame_index = frame_index.saturating_add(1);
                    dirty = false;
                } else {
                    std::thread::sleep(std::time::Duration::from_millis(8));
                }
            }
            let _ = win_cfg;
            Ok(recorder)
        }
    }

    /// Opens a live platform window (`Win32Window` on Windows, `X11Window` on Linux),
    /// initializes [`diam_ui_gpu::GpuContext`] with its native window handle (selecting
    /// `VulkanBackend` when available with automatic `SoftwareBackend` fallback), invokes
    /// `root` to build the initial scene instances, and runs the event/present loop until
    /// window close.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError`] if window creation, GPU initialization, or frame rendering fails.
    pub fn run<F>(self, root: F) -> Result<FlightRecorder, DiamUiError>
    where
        F: FnOnce(&AppConfig) -> Vec<diam_ui_core::gpu_types::UiInstance>,
    {
        self.run_scene(|cfg| (root(cfg), Vec::new()))
    }

    /// Executes `frame_count` headless frames through `GpuContext` (Vulkan probe +
    /// automatic `diam-ui-sw` fallback), recording each frame into a [`FlightRecorder`].
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError`] if shader verification, GPU context creation, or rendering fails.
    pub fn run_headless_frames(
        &self,
        frame_count: usize,
        instances: &[diam_ui_core::gpu_types::UiInstance],
    ) -> Result<FlightRecorder, DiamUiError> {
        self.run_headless_scene(frame_count, instances, &[])
    }

    /// Executes `frame_count` headless frames with both panel instances and `R8` text glyphs.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError`] if shader verification, GPU context creation, or rendering fails.
    pub fn run_headless_scene(
        &self,
        frame_count: usize,
        instances: &[diam_ui_core::gpu_types::UiInstance],
        glyphs: &[diam_ui_core::gpu_types::GlyphInstance],
    ) -> Result<FlightRecorder, DiamUiError> {
        use diam_ui_gpu::{FramePacket, GpuContext, RenderBackend};

        let mut gpu = GpuContext::new(self.config.width, self.config.height, true)?;
        let mut recorder = FlightRecorder::new();
        for idx in 0..frame_count {
            let packet = FramePacket {
                width: self.config.width,
                height: self.config.height,
                swapchain_image: idx % 2,
                instances: instances.to_vec(),
                glyphs: glyphs.to_vec(),
            };
            let stats = gpu.render_frame(&packet)?;
            recorder.record(FlightFrame {
                frame_index: u64::try_from(idx).unwrap_or(0),
                frame_ms: stats.frame_ms,
                dirty_tiles: u32::try_from(stats.dirty_tiles).unwrap_or(u32::MAX),
            });
        }
        Ok(recorder)
    }
}

fn parse_hardware_tier(raw: &str) -> Result<HardwareTier, DiamUiError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "tier0" | "discrete" | "ultra" => Ok(HardwareTier::Tier0DiscreteUltra),
        "tier1" | "uma" => Ok(HardwareTier::Tier1ModernUma),
        "tier2" | "potato" | "igpu" => Ok(HardwareTier::Tier2PotatoIGPU),
        "tier3" | "sw" | "software" => Ok(HardwareTier::Tier3SoftwareSW),
        _ => Err(DiamUiError::InvalidConfig),
    }
}

/// Input packet passed when embedding `diam-ui` inside a game engine frame loop.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EmbeddedFrameInput {
    /// Logical surface width.
    pub width: u32,
    /// Logical surface height.
    pub height: u32,
    /// Frame delta time in seconds.
    pub dt_seconds: f32,
    /// `true` when pointer is hovering an active UI widget.
    pub pointer_over_ui: bool,
    /// `true` when a text/control widget currently holds keyboard focus.
    pub keyboard_focused: bool,
}

/// Output flags telling a host game engine whether `diam-ui` consumed input this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EmbeddedFrameOutput {
    /// `true` when the UI wants pointer input instead of the host scene.
    pub wants_pointer: bool,
    /// `true` when the UI wants keyboard input instead of the host scene.
    pub wants_keyboard: bool,
}

/// Evaluates one embedded frame pass for host game-engine integration.
#[must_use]
pub const fn process_embedded_frame(input: EmbeddedFrameInput) -> EmbeddedFrameOutput {
    EmbeddedFrameOutput {
        wants_pointer: input.pointer_over_ui,
        wants_keyboard: input.keyboard_focused,
    }
}

/// Diagnostic snapshot produced by `diam-ui doctor`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DoctorReport {
    /// Workspace package version.
    pub version: String,
    /// Active compile-time accessibility bridge name.
    pub a11y_bridge: String,
    /// Explicit or probed hardware tier if set.
    pub hardware_tier: Option<HardwareTier>,
    /// Whether persistent GPU pipeline caching is disabled.
    pub pipeline_cache_disabled: bool,
}

impl DoctorReport {
    /// Formats the diagnostic report as deterministic JSON.
    #[must_use]
    pub fn to_json(&self) -> String {
        let tier = match self.hardware_tier {
            Some(HardwareTier::Tier0DiscreteUltra) => "tier0",
            Some(HardwareTier::Tier1ModernUma) => "tier1",
            Some(HardwareTier::Tier2PotatoIGPU) => "tier2",
            Some(HardwareTier::Tier3SoftwareSW) => "tier3",
            None => "auto",
        };
        format!(
            "{{\"version\":\"{}\",\"a11y_bridge\":\"{}\",\"hardware_tier\":\"{tier}\",\"pipeline_cache_disabled\":{}}}",
            self.version, self.a11y_bridge, self.pipeline_cache_disabled
        )
    }
}

/// Single frame telemetry sample recorded by [`FlightRecorder`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FlightFrame {
    /// Monotonic frame sequence number.
    pub frame_index: u64,
    /// Frame duration in milliseconds.
    pub frame_ms: f32,
    /// Dirty `32×32` tiles rendered this frame.
    pub dirty_tiles: u32,
}

/// Fixed-capacity `1,024`-frame in-memory ring buffer for zero-allocation diagnostics.
#[derive(Clone, Debug)]
pub struct FlightRecorder {
    samples: Vec<FlightFrame>,
    cursor: usize,
    total_recorded: u64,
}

impl Default for FlightRecorder {
    fn default() -> Self {
        Self::new()
    }
}

impl FlightRecorder {
    /// Creates an empty [`FlightRecorder`] with capacity [`FLIGHT_RECORDER_CAPACITY`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            samples: Vec::with_capacity(FLIGHT_RECORDER_CAPACITY),
            cursor: 0,
            total_recorded: 0,
        }
    }

    /// Records one frame sample, overwriting the oldest entry when full.
    pub fn record(&mut self, frame: FlightFrame) {
        if self.samples.len() < FLIGHT_RECORDER_CAPACITY {
            self.samples.push(frame);
        } else if let Some(slot) = self.samples.get_mut(self.cursor) {
            *slot = frame;
        }
        self.cursor = (self.cursor + 1) % FLIGHT_RECORDER_CAPACITY;
        self.total_recorded = self.total_recorded.saturating_add(1);
    }

    /// Returns the number of retained samples (`<= FLIGHT_RECORDER_CAPACITY`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Returns `true` when no samples have been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Returns the total number of frames submitted since creation.
    #[must_use]
    pub const fn total_recorded(&self) -> u64 {
        self.total_recorded
    }
}

#[cfg(test)]
mod tests {
    use super::{
        App, EmbeddedFrameInput, FLIGHT_RECORDER_CAPACITY, FlightFrame, FlightRecorder,
        process_embedded_frame,
    };
    use diam_ui_core::error::DiamUiError;
    use diam_ui_gpu::HardwareTier;

    #[test]
    fn config_precedence_and_fail_closed_invalid_override() {
        let env_only = App::new("t").parse_env_args(Some("tier2"), None);
        assert!(env_only.is_ok());
        if let Ok(app) = env_only {
            assert_eq!(
                app.config().hardware_tier,
                Some(HardwareTier::Tier2PotatoIGPU)
            );
        }

        let cli_beats_env = App::new("t").parse_env_args(Some("tier2"), Some("tier1"));
        assert!(cli_beats_env.is_ok());
        if let Ok(app) = cli_beats_env {
            assert_eq!(
                app.config().hardware_tier,
                Some(HardwareTier::Tier1ModernUma)
            );
        }

        let builder_beats_all = App::new("t")
            .hardware_tier(HardwareTier::Tier0DiscreteUltra)
            .parse_env_args(Some("tier3"), Some("tier2"));
        assert!(builder_beats_all.is_ok());
        if let Ok(app) = builder_beats_all {
            assert_eq!(
                app.config().hardware_tier,
                Some(HardwareTier::Tier0DiscreteUltra)
            );
        }

        let invalid = App::new("t").parse_env_args(Some("bogus-tier"), None);
        assert_eq!(invalid.err(), Some(DiamUiError::InvalidConfig));
    }

    #[test]
    fn embedded_frame_and_doctor_json() {
        let out = process_embedded_frame(EmbeddedFrameInput {
            width: 1920,
            height: 1080,
            dt_seconds: 0.016,
            pointer_over_ui: true,
            keyboard_focused: false,
        });
        assert!(out.wants_pointer);
        assert!(!out.wants_keyboard);

        let report = App::new("demo")
            .hardware_tier(HardwareTier::Tier1ModernUma)
            .disable_pipeline_cache(true)
            .doctor();
        let json = report.to_json();
        assert!(json.contains("\"hardware_tier\":\"tier1\""));
        assert!(json.contains("\"pipeline_cache_disabled\":true"));
    }

    #[test]
    fn flight_recorder_wraps_at_capacity() {
        let mut rec = FlightRecorder::new();
        for i in 0..u64::try_from(FLIGHT_RECORDER_CAPACITY + 50).unwrap_or(0) {
            rec.record(FlightFrame {
                frame_index: i,
                frame_ms: 4.0,
                dirty_tiles: 3,
            });
        }
        assert_eq!(rec.len(), FLIGHT_RECORDER_CAPACITY);
        assert_eq!(
            rec.total_recorded(),
            u64::try_from(FLIGHT_RECORDER_CAPACITY + 50).unwrap_or(0)
        );
    }
}