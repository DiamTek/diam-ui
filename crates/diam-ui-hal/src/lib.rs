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

//! Zero-dependency raw OS FFI hardware abstraction layer for `diam-ui`.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use diam_ui_core::error::DiamUiError;
use diam_ui_core::geometry::Color;

pub mod a11y;
pub mod android;
pub mod macos;
pub mod wasm;
pub mod wayland;
pub mod win32;
pub mod x11;

/// OS backdrop material request for a native window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BackdropMode {
    /// Select native OS backdrop when available, otherwise shader blur.
    #[default]
    Auto,
    /// Native OS Acrylic / Mica / background-effect surface.
    NativeAcrylic,
    /// In-process GPU Dual-Kawase shader blur.
    ShaderBlur,
    /// Opaque solid surface with zero blur cost.
    Opaque,
}

/// System power state reported by the OS.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PowerState {
    /// Connected to mains AC power.
    #[default]
    Ac,
    /// Running on battery power.
    Battery,
    /// OS battery-saver / low-power mode is active.
    LowPower,
}

/// Live OS theme preference and accessibility settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OsThemeInfo {
    /// `true` when the OS prefers dark appearance.
    pub dark_mode: bool,
    /// Live OS accent color in linear RGBA.
    pub accent_rgba: Color,
    /// `true` when the user has requested reduced motion.
    pub reduced_motion: bool,
}

impl Default for OsThemeInfo {
    fn default() -> Self {
        Self {
            dark_mode: true,
            accent_rgba: Color::new(0.0, 0.47, 0.84, 1.0),
            reduced_motion: false,
        }
    }
}

/// Physical display hinge/fold posture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DisplayPosture {
    /// Standard flat single display.
    #[default]
    Flat,
    /// Foldable display in folded posture.
    Folded,
    /// Dual-screen device with a center hinge.
    DualScreenHinge,
    /// Spatial / volumetric display surface.
    Spatial,
}

/// Configuration passed when creating a native platform window.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowConfig {
    /// Initial window title.
    pub title: String,
    /// Initial logical width in pixels.
    pub width: u32,
    /// Initial logical height in pixels.
    pub height: u32,
    /// Requested backdrop material mode.
    pub backdrop: BackdropMode,
    /// Allow the user to resize the window.
    pub resizable: bool,
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            title: String::from("diam-ui"),
            width: 1280,
            height: 720,
            backdrop: BackdropMode::Auto,
            resizable: true,
        }
    }
}

/// Normalized platform input event.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InputEvent {
    /// Pointer move to logical `(x, y)` coordinates.
    PointerMove {
        /// Logical X position.
        x: f32,
        /// Logical Y position.
        y: f32,
        /// Pointer identifier (`0` for primary mouse).
        pointer_id: u32,
    },
    /// Pointer button press or release.
    PointerButton {
        /// Button index (`0` = primary, `1` = secondary, `2` = middle).
        button: u32,
        /// `true` when pressed, `false` when released.
        pressed: bool,
        /// Logical X position.
        x: f32,
        /// Logical Y position.
        y: f32,
    },
    /// Scroll wheel delta in logical units.
    Scroll {
        /// Horizontal scroll delta.
        dx: f32,
        /// Vertical scroll delta.
        dy: f32,
    },
    /// Keyboard virtual key event.
    Key {
        /// Platform-independent key code.
        key_code: u32,
        /// `true` when pressed, `false` when released.
        pressed: bool,
    },
    /// Window resize event in physical pixels (`0×0` indicates occluded/minimized).
    Resize {
        /// New physical width.
        width: u32,
        /// New physical height.
        height: u32,
        /// DPI scale factor (`1.0` = 96 DPI).
        dpi_scale: f32,
    },
    /// User requested window close.
    CloseRequested,
}

/// Native window caption action requested by a custom titlebar or application command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowAction {
    /// Minimize the window to the taskbar or dock.
    Minimize,
    /// Toggle between maximized and restored window states.
    ToggleMaximize,
    /// Request closing the window.
    Close,
}

/// Sub-frame pointer move coalescer that collapses consecutive `PointerMove` events
/// for the same `pointer_id` into the latest position.
#[derive(Clone, Debug, Default)]
pub struct PointerCoalescer {
    pending: Vec<InputEvent>,
}

impl PointerCoalescer {
    /// Creates an empty coalescer.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    /// Pushes an event, replacing any trailing `PointerMove` with the same `pointer_id`.
    pub fn push(&mut self, event: InputEvent) {
        if let InputEvent::PointerMove {
            pointer_id: new_id, ..
        } = event
            && let Some(InputEvent::PointerMove {
                pointer_id: last_id,
                ..
            }) = self.pending.last()
            && *last_id == new_id
        {
            if let Some(last) = self.pending.last_mut() {
                *last = event;
            }
            return;
        }
        self.pending.push(event);
    }

    /// Drains all coalesced events in order.
    pub fn drain(&mut self) -> Vec<InputEvent> {
        std::mem::take(&mut self.pending)
    }
}

/// Backpressure policy for [`UiDispatcher::post`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackpressurePolicy {
    /// Return an error when the queue is full.
    Fail,
    /// Replace the oldest queued item with the new item.
    CoalesceLatest,
}

/// Thread-safe bounded dispatcher queue for posting UI work items from background threads.
#[derive(Clone, Debug)]
pub struct UiDispatcher<T> {
    inner: Arc<Mutex<VecDeque<T>>>,
    capacity: usize,
}

impl<T> UiDispatcher<T> {
    /// Creates a dispatcher with the given bounded queue capacity.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            inner: Arc::new(Mutex::new(VecDeque::with_capacity(cap))),
            capacity: cap,
        }
    }

    /// Posts an item onto the dispatcher queue according to `policy`.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::CapacityExceeded`] when the queue is full and `policy` is
    /// [`BackpressurePolicy::Fail`], or [`DiamUiError::PlatformInitFailed`] if the mutex is poisoned.
    pub fn post(&self, item: T, policy: BackpressurePolicy) -> Result<(), DiamUiError> {
        let mut queue = self
            .inner
            .lock()
            .map_err(|_| DiamUiError::PlatformInitFailed)?;
        if queue.len() >= self.capacity {
            match policy {
                BackpressurePolicy::Fail => return Err(DiamUiError::CapacityExceeded),
                BackpressurePolicy::CoalesceLatest => {
                    let _ = queue.pop_front();
                }
            }
        }
        queue.push_back(item);
        Ok(())
    }

    /// Drains all pending items from the dispatcher queue.
    #[must_use]
    pub fn drain(&self) -> Vec<T> {
        self.inner
            .lock()
            .map_or_default(|mut q| q.drain(..).collect())
    }
}

/// Raw OS window handle used to create native Vulkan/Metal/WebGPU swapchain surfaces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NativeWindowHandle {
    /// Headless / offscreen surface with no native OS window.
    #[default]
    Headless,
    /// Windows Win32 `(HINSTANCE, HWND)` pointers stored as `usize`.
    Win32 {
        /// Module instance handle (`HINSTANCE`).
        hinstance: usize,
        /// Window handle (`HWND`).
        hwnd: usize,
    },
    /// Linux Wayland `(wl_display*, wl_surface*)` pointers stored as `usize`.
    Wayland {
        /// Wayland display pointer (`wl_display*`).
        display: usize,
        /// Wayland surface pointer (`wl_surface*`).
        surface: usize,
    },
    /// Linux X11 `(Display*, Window)` handles stored as `usize` / `u64`.
    X11 {
        /// Xlib display pointer (`Display*`).
        display: usize,
        /// X11 window ID (`Window`).
        window: u64,
    },
}

/// Core contract implemented by every OS platform window backend.
pub trait PlatformWindow {
    /// Returns the current physical client-area size `(width, height)`.
    /// `(0, 0)` indicates the window is minimized or fully occluded.
    fn physical_size(&self) -> (u32, u32);

    /// Returns the current monitor DPI scale factor (`1.0` = 96 DPI).
    fn dpi_scale(&self) -> f32;

    /// Returns the current OS power state.
    fn power_state(&self) -> PowerState;

    /// Returns the current OS theme and reduced-motion preferences.
    fn theme_info(&self) -> OsThemeInfo;

    /// Returns the current display posture.
    fn posture(&self) -> DisplayPosture {
        DisplayPosture::Flat
    }

    /// Returns the raw native window handle for GPU surface creation.
    fn native_handle(&self) -> NativeWindowHandle {
        NativeWindowHandle::Headless
    }

    /// Updates the OS IME composition anchor rectangle in logical pixels.
    fn set_ime_cursor_rect(&mut self, x: f32, y: f32, width: f32, height: f32);

    /// Drains pending coalesced input events.
    fn poll_events(&mut self) -> Vec<InputEvent>;

    /// Presents an sRGB `RGBA8` software framebuffer directly to the window surface
    /// when running in `diam-ui-sw` fallback mode.
    fn present_software_rgba(&mut self, _width: u32, _height: u32, _rgba: &[u8]) {}

    /// Updates the native window's dark/light frame and backdrop polarity when supported.
    fn set_dark_mode(&mut self, _dark_mode: bool) {}

    /// Updates the native window's system backdrop material mode when supported.
    fn set_backdrop_mode(&mut self, _mode: BackdropMode) {}

    /// Returns `true` when the native window is currently maximized.
    fn is_maximized(&self) -> bool {
        false
    }

    /// Performs a native window caption action when supported.
    fn perform_window_action(&mut self, _action: WindowAction) {}
}

/// Probes the host operating system's live power state using native FFI or sysfs.
#[must_use]
pub fn probe_power_state() -> PowerState {
    #[cfg(target_os = "windows")]
    {
        win32::probe_power_state()
    }
    #[cfg(target_os = "linux")]
    {
        wayland::probe_power_state()
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        PowerState::Ac
    }
}

/// Probes the host operating system's live theme and reduced-motion settings.
#[must_use]
pub fn probe_theme_info() -> OsThemeInfo {
    #[cfg(target_os = "windows")]
    {
        win32::probe_theme_info()
    }
    #[cfg(not(target_os = "windows"))]
    {
        OsThemeInfo::default()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::{
        BackpressurePolicy, InputEvent, PointerCoalescer, UiDispatcher, probe_power_state,
        probe_theme_info,
    };

    #[test]
    fn pointer_coalescer_collapses_consecutive_moves() {
        let mut c = PointerCoalescer::new();
        c.push(InputEvent::PointerMove {
            x: 1.0,
            y: 2.0,
            pointer_id: 0,
        });
        c.push(InputEvent::PointerMove {
            x: 10.0,
            y: 20.0,
            pointer_id: 0,
        });
        c.push(InputEvent::PointerButton {
            button: 0,
            pressed: true,
            x: 10.0,
            y: 20.0,
        });
        let events = c.drain();
        assert_eq!(events.len(), 2);
        assert_eq!(
            events.first().copied(),
            Some(InputEvent::PointerMove {
                x: 10.0,
                y: 20.0,
                pointer_id: 0
            })
        );
    }

    #[test]
    fn dispatcher_supports_coalesce_latest_backpressure() {
        let d = UiDispatcher::new(2);
        d.post(1_u32, BackpressurePolicy::Fail).unwrap();
        d.post(2_u32, BackpressurePolicy::Fail).unwrap();
        assert!(d.post(3_u32, BackpressurePolicy::Fail).is_err());
        d.post(3_u32, BackpressurePolicy::CoalesceLatest).unwrap();
        assert_eq!(d.drain(), vec![2, 3]);
    }

    #[test]
    fn headless_host_hal_probe_succeeds() {
        let _power = probe_power_state();
        let _theme = probe_theme_info();
    }
}