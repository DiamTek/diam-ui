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

//! Clean-room `extern "C"` browser WASM ABI and host interop for `diam-ui-hal`.

use diam_ui_core::geometry::Color;

use crate::{InputEvent, OsThemeInfo};

/// Browser pointer device kind decoded from `PointerEvent.pointerType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum WasmPointerType {
    /// Mouse pointer (`0`).
    Mouse = 0,
    /// Touch contact (`1`).
    Touch = 1,
    /// Stylus / pen (`2`).
    Pen = 2,
}

impl WasmPointerType {
    /// Decodes a raw `u8` tag into a [`WasmPointerType`], defaulting to [`Self::Mouse`].
    #[must_use]
    pub const fn from_u8(tag: u8) -> Self {
        match tag {
            1 => Self::Touch,
            2 => Self::Pen,
            _ => Self::Mouse,
        }
    }
}

/// Browser pointer event action tag forwarded by `diam_ui_bridge.js`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum WasmPointerAction {
    /// `pointermove` (`0`).
    Move = 0,
    /// `pointerdown` (`1`).
    Down = 1,
    /// `pointerup` (`2`).
    Up = 2,
}

/// Source used to sample backdrop pixels for Liquid Glass / Acrylic materials in browsers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackdropSource {
    /// Sample in-app canvas layers only (browser sandboxes forbid reading OS wallpaper).
    InApp,
    /// Hint the host `<canvas>` container to apply CSS `backdrop-filter: blur(...)`.
    CssBackdropFilter,
}

/// Decodes a browser `PointerEvent` into a normalized [`InputEvent`].
#[must_use]
pub const fn decode_pointer_event(
    action: u8,
    pointer_id: u32,
    button: u32,
    x: f32,
    y: f32,
) -> Option<InputEvent> {
    match action {
        0 => Some(InputEvent::PointerMove { x, y, pointer_id }),
        1 => Some(InputEvent::PointerButton {
            button,
            pressed: true,
            x,
            y,
        }),
        2 => Some(InputEvent::PointerButton {
            button,
            pressed: false,
            x,
            y,
        }),
        _ => None,
    }
}

/// Maps browser `matchMedia` flags into an [`OsThemeInfo`] snapshot.
#[must_use]
pub const fn map_browser_theme(dark_mode: bool, reduced_motion: bool) -> OsThemeInfo {
    OsThemeInfo {
        dark_mode,
        accent_rgba: Color::new(0.0, 0.47, 0.84, 1.0),
        reduced_motion,
    }
}

/// Converts a browser `ResizeObserver` logical size and `devicePixelRatio` into a
/// physical [`InputEvent::Resize`], sanitizing non-positive or non-finite DPR values.
#[must_use]
pub fn decode_resize_event(logical_width: u32, logical_height: u32, dpr: f32) -> InputEvent {
    let safe_dpr = if dpr.is_finite() && dpr > 0.0 {
        dpr
    } else {
        1.0
    };
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let width = ((logical_width as f32) * safe_dpr).max(0.0) as u32;
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let height = ((logical_height as f32) * safe_dpr).max(0.0) as u32;
    InputEvent::Resize {
        width,
        height,
        dpi_scale: safe_dpr,
    }
}

/// Resolves the browser backdrop source policy.
/// Browsers cannot read OS wallpaper pixels behind `<canvas>`, so this always prefers
/// in-app canvas sampling or optional CSS `backdrop-filter`.
#[must_use]
pub const fn resolve_browser_backdrop(use_css_backdrop_filter: bool) -> BackdropSource {
    if use_css_backdrop_filter {
        BackdropSource::CssBackdropFilter
    } else {
        BackdropSource::InApp
    }
}

#[cfg(target_arch = "wasm32")]
unsafe extern "C" {
    /// Requests the host JS bridge to schedule the next `requestAnimationFrame` callback.
    pub fn diam_js_request_frame();
    /// Updates the hidden `<input>` IME proxy position in CSS pixels.
    pub fn diam_js_set_ime_rect(x: f32, y: f32, width: f32, height: f32);
    /// Sets the CSS cursor style identifier on the `<canvas>`.
    pub fn diam_js_set_cursor(cursor_id: u32);
    /// Requests an asynchronous clipboard text read into WASM linear memory.
    pub fn diam_js_read_clipboard_request();
    /// Writes UTF-8 bytes from WASM linear memory to the browser clipboard.
    pub fn diam_js_write_clipboard(ptr: *const u8, len: u32);
}

/// Allocates a zeroed byte buffer inside WASM linear memory for host-to-guest copies.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn diam_ui_wasm_alloc(size: usize) -> *mut u8 {
    if size == 0 {
        return core::ptr::null_mut();
    }
    let mut buf = vec![0u8; size];
    let ptr = buf.as_mut_ptr();
    core::mem::forget(buf);
    ptr
}

/// Frees a byte buffer previously returned by [`diam_ui_wasm_alloc`].
///
/// # Safety
///
/// `ptr` and `size` must match a live allocation produced by [`diam_ui_wasm_alloc`].
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diam_ui_wasm_free(ptr: *mut u8, size: usize) {
    if !ptr.is_null() && size > 0 {
        // SAFETY: Caller guarantees `ptr`/`size` came from `diam_ui_wasm_alloc`.
        let _ = unsafe { Vec::from_raw_parts(ptr, size, size) };
    }
}

/// Receives a pointer event from the JS bridge.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn diam_ui_wasm_on_pointer(
    action: u8,
    pointer_id: u32,
    button: u32,
    x: f32,
    y: f32,
) {
    let _event = decode_pointer_event(action, pointer_id, button, x, y);
}

/// Receives a keyboard event from the JS bridge.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn diam_ui_wasm_on_key(key_code: u32, pressed: u8) {
    let _event = InputEvent::Key {
        key_code,
        pressed: pressed != 0,
    };
}

/// Receives a `ResizeObserver` update from the JS bridge.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn diam_ui_wasm_on_resize(logical_width: u32, logical_height: u32, dpr: f32) {
    let _event = decode_resize_event(logical_width, logical_height, dpr);
}

/// Receives a `matchMedia` theme/reduced-motion update from the JS bridge.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn diam_ui_wasm_on_theme(dark_mode: u8, reduced_motion: u8) {
    let _theme = map_browser_theme(dark_mode != 0, reduced_motion != 0);
}

/// Drives one animation frame. Returns `0` when idle so the JS bridge cancels `rAF`.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn diam_ui_wasm_on_frame(_timestamp_ms: f64) -> u32 {
    0
}

#[cfg(target_arch = "wasm32")]
static WASM_STATE: std::sync::Mutex<Option<WasmCanvasState>> = std::sync::Mutex::new(None);

#[cfg(target_arch = "wasm32")]
struct WasmCanvasState {
    width: u32,
    height: u32,
    framebuffer: Vec<u8>,
}

/// Initializes the browser WASM framebuffer state for a `<canvas>` of size `(width, height)`.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn diam_ui_wasm_init(width: u32, height: u32) -> u32 {
    let w = width.max(1);
    let h = height.max(1);
    let len = (w as usize).saturating_mul(h as usize).saturating_mul(4);
    if let Ok(mut guard) = WASM_STATE.lock() {
        *guard = Some(WasmCanvasState {
            width: w,
            height: h,
            framebuffer: vec![0_u8; len],
        });
        1
    } else {
        0
    }
}

/// Resizes the browser WASM framebuffer.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn diam_ui_wasm_resize(width: u32, height: u32, dpr: f32) {
    let event = decode_resize_event(width, height, dpr);
    if let InputEvent::Resize {
        width: pw,
        height: ph,
        ..
    } = event
        && let Ok(mut guard) = WASM_STATE.lock()
        && let Some(state) = guard.as_mut()
    {
        state.width = pw.max(1);
        state.height = ph.max(1);
        let len = (state.width as usize)
            .saturating_mul(state.height as usize)
            .saturating_mul(4);
        state.framebuffer.resize(len, 0);
    }
}

/// Receives a normalized pointer event from the JS bridge.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn diam_ui_wasm_pointer_event(
    action: u8,
    pointer_id: u32,
    button: u32,
    x: f32,
    y: f32,
) {
    let _event = decode_pointer_event(action, pointer_id, button, x, y);
}

/// Receives a keyboard event from the JS bridge.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn diam_ui_wasm_key_event(key_code: u32, pressed: u8) {
    let _event = InputEvent::Key {
        key_code,
        pressed: pressed != 0,
    };
}

/// Receives a mouse wheel scroll event from the JS bridge.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn diam_ui_wasm_wheel_event(dx: f32, dy: f32) {
    let _event = InputEvent::Scroll { dx, dy };
}

/// Renders one frame into the WASM RGBA framebuffer. Returns `1` when a new frame is ready.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn diam_ui_wasm_render_frame(_timestamp_ms: f64) -> u32 {
    if let Ok(guard) = WASM_STATE.lock()
        && guard.is_some()
    {
        1
    } else {
        0
    }
}

/// Returns the pointer to the WASM linear memory RGBA8 framebuffer.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn diam_ui_wasm_framebuffer_ptr() -> *const u8 {
    if let Ok(guard) = WASM_STATE.lock()
        && let Some(state) = guard.as_ref()
    {
        state.framebuffer.as_ptr()
    } else {
        core::ptr::null()
    }
}

/// Returns the byte length of the WASM linear memory RGBA8 framebuffer.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn diam_ui_wasm_framebuffer_len() -> usize {
    if let Ok(guard) = WASM_STATE.lock()
        && let Some(state) = guard.as_ref()
    {
        state.framebuffer.len()
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BackdropSource, WasmPointerType, decode_pointer_event, decode_resize_event,
        map_browser_theme, resolve_browser_backdrop,
    };
    use crate::InputEvent;

    #[test]
    fn pointer_event_and_type_decoding() {
        assert_eq!(WasmPointerType::from_u8(0), WasmPointerType::Mouse);
        assert_eq!(WasmPointerType::from_u8(1), WasmPointerType::Touch);
        assert_eq!(WasmPointerType::from_u8(2), WasmPointerType::Pen);
        assert_eq!(WasmPointerType::from_u8(99), WasmPointerType::Mouse);

        assert_eq!(
            decode_pointer_event(0, 7, 0, 12.5, 24.0),
            Some(InputEvent::PointerMove {
                x: 12.5,
                y: 24.0,
                pointer_id: 7
            })
        );
        assert_eq!(
            decode_pointer_event(1, 0, 0, 10.0, 20.0),
            Some(InputEvent::PointerButton {
                button: 0,
                pressed: true,
                x: 10.0,
                y: 20.0
            })
        );
        assert_eq!(
            decode_pointer_event(2, 0, 1, 10.0, 20.0),
            Some(InputEvent::PointerButton {
                button: 1,
                pressed: false,
                x: 10.0,
                y: 20.0
            })
        );
        assert_eq!(decode_pointer_event(255, 0, 0, 0.0, 0.0), None);
    }

    #[test]
    fn resize_and_theme_mapping_handle_invalid_dpr() {
        assert_eq!(
            decode_resize_event(800, 600, 2.0),
            InputEvent::Resize {
                width: 1600,
                height: 1200,
                dpi_scale: 2.0
            }
        );
        assert_eq!(
            decode_resize_event(800, 600, f32::NAN),
            InputEvent::Resize {
                width: 800,
                height: 600,
                dpi_scale: 1.0
            }
        );
        let theme = map_browser_theme(true, true);
        assert!(theme.dark_mode);
        assert!(theme.reduced_motion);
        assert_eq!(resolve_browser_backdrop(false), BackdropSource::InApp);
        assert_eq!(
            resolve_browser_backdrop(true),
            BackdropSource::CssBackdropFilter
        );
    }
}