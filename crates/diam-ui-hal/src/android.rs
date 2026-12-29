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

//! Android NDK FFI bridge (`ANativeWindow`, `ALooper`, `AInputQueue`, `AConfiguration`,
//! and `Window.setBackgroundBlurRadius` JNI guard) for `diam-ui-hal`.

use diam_ui_core::error::DiamUiError;

use crate::InputEvent;

/// Android `AMOTION_EVENT_ACTION_DOWN` constant.
pub const AMOTION_EVENT_ACTION_DOWN: i32 = 0;
/// Android `AMOTION_EVENT_ACTION_UP` constant.
pub const AMOTION_EVENT_ACTION_UP: i32 = 1;
/// Android `AMOTION_EVENT_ACTION_MOVE` constant.
pub const AMOTION_EVENT_ACTION_MOVE: i32 = 2;
/// Android `AMOTION_EVENT_ACTION_MASK` bitmask.
pub const AMOTION_EVENT_ACTION_MASK: i32 = 0xFF;

/// Standard Android DPI density buckets derived from `AConfiguration_getDensity`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DensityBucket {
    /// ~120 DPI (`0.75x`).
    Ldpi,
    /// ~160 DPI (`1.0x`).
    Mdpi,
    /// ~240 DPI (`1.5x`).
    Hdpi,
    /// ~320 DPI (`2.0x`).
    Xhdpi,
    /// ~480 DPI (`3.0x`).
    Xxhdpi,
    /// ~640 DPI (`4.0x`).
    Xxxhdpi,
}

/// Maps an Android `AConfiguration` density integer (DPI) into a [`DensityBucket`].
#[must_use]
pub const fn density_to_bucket(dpi: i32) -> DensityBucket {
    if dpi <= 120 {
        DensityBucket::Ldpi
    } else if dpi <= 160 {
        DensityBucket::Mdpi
    } else if dpi <= 240 {
        DensityBucket::Hdpi
    } else if dpi <= 320 {
        DensityBucket::Xhdpi
    } else if dpi <= 480 {
        DensityBucket::Xxhdpi
    } else {
        DensityBucket::Xxxhdpi
    }
}

/// Converts Android `AConfiguration` density (DPI) to a logical scale factor (`160 DPI = 1.0`).
#[must_use]
pub fn density_to_scale(dpi: i32) -> f32 {
    if dpi <= 0 {
        1.0
    } else {
        #[allow(clippy::cast_precision_loss)]
        {
            (dpi as f32) / 160.0
        }
    }
}

/// Translates a raw Android `AInputQueue` motion action into a normalized [`InputEvent`].
#[must_use]
pub const fn translate_motion_event(
    action: i32,
    pointer_id: u32,
    x: f32,
    y: f32,
) -> Option<InputEvent> {
    match action & AMOTION_EVENT_ACTION_MASK {
        AMOTION_EVENT_ACTION_MOVE => Some(InputEvent::PointerMove { x, y, pointer_id }),
        AMOTION_EVENT_ACTION_DOWN => Some(InputEvent::PointerButton {
            button: 0,
            pressed: true,
            x,
            y,
        }),
        AMOTION_EVENT_ACTION_UP => Some(InputEvent::PointerButton {
            button: 0,
            pressed: false,
            x,
            y,
        }),
        _ => None,
    }
}

/// Coalesces consecutive [`InputEvent::PointerMove`] events inside a batch decoded from
/// `AInputQueue`, preserving order for button down/up events.
#[must_use]
pub fn coalesce_motion_batch(events: &[InputEvent]) -> Vec<InputEvent> {
    let mut out = Vec::with_capacity(events.len());
    for event in events {
        if matches!(event, InputEvent::PointerMove { .. })
            && matches!(out.last(), Some(InputEvent::PointerMove { .. }))
        {
            if let Some(last) = out.last_mut() {
                *last = *event;
            }
        } else {
            out.push(*event);
        }
    }
    out
}

/// Checks a JNI call outcome and fails closed with [`DiamUiError::PlatformInitFailed`]
/// if `ExceptionCheck()` reported a pending Java exception.
///
/// # Errors
///
/// Returns [`DiamUiError::PlatformInitFailed`] when `exception_pending` is `true`.
pub const fn jni_guard(exception_pending: bool) -> Result<(), DiamUiError> {
    if exception_pending {
        Err(DiamUiError::PlatformInitFailed)
    } else {
        Ok(())
    }
}

/// Clamps a requested Android window backdrop blur radius for `Window.setBackgroundBlurRadius`.
#[must_use]
pub const fn clamp_blur_radius_px(radius_px: i32) -> i32 {
    if radius_px < 0 {
        0
    } else if radius_px > 120 {
        120
    } else {
        radius_px
    }
}

#[cfg(target_os = "android")]
mod ffi {
    use core::ffi::c_void;

    #[repr(C)]
    pub struct ANativeWindowBuffer {
        pub width: i32,
        pub height: i32,
        pub stride: i32,
        pub format: i32,
        pub bits: *mut c_void,
        pub reserved: [u32; 6],
    }

    #[link(name = "android", kind = "dylib")]
    unsafe extern "C" {
        pub fn ANativeWindow_getWidth(window: *mut c_void) -> i32;
        pub fn ANativeWindow_getHeight(window: *mut c_void) -> i32;
        pub fn ANativeWindow_lock(
            window: *mut c_void,
            out_buffer: *mut ANativeWindowBuffer,
            in_out_dirty_bounds: *mut c_void,
        ) -> i32;
        pub fn ANativeWindow_unlockAndPost(window: *mut c_void) -> i32;
        pub fn ALooper_pollOnce(
            timeout_millis: i32,
            out_fd: *mut i32,
            out_events: *mut i32,
            out_data: *mut *mut c_void,
        ) -> i32;
        pub fn AConfiguration_getDensity(config: *mut c_void) -> i32;
    }
}

/// Android NDK window wrapper backed by `ANativeWindow`, `ALooper`, and `AConfiguration`.
#[cfg(target_os = "android")]
pub struct AndroidWindow {
    native_window: *mut core::ffi::c_void,
    config: *mut core::ffi::c_void,
    width: u32,
    height: u32,
    dpi_scale: f32,
}

#[cfg(target_os = "android")]
impl AndroidWindow {
    /// Creates an [`AndroidWindow`] wrapping optional raw `ANativeWindow` and `AConfiguration` pointers.
    #[must_use]
    pub fn new(
        native_window: *mut core::ffi::c_void,
        config: *mut core::ffi::c_void,
        width: u32,
        height: u32,
    ) -> Self {
        let mut w = Self {
            native_window,
            config,
            width,
            height,
            dpi_scale: 1.0,
        };
        w.refresh_metrics();
        w
    }

    /// Replaces the backing `ANativeWindow` pointer and refreshes cached surface dimensions.
    pub fn set_native_window(&mut self, native_window: *mut core::ffi::c_void) {
        self.native_window = native_window;
        self.refresh_metrics();
    }

    /// Returns the raw `ANativeWindow*` pointer for `VK_KHR_android_surface` creation.
    #[must_use]
    pub fn native_window_ptr(&self) -> *mut core::ffi::c_void {
        self.native_window
    }

    /// Locks the `ANativeWindow`, copies an `RGBA8` software framebuffer, and posts it.
    #[must_use]
    pub fn present_software_rgba(&self, width: u32, height: u32, rgba: &[u8]) -> bool {
        if self.native_window.is_null() || width == 0 || height == 0 {
            return false;
        }
        let mut buf = ffi::ANativeWindowBuffer {
            width: 0,
            height: 0,
            stride: 0,
            format: 0,
            bits: core::ptr::null_mut(),
            reserved: [0; 6],
        };
        // SAFETY: `self.native_window` is non-null and `buf` is a valid stack buffer.
        let lock_res = unsafe {
            ffi::ANativeWindow_lock(self.native_window, &raw mut buf, core::ptr::null_mut())
        };
        if lock_res != 0
            || buf.bits.is_null()
            || buf.width <= 0
            || buf.height <= 0
            || buf.stride <= 0
        {
            return false;
        }
        let copy_w = width.min(u32::try_from(buf.width).unwrap_or(0)) as usize;
        let copy_h = height.min(u32::try_from(buf.height).unwrap_or(0)) as usize;
        let src_stride = (width as usize).saturating_mul(4);
        let dst_stride = usize::try_from(buf.stride).unwrap_or(0).saturating_mul(4);
        let row_bytes = copy_w.saturating_mul(4);
        for y in 0..copy_h {
            let src_off = y.saturating_mul(src_stride);
            let dst_off = y.saturating_mul(dst_stride);
            if src_off.saturating_add(row_bytes) <= rgba.len() {
                // SAFETY: Both source slice and destination row bounds are checked against
                // `ANativeWindow_lock` width, height, and stride.
                unsafe {
                    let dst = buf.bits.cast::<u8>().add(dst_off);
                    core::ptr::copy_nonoverlapping(rgba.as_ptr().add(src_off), dst, row_bytes);
                }
            }
        }
        // SAFETY: Matches the successful `ANativeWindow_lock` above.
        unsafe { ffi::ANativeWindow_unlockAndPost(self.native_window) == 0 }
    }

    fn refresh_metrics(&mut self) {
        if !self.native_window.is_null() {
            // SAFETY: Caller guarantees `native_window` is a valid non-null `ANativeWindow*`.
            let w = unsafe { ffi::ANativeWindow_getWidth(self.native_window) };
            // SAFETY: Caller guarantees `native_window` is a valid non-null `ANativeWindow*`.
            let h = unsafe { ffi::ANativeWindow_getHeight(self.native_window) };
            if w > 0 && h > 0 {
                self.width = u32::try_from(w).unwrap_or(self.width);
                self.height = u32::try_from(h).unwrap_or(self.height);
            }
        }
        if !self.config.is_null() {
            // SAFETY: Caller guarantees `config` is a valid non-null `AConfiguration*`.
            let dpi = unsafe { ffi::AConfiguration_getDensity(self.config) };
            self.dpi_scale = density_to_scale(dpi);
        }
    }
}

#[cfg(target_os = "android")]
impl crate::PlatformWindow for AndroidWindow {
    fn physical_size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn dpi_scale(&self) -> f32 {
        self.dpi_scale
    }

    fn power_state(&self) -> crate::PowerState {
        crate::PowerState::Ac
    }

    fn theme_info(&self) -> crate::OsThemeInfo {
        crate::OsThemeInfo::default()
    }

    fn set_ime_cursor_rect(&mut self, _x: f32, _y: f32, _width: f32, _height: f32) {}

    fn poll_events(&mut self) -> Vec<InputEvent> {
        let mut fd: i32 = 0;
        let mut events: i32 = 0;
        let mut data: *mut core::ffi::c_void = core::ptr::null_mut();
        // SAFETY: Output pointers are valid stack locals for non-blocking `ALooper_pollOnce(0, ...)`.
        let _ = unsafe { ffi::ALooper_pollOnce(0, &mut fd, &mut events, &mut data) };
        self.refresh_metrics();
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AMOTION_EVENT_ACTION_DOWN, AMOTION_EVENT_ACTION_MOVE, AMOTION_EVENT_ACTION_UP,
        DensityBucket, clamp_blur_radius_px, coalesce_motion_batch, density_to_bucket,
        density_to_scale, jni_guard, translate_motion_event,
    };
    use crate::InputEvent;

    #[test]
    fn density_buckets_and_scale_factors() {
        assert_eq!(density_to_bucket(120), DensityBucket::Ldpi);
        assert_eq!(density_to_bucket(160), DensityBucket::Mdpi);
        assert_eq!(density_to_bucket(320), DensityBucket::Xhdpi);
        assert_eq!(density_to_bucket(480), DensityBucket::Xxhdpi);
        assert_eq!(density_to_bucket(640), DensityBucket::Xxxhdpi);
        assert!((density_to_scale(320) - 2.0).abs() < 1e-6);
        assert!((density_to_scale(0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn motion_event_translation_and_coalescing() {
        let batch = [
            translate_motion_event(AMOTION_EVENT_ACTION_MOVE, 0, 1.0, 2.0),
            translate_motion_event(AMOTION_EVENT_ACTION_MOVE, 0, 3.0, 4.0),
            translate_motion_event(AMOTION_EVENT_ACTION_DOWN, 0, 3.0, 4.0),
            translate_motion_event(AMOTION_EVENT_ACTION_UP, 0, 3.0, 4.0),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
        let coalesced = coalesce_motion_batch(&batch);
        assert_eq!(
            coalesced,
            vec![
                InputEvent::PointerMove {
                    x: 3.0,
                    y: 4.0,
                    pointer_id: 0
                },
                InputEvent::PointerButton {
                    button: 0,
                    pressed: true,
                    x: 3.0,
                    y: 4.0
                },
                InputEvent::PointerButton {
                    button: 0,
                    pressed: false,
                    x: 3.0,
                    y: 4.0
                },
            ]
        );
    }

    #[test]
    fn jni_guard_and_blur_radius_clamp() {
        assert!(jni_guard(false).is_ok());
        assert!(jni_guard(true).is_err());
        assert_eq!(clamp_blur_radius_px(-10), 0);
        assert_eq!(clamp_blur_radius_px(48), 48);
        assert_eq!(clamp_blur_radius_px(999), 120);
    }
}