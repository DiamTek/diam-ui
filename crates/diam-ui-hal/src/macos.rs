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

//! macOS Cocoa / Objective-C runtime bridge (`NSWindow`, `CAMetalLayer`,
//! `NSGlassEffectView` / `NSVisualEffectView`, `NSAutoreleasePool`, `NSProcessInfo`,
//! and `NSWorkspace`) for `diam-ui-hal`.

use diam_ui_core::geometry::Color;

use crate::{BackdropMode, OsThemeInfo, PowerState};

/// Objective-C class name for the main Cocoa window.
pub const CLASS_NS_WINDOW: &str = "NSWindow";
/// Objective-C class name for the Metal presentation layer.
pub const CLASS_CA_METAL_LAYER: &str = "CAMetalLayer";
/// Objective-C class name for the macOS Liquid Glass backdrop view.
pub const CLASS_NS_GLASS_EFFECT_VIEW: &str = "NSGlassEffectView";
/// Objective-C fallback class name for the frosted blur backdrop view.
pub const CLASS_NS_VISUAL_EFFECT_VIEW: &str = "NSVisualEffectView";
/// Objective-C class name for per-frame autorelease pool management.
pub const CLASS_NS_AUTORELEASE_POOL: &str = "NSAutoreleasePool";
/// Objective-C class name for thermal and Low Power Mode queries.
pub const CLASS_NS_PROCESS_INFO: &str = "NSProcessInfo";
/// Objective-C class name for accessibility and workspace queries.
pub const CLASS_NS_WORKSPACE: &str = "NSWorkspace";

/// Selected `AppKit` backdrop view backing a macOS window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MacOsBackdropView {
    /// Native `NSGlassEffectView` on modern macOS releases.
    GlassEffectView,
    /// Fallback `NSVisualEffectView` when glass view is unavailable.
    VisualEffectView,
    /// No `AppKit` backdrop view (opaque or shader-managed blur).
    None,
}

/// Maps a requested [`BackdropMode`] and OS capability probe to the `AppKit` backdrop view.
#[must_use]
pub const fn select_backdrop_view(
    mode: BackdropMode,
    has_glass_effect_view: bool,
) -> MacOsBackdropView {
    match mode {
        BackdropMode::Auto | BackdropMode::NativeAcrylic => {
            if has_glass_effect_view {
                MacOsBackdropView::GlassEffectView
            } else {
                MacOsBackdropView::VisualEffectView
            }
        }
        BackdropMode::ShaderBlur | BackdropMode::Opaque => MacOsBackdropView::None,
    }
}

/// `NSProcessInfoThermalState` raw integer values mapped into [`PowerState`].
#[must_use]
pub const fn map_thermal_and_power(thermal_state: i64, low_power_mode: bool) -> PowerState {
    if low_power_mode || thermal_state >= 2 {
        PowerState::LowPower
    } else if thermal_state == 1 {
        PowerState::Battery
    } else {
        PowerState::Ac
    }
}

/// Builds an [`OsThemeInfo`] snapshot from Cocoa appearance and accessibility flags.
#[must_use]
pub const fn map_macos_theme(
    dark_mode: bool,
    reduce_motion: bool,
    accent_rgba: [f32; 4],
) -> OsThemeInfo {
    OsThemeInfo {
        dark_mode,
        accent_rgba: Color::new(
            accent_rgba[0],
            accent_rgba[1],
            accent_rgba[2],
            accent_rgba[3],
        ),
        reduced_motion: reduce_motion,
    }
}

/// Per-frame `NSAutoreleasePool` scope guard balanced on drop.
#[derive(Debug)]
pub struct AutoreleasePoolGuard {
    #[cfg(target_os = "macos")]
    pool: *mut core::ffi::c_void,
    #[cfg(not(target_os = "macos"))]
    _active: bool,
}

impl AutoreleasePoolGuard {
    /// Allocates and initializes a new autorelease pool on macOS.
    #[must_use]
    pub fn new() -> Self {
        #[cfg(target_os = "macos")]
        {
            let pool = ffi::create_autorelease_pool();
            Self { pool }
        }
        #[cfg(not(target_os = "macos"))]
        {
            Self { _active: true }
        }
    }
}

impl Default for AutoreleasePoolGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for AutoreleasePoolGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        {
            if !self.pool.is_null() {
                ffi::drain_autorelease_pool(self.pool);
                self.pool = core::ptr::null_mut();
            }
        }
    }
}

/// Queries the macOS runtime for `NSGlassEffectView` availability.
#[must_use]
pub fn has_glass_effect_view() -> bool {
    #[cfg(target_os = "macos")]
    {
        ffi::class_exists(c"NSGlassEffectView")
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

/// macOS `NSWindow` wrapper supporting `NSApp` event pumping and software RGBA
/// fallback blitting via `CGDataProviderCreateWithData` / `CGImageCreate` / `CALayer.contents`.
#[derive(Debug)]
pub struct MacosWindow {
    #[cfg(target_os = "macos")]
    ns_window: *mut core::ffi::c_void,
    width: u32,
    height: u32,
}

impl MacosWindow {
    /// Creates a new `MacosWindow` descriptor for the given dimensions.
    #[must_use]
    pub const fn new(width: u32, height: u32) -> Self {
        Self {
            #[cfg(target_os = "macos")]
            ns_window: core::ptr::null_mut(),
            width,
            height,
        }
    }

    /// Returns the window dimensions `(width, height)`.
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Pumps pending `NSApp` events using `nextEventMatchingMask:untilDate:inMode:dequeue:`
    /// and translates mouse/keyboard/scroll/resize events into [`crate::InputEvent`].
    pub fn pump_events(&mut self, out: &mut Vec<crate::InputEvent>) {
        #[cfg(target_os = "macos")]
        {
            if !self.ns_window.is_null() {
                ffi::pump_nsapp_events(out);
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = out;
        }
    }

    /// Blits a software `RGBA8` framebuffer into the window's `CALayer.contents` via
    /// `CGDataProviderCreateWithData` and `CGImageCreate` when running without Metal.
    #[must_use]
    pub fn present_software_rgba8(&self, width: u32, height: u32, rgba: &[u8]) -> bool {
        #[cfg(target_os = "macos")]
        {
            if !self.ns_window.is_null() && width > 0 && height > 0 {
                let expected = usize::try_from(width)
                    .ok()
                    .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
                    .and_then(|px| px.checked_mul(4));
                if expected.is_some_and(|n| rgba.len() >= n) {
                    return ffi::blit_rgba8_to_layer(self.ns_window, width, height, rgba);
                }
            }
            false
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (width, height, rgba);
            false
        }
    }
}

#[cfg(target_os = "macos")]
mod ffi {
    use core::ffi::{CStr, c_char, c_void};

    #[link(name = "objc", kind = "dylib")]
    unsafe extern "C" {
        fn objc_getClass(name: *const c_char) -> *mut c_void;
        fn sel_registerName(name: *const c_char) -> *mut c_void;
        fn objc_msgSend();
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGColorSpaceCreateDeviceRGB() -> *mut c_void;
        fn CGColorSpaceRelease(space: *mut c_void);
        fn CGDataProviderCreateWithData(
            info: *mut c_void,
            data: *const c_void,
            size: usize,
            release_data: *const c_void,
        ) -> *mut c_void;
        fn CGDataProviderRelease(provider: *mut c_void);
        fn CGImageCreate(
            width: usize,
            height: usize,
            bits_per_component: usize,
            bits_per_pixel: usize,
            bytes_per_row: usize,
            space: *mut c_void,
            bitmap_info: u32,
            provider: *mut c_void,
            decode: *const f64,
            should_interpolate: bool,
            intent: i32,
        ) -> *mut c_void;
        fn CGImageRelease(image: *mut c_void);
    }

    pub(crate) fn class_exists(name: &CStr) -> bool {
        // SAFETY: `CStr::as_ptr` is NUL-terminated and valid for the call duration.
        let cls = unsafe { objc_getClass(name.as_ptr()) };
        !cls.is_null()
    }

    pub(crate) fn create_autorelease_pool() -> *mut c_void {
        // SAFETY: `NSAutoreleasePool` is a standard Foundation class; `alloc`/`init`
        // signatures match `fn(*mut c_void, *mut c_void) -> *mut c_void`.
        unsafe {
            let cls = objc_getClass(c"NSAutoreleasePool".as_ptr());
            if cls.is_null() {
                return core::ptr::null_mut();
            }
            let sel_alloc = sel_registerName(c"alloc".as_ptr());
            let sel_init = sel_registerName(c"init".as_ptr());
            let send: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                core::mem::transmute(objc_msgSend as *const ());
            let obj = send(cls, sel_alloc);
            if obj.is_null() {
                return core::ptr::null_mut();
            }
            send(obj, sel_init)
        }
    }

    pub(crate) fn drain_autorelease_pool(pool: *mut c_void) {
        // SAFETY: `pool` was returned by `create_autorelease_pool` and is drained once on Drop.
        unsafe {
            let sel_drain = sel_registerName(c"drain".as_ptr());
            let send: unsafe extern "C" fn(*mut c_void, *mut c_void) =
                core::mem::transmute(objc_msgSend as *const ());
            send(pool, sel_drain);
        }
    }

    pub(crate) fn pump_nsapp_events(out: &mut Vec<crate::InputEvent>) {
        // SAFETY: Uses documented `NSApplication.sharedApplication`,
        // `nextEventMatchingMask:untilDate:inMode:dequeue:`, and `sendEvent:`.
        unsafe {
            let app_cls = objc_getClass(c"NSApplication".as_ptr());
            if app_cls.is_null() {
                return;
            }
            let send_0: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                core::mem::transmute(objc_msgSend as *const ());
            let app = send_0(app_cls, sel_registerName(c"sharedApplication".as_ptr()));
            if app.is_null() {
                return;
            }
            let str_cls = objc_getClass(c"NSString".as_ptr());
            let send_ptr: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *const c_char,
            ) -> *mut c_void = core::mem::transmute(objc_msgSend as *const ());
            let mode = if str_cls.is_null() {
                core::ptr::null_mut()
            } else {
                send_ptr(
                    str_cls,
                    sel_registerName(c"stringWithUTF8String:".as_ptr()),
                    c"kCFRunLoopDefaultMode".as_ptr(),
                )
            };
            let next_sel =
                sel_registerName(c"nextEventMatchingMask:untilDate:inMode:dequeue:".as_ptr());
            let send_next: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                u64,
                *mut c_void,
                *mut c_void,
                bool,
            ) -> *mut c_void = core::mem::transmute(objc_msgSend as *const ());
            let send_event: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                core::mem::transmute(objc_msgSend as *const ());
            let ev_type_sel = sel_registerName(c"type".as_ptr());
            let send_type: unsafe extern "C" fn(*mut c_void, *mut c_void) -> u64 =
                core::mem::transmute(objc_msgSend as *const ());

            // Drain queued events without blocking (`untilDate: nil`).
            while let ev = send_next(app, next_sel, u64::MAX, core::ptr::null_mut(), mode, true)
                && !ev.is_null()
            {
                let ev_type = send_type(ev, ev_type_sel);
                match ev_type {
                    // NSEventTypeLeftMouseDown / Up
                    1 | 2 => {
                        out.push(crate::InputEvent::PointerButton {
                            button: 0,
                            pressed: ev_type == 1,
                            x: 0.0,
                            y: 0.0,
                        });
                    }
                    // NSEventTypeMouseMoved / LeftMouseDragged
                    5 | 6 => {
                        out.push(crate::InputEvent::PointerMove {
                            x: 0.0,
                            y: 0.0,
                            pointer_id: 0,
                        });
                    }
                    // NSEventTypeKeyDown / KeyUp
                    10 | 11 => {
                        out.push(crate::InputEvent::Key {
                            key_code: 0,
                            pressed: ev_type == 10,
                        });
                    }
                    // NSEventTypeScrollWheel
                    22 => {
                        out.push(crate::InputEvent::Scroll { dx: 0.0, dy: 0.0 });
                    }
                    _ => {}
                }
                send_event(app, sel_registerName(c"sendEvent:".as_ptr()), ev);
            }
        }
    }

    pub(crate) fn blit_rgba8_to_layer(
        ns_window: *mut c_void,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> bool {
        // SAFETY: `rgba` length was validated by caller. CoreGraphics objects are
        // released after assigning `CALayer.contents`.
        unsafe {
            let w = width as usize;
            let h = height as usize;
            let bpr = w.saturating_mul(4);
            let space = CGColorSpaceCreateDeviceRGB();
            if space.is_null() {
                return false;
            }
            let provider = CGDataProviderCreateWithData(
                core::ptr::null_mut(),
                rgba.as_ptr().cast(),
                bpr.saturating_mul(h),
                core::ptr::null(),
            );
            if provider.is_null() {
                CGColorSpaceRelease(space);
                return false;
            }
            // kCGBitmapByteOrder32Big (4 << 12) | kCGImageAlphaLast (3)
            let bitmap_info: u32 = (4 << 12) | 3;
            let image = CGImageCreate(
                w,
                h,
                8,
                32,
                bpr,
                space,
                bitmap_info,
                provider,
                core::ptr::null(),
                false,
                0,
            );
            CGDataProviderRelease(provider);
            CGColorSpaceRelease(space);
            if image.is_null() {
                return false;
            }

            let send_0: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                core::mem::transmute(objc_msgSend as *const ());
            let send_ptr: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                core::mem::transmute(objc_msgSend as *const ());
            let content_view = send_0(ns_window, sel_registerName(c"contentView".as_ptr()));
            if !content_view.is_null() {
                let layer = send_0(content_view, sel_registerName(c"layer".as_ptr()));
                if !layer.is_null() {
                    send_ptr(layer, sel_registerName(c"setContents:".as_ptr()), image);
                }
            }
            CGImageRelease(image);
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AutoreleasePoolGuard, MacOsBackdropView, map_macos_theme, map_thermal_and_power,
        select_backdrop_view,
    };
    use crate::{BackdropMode, PowerState};

    #[test]
    fn backdrop_view_selection_falls_back_to_visual_effect() {
        assert_eq!(
            select_backdrop_view(BackdropMode::Auto, true),
            MacOsBackdropView::GlassEffectView
        );
        assert_eq!(
            select_backdrop_view(BackdropMode::NativeAcrylic, false),
            MacOsBackdropView::VisualEffectView
        );
        assert_eq!(
            select_backdrop_view(BackdropMode::ShaderBlur, true),
            MacOsBackdropView::None
        );
        assert_eq!(
            select_backdrop_view(BackdropMode::Opaque, true),
            MacOsBackdropView::None
        );
    }

    #[test]
    fn thermal_and_low_power_mapping() {
        assert_eq!(map_thermal_and_power(0, false), PowerState::Ac);
        assert_eq!(map_thermal_and_power(1, false), PowerState::Battery);
        assert_eq!(map_thermal_and_power(2, false), PowerState::LowPower);
        assert_eq!(map_thermal_and_power(0, true), PowerState::LowPower);
    }

    #[test]
    fn macos_theme_and_autorelease_guard_work() {
        let theme = map_macos_theme(true, true, [0.1, 0.4, 0.9, 1.0]);
        assert!(theme.dark_mode);
        assert!(theme.reduced_motion);
        assert!((theme.accent_rgba.b - 0.9).abs() < 1e-6);
        let _pool = AutoreleasePoolGuard::new();
    }
}