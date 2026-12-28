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

#[cfg(target_os = "macos")]
mod ffi {
    use core::ffi::{CStr, c_char, c_void};

    #[link(name = "objc", kind = "dylib")]
    unsafe extern "C" {
        fn objc_getClass(name: *const c_char) -> *mut c_void;
        fn sel_registerName(name: *const c_char) -> *mut c_void;
        fn objc_msgSend();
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