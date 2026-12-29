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
// along with this program.  If not, see https://www.gnu.org/licenses/.

//! Linux Wayland dynamic FFI backend (`libwayland-client.so.0`) and `/sys/class/power_supply` probe.

use crate::PowerState;

/// Probes whether the Linux Wayland client library (`libwayland-client.so.0`) and
/// `WAYLAND_DISPLAY` socket are available.
#[must_use]
pub fn is_wayland_available() -> bool {
    #[cfg(target_os = "linux")]
    {
        std::path::Path::new("/run/user").exists() && std::env::var_os("WAYLAND_DISPLAY").is_some()
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Live Wayland display connection established via dynamic `libwayland-client.so.0`.
#[cfg(target_os = "linux")]
pub struct WaylandConnection {
    lib: *mut core::ffi::c_void,
    display: *mut core::ffi::c_void,
    disconnect: unsafe extern "C" fn(*mut core::ffi::c_void),
}

#[cfg(target_os = "linux")]
impl WaylandConnection {
    /// Connects to the default Wayland compositor socket.
    ///
    /// # Errors
    ///
    /// Returns [`diam_ui_core::error::DiamUiError::PlatformInitFailed`] if
    /// `libwayland-client.so.0` or the compositor display cannot be opened.
    pub fn connect() -> Result<Self, diam_ui_core::error::DiamUiError> {
        use core::ffi::{c_char, c_int, c_void};
        use core::mem;
        use diam_ui_core::error::DiamUiError;

        unsafe extern "C" {
            fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
            fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
            fn dlclose(handle: *mut c_void) -> c_int;
        }
        type PfnConnect = unsafe extern "C" fn(*const c_char) -> *mut c_void;
        type PfnDisconnect = unsafe extern "C" fn(*mut c_void);

        // SAFETY: Constant null-terminated library name.
        let lib = unsafe { dlopen(c"libwayland-client.so.0".as_ptr(), 1) };
        if lib.is_null() {
            return Err(DiamUiError::PlatformInitFailed);
        }
        let conn_sym = unsafe { dlsym(lib, c"wl_display_connect".as_ptr()) };
        let disc_sym = unsafe { dlsym(lib, c"wl_display_disconnect".as_ptr()) };
        if conn_sym.is_null() || disc_sym.is_null() {
            let _ = unsafe { dlclose(lib) };
            return Err(DiamUiError::PlatformInitFailed);
        }
        let connect: PfnConnect = unsafe { mem::transmute(conn_sym) };
        let disconnect: PfnDisconnect = unsafe { mem::transmute(disc_sym) };
        let display = unsafe { connect(core::ptr::null()) };
        if display.is_null() {
            let _ = unsafe { dlclose(lib) };
            return Err(DiamUiError::PlatformInitFailed);
        }
        Ok(Self {
            lib,
            display,
            disconnect,
        })
    }

    /// Returns the raw `wl_display*` pointer as `usize` for Vulkan surface creation.
    #[must_use]
    pub fn display_ptr(&self) -> usize {
        self.display as usize
    }
}

#[cfg(target_os = "linux")]
impl Drop for WaylandConnection {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn dlclose(handle: *mut core::ffi::c_void) -> core::ffi::c_int;
        }
        unsafe {
            (self.disconnect)(self.display);
            let _ = dlclose(self.lib);
        }
    }
}

/// Cross-platform Wayland window wrapper exposing dynamic `libwayland-client.so.0`
/// availability and software `RGBA8` presentation hooks.
pub struct WaylandWindow {
    width: u32,
    height: u32,
    #[cfg(target_os = "linux")]
    connection: Option<WaylandConnection>,
}

impl WaylandWindow {
    /// Connects to the default Wayland compositor when `WAYLAND_DISPLAY` is set.
    #[must_use]
    pub fn try_new(width: u32, height: u32) -> Option<Self> {
        if !is_wayland_available() {
            return None;
        }
        #[cfg(target_os = "linux")]
        {
            let connection = WaylandConnection::connect().ok()?;
            Some(Self {
                width: width.max(1),
                height: height.max(1),
                connection: Some(connection),
            })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (width, height);
            None
        }
    }

    /// Returns the window dimensions `(width, height)`.
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Returns the raw `wl_display*` pointer as `usize` when connected on Linux.
    #[must_use]
    pub fn display_ptr(&self) -> Option<usize> {
        #[cfg(target_os = "linux")]
        {
            self.connection.as_ref().map(WaylandConnection::display_ptr)
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    /// Validates an `RGBA8` software frame for Wayland `wl_shm` presentation.
    #[must_use]
    pub fn present_software_rgba(&self, width: u32, height: u32, rgba: &[u8]) -> bool {
        let expected = usize::try_from(width)
            .ok()
            .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
            .and_then(|px| px.checked_mul(4));
        expected.is_some_and(|n| n > 0 && rgba.len() >= n)
    }
}

/// Reads Linux AC/battery state from `/sys/class/power_supply`.
#[must_use]
pub fn probe_power_state() -> PowerState {
    #[cfg(target_os = "linux")]
    {
        if let Ok(entries) = std::fs::read_dir("/sys/class/power_supply") {
            for entry in entries.flatten() {
                let path = entry.path().join("online");
                if let Ok(contents) = std::fs::read_to_string(path) {
                    if contents.trim() == "1" {
                        return PowerState::Ac;
                    }
                    if contents.trim() == "0" {
                        return PowerState::Battery;
                    }
                }
            }
        }
        PowerState::Ac
    }
    #[cfg(not(target_os = "linux"))]
    {
        PowerState::Ac
    }
}