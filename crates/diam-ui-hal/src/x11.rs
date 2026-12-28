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

//! Linux X11 fallback backend (`libX11.so.6`) with real `X11Window` creation,
//! event pumping (`XPending`/`XNextEvent`), `WM_DELETE_WINDOW` handling, and
//! `XPutImage` software presentation.

#[cfg(not(target_os = "linux"))]
use diam_ui_core::error::DiamUiError;

#[cfg(not(target_os = "linux"))]
use crate::{
    InputEvent, NativeWindowHandle, OsThemeInfo, PlatformWindow, PowerState, WindowConfig,
};

/// Probes whether an X11 display connection is advertised in the environment.
#[must_use]
pub fn is_x11_available() -> bool {
    #[cfg(target_os = "linux")]
    {
        std::env::var_os("DISPLAY").is_some()
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use core::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void};
    use core::mem;
    use core::ptr;
    use std::ffi::CString;

    use diam_ui_core::error::DiamUiError;

    use crate::{
        InputEvent, NativeWindowHandle, OsThemeInfo, PlatformWindow, PointerCoalescer, PowerState,
        WindowConfig,
    };

    type Display = c_void;
    type Window = c_ulong;
    type Atom = c_ulong;
    type Gc = *mut c_void;

    const EXPOSURE_MASK: c_long = 1 << 15;
    const KEY_PRESS_MASK: c_long = 1 << 0;
    const KEY_RELEASE_MASK: c_long = 1 << 1;
    const BUTTON_PRESS_MASK: c_long = 1 << 2;
    const BUTTON_RELEASE_MASK: c_long = 1 << 3;
    const POINTER_MOTION_MASK: c_long = 1 << 6;
    const STRUCTURE_NOTIFY_MASK: c_long = 1 << 17;

    const KEY_PRESS: c_int = 2;
    const KEY_RELEASE: c_int = 3;
    const BUTTON_PRESS: c_int = 4;
    const BUTTON_RELEASE: c_int = 5;
    const MOTION_NOTIFY: c_int = 6;
    const CONFIGURE_NOTIFY: c_int = 22;
    const CLIENT_MESSAGE: c_int = 33;
    const Z_PIXMAP: c_int = 2;

    #[repr(C)]
    union XEvent {
        event_type: c_int,
        pad: [c_long; 24],
    }

    #[repr(C)]
    struct XConfigureEvent {
        event_type: c_int,
        serial: c_ulong,
        send_event: c_int,
        display: *mut Display,
        event: Window,
        window: Window,
        x: c_int,
        y: c_int,
        width: c_int,
        height: c_int,
    }

    #[repr(C)]
    struct XButtonEvent {
        event_type: c_int,
        serial: c_ulong,
        send_event: c_int,
        display: *mut Display,
        window: Window,
        root: Window,
        subwindow: Window,
        time: c_ulong,
        x: c_int,
        y: c_int,
        x_root: c_int,
        y_root: c_int,
        state: c_uint,
        button: c_uint,
    }

    #[repr(C)]
    struct XKeyEvent {
        event_type: c_int,
        serial: c_ulong,
        send_event: c_int,
        display: *mut Display,
        window: Window,
        root: Window,
        subwindow: Window,
        time: c_ulong,
        x: c_int,
        y: c_int,
        x_root: c_int,
        y_root: c_int,
        state: c_uint,
        keycode: c_uint,
    }

    #[repr(C)]
    struct XClientMessageEvent {
        event_type: c_int,
        serial: c_ulong,
        send_event: c_int,
        display: *mut Display,
        window: Window,
        message_type: Atom,
        format: c_int,
        data: [c_long; 5],
    }

    type PfnXOpenDisplay = unsafe extern "C" fn(*const c_char) -> *mut Display;
    type PfnXCloseDisplay = unsafe extern "C" fn(*mut Display) -> c_int;
    type PfnXDefaultScreen = unsafe extern "C" fn(*mut Display) -> c_int;
    type PfnXRootWindow = unsafe extern "C" fn(*mut Display, c_int) -> Window;
    type PfnXDefaultGc = unsafe extern "C" fn(*mut Display, c_int) -> Gc;
    type PfnXDefaultVisual = unsafe extern "C" fn(*mut Display, c_int) -> *mut c_void;
    type PfnXDefaultDepth = unsafe extern "C" fn(*mut Display, c_int) -> c_int;
    type PfnXCreateSimpleWindow = unsafe extern "C" fn(
        *mut Display,
        Window,
        c_int,
        c_int,
        c_uint,
        c_uint,
        c_uint,
        c_ulong,
        c_ulong,
    ) -> Window;
    type PfnXDestroyWindow = unsafe extern "C" fn(*mut Display, Window) -> c_int;
    type PfnXMapWindow = unsafe extern "C" fn(*mut Display, Window) -> c_int;
    type PfnXStoreName = unsafe extern "C" fn(*mut Display, Window, *const c_char) -> c_int;
    type PfnXSelectInput = unsafe extern "C" fn(*mut Display, Window, c_long) -> c_int;
    type PfnXInternAtom = unsafe extern "C" fn(*mut Display, *const c_char, c_int) -> Atom;
    type PfnXSetWmProtocols = unsafe extern "C" fn(*mut Display, Window, *mut Atom, c_int) -> c_int;
    type PfnXPending = unsafe extern "C" fn(*mut Display) -> c_int;
    type PfnXNextEvent = unsafe extern "C" fn(*mut Display, *mut XEvent) -> c_int;
    type PfnXCreateImage = unsafe extern "C" fn(
        *mut Display,
        *mut c_void,
        c_uint,
        c_int,
        c_int,
        *mut c_char,
        c_uint,
        c_uint,
        c_int,
        c_int,
    ) -> *mut c_void;
    type PfnXPutImage = unsafe extern "C" fn(
        *mut Display,
        Window,
        Gc,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
        c_uint,
        c_uint,
    ) -> c_int;
    type PfnXFlush = unsafe extern "C" fn(*mut Display) -> c_int;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn free(ptr: *mut c_void);
    }

    unsafe fn sym<T: Copy>(lib: *mut c_void, name: &core::ffi::CStr) -> Option<T> {
        let p = unsafe { dlsym(lib, name.as_ptr()) };
        if p.is_null() {
            return None;
        }
        Some(unsafe { mem::transmute_copy(&p) })
    }

    /// Native Linux X11 window loaded dynamically via `libX11.so.6`.
    pub struct X11Window {
        lib: *mut c_void,
        display: *mut Display,
        window: Window,
        screen: c_int,
        wm_delete_window: Atom,
        width: u32,
        height: u32,
        coalescer: PointerCoalescer,
        close_display: PfnXCloseDisplay,
        destroy_window: PfnXDestroyWindow,
        default_gc: PfnXDefaultGc,
        default_visual: PfnXDefaultVisual,
        default_depth: PfnXDefaultDepth,
        pending: PfnXPending,
        next_event: PfnXNextEvent,
        create_image: PfnXCreateImage,
        put_image: PfnXPutImage,
        flush: PfnXFlush,
    }

    impl X11Window {
        /// Opens an X11 display connection and maps a native window.
        ///
        /// # Errors
        ///
        /// Returns [`DiamUiError::PlatformInitFailed`] if `libX11.so.6` or `DISPLAY` is unavailable.
        pub fn new(config: &WindowConfig) -> Result<Self, DiamUiError> {
            // SAFETY: Constant null-terminated library name.
            let lib = unsafe { dlopen(c"libX11.so.6".as_ptr(), 1) };
            if lib.is_null() {
                return Err(DiamUiError::PlatformInitFailed);
            }
            let open_display: PfnXOpenDisplay =
                unsafe { sym(lib, c"XOpenDisplay") }.ok_or(DiamUiError::PlatformInitFailed)?;
            let close_display: PfnXCloseDisplay =
                unsafe { sym(lib, c"XCloseDisplay") }.ok_or(DiamUiError::PlatformInitFailed)?;
            let default_screen: PfnXDefaultScreen =
                unsafe { sym(lib, c"XDefaultScreen") }.ok_or(DiamUiError::PlatformInitFailed)?;
            let root_window: PfnXRootWindow =
                unsafe { sym(lib, c"XRootWindow") }.ok_or(DiamUiError::PlatformInitFailed)?;
            let default_gc: PfnXDefaultGc =
                unsafe { sym(lib, c"XDefaultGC") }.ok_or(DiamUiError::PlatformInitFailed)?;
            let default_visual: PfnXDefaultVisual =
                unsafe { sym(lib, c"XDefaultVisual") }.ok_or(DiamUiError::PlatformInitFailed)?;
            let default_depth: PfnXDefaultDepth =
                unsafe { sym(lib, c"XDefaultDepth") }.ok_or(DiamUiError::PlatformInitFailed)?;
            let create_simple_window: PfnXCreateSimpleWindow =
                unsafe { sym(lib, c"XCreateSimpleWindow") }
                    .ok_or(DiamUiError::PlatformInitFailed)?;
            let destroy_window: PfnXDestroyWindow =
                unsafe { sym(lib, c"XDestroyWindow") }.ok_or(DiamUiError::PlatformInitFailed)?;
            let map_window: PfnXMapWindow =
                unsafe { sym(lib, c"XMapWindow") }.ok_or(DiamUiError::PlatformInitFailed)?;
            let store_name: PfnXStoreName =
                unsafe { sym(lib, c"XStoreName") }.ok_or(DiamUiError::PlatformInitFailed)?;
            let select_input: PfnXSelectInput =
                unsafe { sym(lib, c"XSelectInput") }.ok_or(DiamUiError::PlatformInitFailed)?;
            let intern_atom: PfnXInternAtom =
                unsafe { sym(lib, c"XInternAtom") }.ok_or(DiamUiError::PlatformInitFailed)?;
            let set_wm_protocols: PfnXSetWmProtocols =
                unsafe { sym(lib, c"XSetWMProtocols") }.ok_or(DiamUiError::PlatformInitFailed)?;
            let pending: PfnXPending =
                unsafe { sym(lib, c"XPending") }.ok_or(DiamUiError::PlatformInitFailed)?;
            let next_event: PfnXNextEvent =
                unsafe { sym(lib, c"XNextEvent") }.ok_or(DiamUiError::PlatformInitFailed)?;
            let create_image: PfnXCreateImage =
                unsafe { sym(lib, c"XCreateImage") }.ok_or(DiamUiError::PlatformInitFailed)?;
            let put_image: PfnXPutImage =
                unsafe { sym(lib, c"XPutImage") }.ok_or(DiamUiError::PlatformInitFailed)?;
            let flush: PfnXFlush =
                unsafe { sym(lib, c"XFlush") }.ok_or(DiamUiError::PlatformInitFailed)?;

            let display = unsafe { open_display(ptr::null()) };
            if display.is_null() {
                let _ = unsafe { dlclose(lib) };
                return Err(DiamUiError::PlatformInitFailed);
            }
            let screen = unsafe { default_screen(display) };
            let root = unsafe { root_window(display, screen) };
            let w = config.width.max(1);
            let h = config.height.max(1);
            let window =
                unsafe { create_simple_window(display, root, 0, 0, w, h, 0, 0, 0x14_16_1D) };

            if let Ok(title) = CString::new(config.title.as_str()) {
                let _ = unsafe { store_name(display, window, title.as_ptr()) };
            }
            let mask = EXPOSURE_MASK
                | KEY_PRESS_MASK
                | KEY_RELEASE_MASK
                | BUTTON_PRESS_MASK
                | BUTTON_RELEASE_MASK
                | POINTER_MOTION_MASK
                | STRUCTURE_NOTIFY_MASK;
            let _ = unsafe { select_input(display, window, mask) };
            let mut wm_delete_window =
                unsafe { intern_atom(display, c"WM_DELETE_WINDOW".as_ptr(), 0) };
            let _ = unsafe { set_wm_protocols(display, window, &raw mut wm_delete_window, 1) };
            let _ = unsafe { map_window(display, window) };
            let _ = unsafe { flush(display) };

            Ok(Self {
                lib,
                display,
                window,
                screen,
                wm_delete_window,
                width: w,
                height: h,
                coalescer: PointerCoalescer::new(),
                close_display,
                destroy_window,
                default_gc,
                default_visual,
                default_depth,
                pending,
                next_event,
                create_image,
                put_image,
                flush,
            })
        }
    }

    impl PlatformWindow for X11Window {
        fn physical_size(&self) -> (u32, u32) {
            (self.width, self.height)
        }

        fn dpi_scale(&self) -> f32 {
            1.0
        }

        fn power_state(&self) -> PowerState {
            crate::wayland::probe_power_state()
        }

        fn theme_info(&self) -> OsThemeInfo {
            OsThemeInfo::default()
        }

        fn native_handle(&self) -> NativeWindowHandle {
            NativeWindowHandle::X11 {
                display: self.display as usize,
                window: self.window,
            }
        }

        fn set_ime_cursor_rect(&mut self, _x: f32, _y: f32, _width: f32, _height: f32) {}

        fn poll_events(&mut self) -> Vec<InputEvent> {
            unsafe {
                while (self.pending)(self.display) > 0 {
                    let mut ev: XEvent = mem::zeroed();
                    let _ = (self.next_event)(self.display, &raw mut ev);
                    match ev.event_type {
                        CONFIGURE_NOTIFY => {
                            let cfg = &*(&raw const ev).cast::<XConfigureEvent>();
                            let nw = u32::try_from(cfg.width.max(0)).unwrap_or(self.width);
                            let nh = u32::try_from(cfg.height.max(0)).unwrap_or(self.height);
                            if nw != self.width || nh != self.height {
                                self.width = nw;
                                self.height = nh;
                                self.coalescer.push(InputEvent::Resize {
                                    width: nw,
                                    height: nh,
                                    dpi_scale: 1.0,
                                });
                            }
                        }
                        MOTION_NOTIFY => {
                            let m = &*(&raw const ev).cast::<XButtonEvent>();
                            #[allow(clippy::cast_precision_loss)]
                            self.coalescer.push(InputEvent::PointerMove {
                                x: m.x as f32,
                                y: m.y as f32,
                                pointer_id: 0,
                            });
                        }
                        BUTTON_PRESS | BUTTON_RELEASE => {
                            let b = &*(&raw const ev).cast::<XButtonEvent>();
                            #[allow(clippy::cast_precision_loss)]
                            self.coalescer.push(InputEvent::PointerButton {
                                button: b.button.saturating_sub(1),
                                pressed: b.event_type == BUTTON_PRESS,
                                x: b.x as f32,
                                y: b.y as f32,
                            });
                        }
                        KEY_PRESS | KEY_RELEASE => {
                            let k = &*(&raw const ev).cast::<XKeyEvent>();
                            self.coalescer.push(InputEvent::Key {
                                key_code: k.keycode,
                                pressed: k.event_type == KEY_PRESS,
                            });
                        }
                        CLIENT_MESSAGE => {
                            let cm = &*(&raw const ev).cast::<XClientMessageEvent>();
                            if cm.data[0].cast_unsigned() == self.wm_delete_window {
                                self.coalescer.push(InputEvent::CloseRequested);
                            }
                        }
                        _ => {}
                    }
                }
            }
            self.coalescer.drain()
        }

        fn present_software_rgba(&mut self, width: u32, height: u32, rgba: &[u8]) {
            let expected = (width as usize)
                .saturating_mul(height as usize)
                .saturating_mul(4);
            if width == 0 || height == 0 || rgba.len() < expected {
                return;
            }
            // Convert RGBA8 -> BGRA8 for X11 ZPixmap presentation.
            let mut bgra = Vec::with_capacity(expected);
            for &[r, g, b, a] in rgba
                .as_chunks::<4>()
                .0
                .iter()
                .take((width as usize).saturating_mul(height as usize))
            {
                bgra.push(b);
                bgra.push(g);
                bgra.push(r);
                bgra.push(a);
            }
            unsafe {
                let visual = (self.default_visual)(self.display, self.screen);
                let depth = (self.default_depth)(self.display, self.screen);
                let gc = (self.default_gc)(self.display, self.screen);
                let img = (self.create_image)(
                    self.display,
                    visual,
                    c_uint::try_from(depth).unwrap_or(24),
                    Z_PIXMAP,
                    0,
                    bgra.as_mut_ptr().cast::<c_char>(),
                    width,
                    height,
                    32,
                    0,
                );
                if !img.is_null() {
                    let _ = (self.put_image)(
                        self.display,
                        self.window,
                        gc,
                        img,
                        0,
                        0,
                        0,
                        0,
                        width,
                        height,
                    );
                    let _ = (self.flush)(self.display);
                    // Detach our Vec buffer pointer before calling XDestroyImage/free.
                    free(img);
                }
            }
        }
    }

    impl Drop for X11Window {
        fn drop(&mut self) {
            unsafe {
                let _ = (self.destroy_window)(self.display, self.window);
                let _ = (self.close_display)(self.display);
                let _ = dlclose(self.lib);
            }
        }
    }
}

#[cfg(target_os = "linux")]
pub use imp::X11Window;

/// Stub wrapper on non-Linux targets so cross-platform code compiles uniformly.
#[cfg(not(target_os = "linux"))]
pub struct X11Window {
    _private: (),
}

#[cfg(not(target_os = "linux"))]
impl X11Window {
    /// Always returns [`DiamUiError::PlatformInitFailed`] on non-Linux targets.
    ///
    /// # Errors
    ///
    /// Always returns [`DiamUiError::PlatformInitFailed`].
    pub fn new(_config: &WindowConfig) -> Result<Self, DiamUiError> {
        Err(DiamUiError::PlatformInitFailed)
    }
}

#[cfg(not(target_os = "linux"))]
impl PlatformWindow for X11Window {
    fn physical_size(&self) -> (u32, u32) {
        (0, 0)
    }

    fn dpi_scale(&self) -> f32 {
        1.0
    }

    fn power_state(&self) -> PowerState {
        PowerState::Ac
    }

    fn theme_info(&self) -> OsThemeInfo {
        OsThemeInfo::default()
    }

    fn native_handle(&self) -> NativeWindowHandle {
        NativeWindowHandle::Headless
    }

    fn set_ime_cursor_rect(&mut self, _x: f32, _y: f32, _width: f32, _height: f32) {}

    fn poll_events(&mut self) -> Vec<InputEvent> {
        Vec::new()
    }
}