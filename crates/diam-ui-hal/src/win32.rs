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

//! Windows Win32/DWM dynamic FFI backend (`kernel32.dll`, `user32.dll`, `dwmapi.dll`, `gdi32.dll`).

#[cfg(not(target_os = "windows"))]
use diam_ui_core::error::DiamUiError;

#[cfg(target_os = "windows")]
use crate::{
    BackdropMode, InputEvent, NativeWindowHandle, OsThemeInfo, PlatformWindow, PointerCoalescer,
    PowerState, WindowConfig,
};
#[cfg(not(target_os = "windows"))]
use crate::{OsThemeInfo, PowerState, WindowConfig};

/// Custom Win32 wake message posted by [`Win32DispatcherWakeup`] to unblock `GetMessageW`.
pub const WM_DIAM_UI_WAKE: u32 = 0x8001;

/// Encodes a Rust UTF-8 string into a null-terminated UTF-16 buffer for Win32 `*W` APIs.
#[must_use]
pub fn encode_utf16_null(text: &str) -> Vec<u16> {
    let mut buf: Vec<u16> = text.encode_utf16().collect();
    buf.push(0);
    buf
}

#[cfg(target_os = "windows")]
mod imp {
    use core::ffi::c_void;
    use core::ptr;

    use diam_ui_core::error::DiamUiError;

    use super::{
        BackdropMode, InputEvent, NativeWindowHandle, OsThemeInfo, PlatformWindow,
        PointerCoalescer, PowerState, WM_DIAM_UI_WAKE, WindowConfig, encode_utf16_null,
    };

    type Hwnd = *mut c_void;
    type Hinstance = *mut c_void;
    type Hdc = *mut c_void;
    type Lresult = isize;
    type Wparam = usize;
    type Lparam = isize;
    type WndProcFn = unsafe extern "system" fn(Hwnd, u32, Wparam, Lparam) -> Lresult;

    const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
    const WS_VISIBLE: u32 = 0x1000_0000;
    const WS_POPUP: u32 = 0x8000_0000;
    const WS_EX_NOREDIRECTIONBITMAP: u32 = 0x0020_0000;
    const CW_USEDEFAULT: i32 = i32::MIN;
    const PM_REMOVE: u32 = 0x0001;

    const WM_DESTROY: u32 = 0x0002;
    const WM_SIZE: u32 = 0x0005;
    const WM_PAINT: u32 = 0x000F;
    const WM_CLOSE: u32 = 0x0010;
    const WM_SETTINGCHANGE: u32 = 0x001A;
    const WM_KEYDOWN: u32 = 0x0100;
    const WM_KEYUP: u32 = 0x0101;
    const WM_MOUSEMOVE: u32 = 0x0200;
    const WM_LBUTTONDOWN: u32 = 0x0201;
    const WM_LBUTTONUP: u32 = 0x0202;
    const WM_RBUTTONDOWN: u32 = 0x0204;
    const WM_RBUTTONUP: u32 = 0x0205;
    const WM_MBUTTONDOWN: u32 = 0x0207;
    const WM_MBUTTONUP: u32 = 0x0208;
    const WM_MOUSEWHEEL: u32 = 0x020A;
    const WM_DPICHANGED: u32 = 0x02E0;
    const GWLP_USERDATA: i32 = -21;

    const DWMWA_USE_IMMERSIVE_DARK_MODE: u32 = 20;
    const DWMWA_SYSTEMBACKDROP_TYPE: u32 = 38;
    const DWMSBT_MAINWINDOW: i32 = 2; // Mica
    const DWMSBT_TRANSIENTWINDOW: i32 = 3; // Acrylic
    const DWM_BB_ENABLE: u32 = 0x0000_0001;
    const DWM_BB_BLURREGION: u32 = 0x0000_0002;

    const SPI_GETCLIENTAREAANIMATIONS: u32 = 0x1042;
    const DIB_RGB_COLORS: u32 = 0;
    const SRCCOPY: u32 = 0x00CC_0020;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct SystemPowerStatus {
        ac_line_status: u8,
        battery_flag: u8,
        battery_life_percent: u8,
        system_status_flag: u8,
        battery_life_time: u32,
        battery_full_life_time: u32,
    }

    #[repr(C)]
    struct WndClassExW {
        cb_size: u32,
        style: u32,
        lpfn_wnd_proc: Option<WndProcFn>,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: Hinstance,
        h_icon: *mut c_void,
        h_cursor: *mut c_void,
        hbr_background: *mut c_void,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
        h_icon_sm: *mut c_void,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct PointW {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Msg {
        hwnd: Hwnd,
        message: u32,
        w_param: Wparam,
        l_param: Lparam,
        time: u32,
        pt: PointW,
        l_private: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Margins {
        cx_left_width: i32,
        cx_right_width: i32,
        cy_top_height: i32,
        cy_bottom_height: i32,
    }

    #[repr(C)]
    struct DwmBlurBehind {
        dw_flags: u32,
        f_enable: i32,
        h_rgn_blur: *mut c_void,
        f_transition_on_maximized: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    #[allow(clippy::struct_field_names)]
    struct BitmapInfoHeader {
        bi_size: u32,
        bi_width: i32,
        bi_height: i32,
        bi_planes: u16,
        bi_bit_count: u16,
        bi_compression: u32,
        bi_size_image: u32,
        bi_x_pels_per_meter: i32,
        bi_y_pels_per_meter: i32,
        bi_clr_used: u32,
        bi_clr_important: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct BitmapInfo {
        bmi_header: BitmapInfoHeader,
        bmi_colors: [u32; 1],
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
        fn GetModuleHandleW(lp_module_name: *const u16) -> Hinstance;
        fn GetSystemPowerStatus(lp_system_power_status: *mut SystemPowerStatus) -> i32;
        fn RegisterClassExW(lpwcx: *const WndClassExW) -> u16;
        fn CreateWindowExW(
            dw_ex_style: u32,
            lp_class_name: *const u16,
            lp_window_name: *const u16,
            dw_style: u32,
            x: i32,
            y: i32,
            n_width: i32,
            n_height: i32,
            h_wnd_parent: Hwnd,
            h_menu: *mut c_void,
            h_instance: Hinstance,
            lp_param: *mut c_void,
        ) -> Hwnd;
        fn DestroyWindow(hwnd: Hwnd) -> i32;
        fn DefWindowProcW(hwnd: Hwnd, msg: u32, w_param: Wparam, l_param: Lparam) -> Lresult;
        fn PeekMessageW(
            lp_msg: *mut Msg,
            hwnd: Hwnd,
            w_msg_filter_min: u32,
            w_msg_filter_max: u32,
            w_remove_msg: u32,
        ) -> i32;
        fn TranslateMessage(lp_msg: *const Msg) -> i32;
        fn DispatchMessageW(lp_msg: *const Msg) -> Lresult;
        fn PostMessageW(hwnd: Hwnd, msg: u32, w_param: Wparam, l_param: Lparam) -> i32;
        fn SetWindowLongPtrW(hwnd: Hwnd, n_index: i32, dw_new_long: isize) -> isize;
        fn GetWindowLongPtrW(hwnd: Hwnd, n_index: i32) -> isize;
        fn GetDpiForWindow(hwnd: Hwnd) -> u32;
        fn GetDC(hwnd: Hwnd) -> Hdc;
        fn ReleaseDC(hwnd: Hwnd, hdc: Hdc) -> i32;
        fn ValidateRect(hwnd: Hwnd, lp_rect: *const c_void) -> i32;
    }

    struct WindowSharedState {
        width: u32,
        height: u32,
        dpi_scale: f32,
        theme: OsThemeInfo,
        coalescer: PointerCoalescer,
        close_requested: bool,
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss
    )]
    unsafe extern "system" fn wnd_proc(
        hwnd: Hwnd,
        msg: u32,
        w_param: Wparam,
        l_param: Lparam,
    ) -> Lresult {
        // SAFETY: Pointer is installed in `Win32Window::new` and cleared before `DestroyWindow`.
        let state_ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut WindowSharedState;
        if let Some(state) = unsafe { state_ptr.as_mut() } {
            match msg {
                WM_SIZE => {
                    let w = (l_param as usize & 0xFFFF) as u32;
                    let h = ((l_param as usize >> 16) & 0xFFFF) as u32;
                    state.width = w;
                    state.height = h;
                    state.coalescer.push(InputEvent::Resize {
                        width: w,
                        height: h,
                        dpi_scale: state.dpi_scale,
                    });
                    return 0;
                }
                WM_DPICHANGED => {
                    let dpi = (w_param & 0xFFFF) as u32;
                    if dpi > 0 {
                        state.dpi_scale = dpi as f32 / 96.0;
                    }
                    state.coalescer.push(InputEvent::Resize {
                        width: state.width,
                        height: state.height,
                        dpi_scale: state.dpi_scale,
                    });
                    return 0;
                }
                WM_MOUSEMOVE => {
                    let x = i32::from((l_param as usize & 0xFFFF) as i16) as f32;
                    let y = i32::from(((l_param as usize >> 16) & 0xFFFF) as i16) as f32;
                    state.coalescer.push(InputEvent::PointerMove {
                        x,
                        y,
                        pointer_id: 0,
                    });
                    return 0;
                }
                WM_LBUTTONDOWN | WM_LBUTTONUP | WM_RBUTTONDOWN | WM_RBUTTONUP | WM_MBUTTONDOWN
                | WM_MBUTTONUP => {
                    let x = i32::from((l_param as usize & 0xFFFF) as i16) as f32;
                    let y = i32::from(((l_param as usize >> 16) & 0xFFFF) as i16) as f32;
                    let (button, pressed) = match msg {
                        WM_LBUTTONDOWN => (0, true),
                        WM_LBUTTONUP => (0, false),
                        WM_RBUTTONDOWN => (1, true),
                        WM_RBUTTONUP => (1, false),
                        WM_MBUTTONDOWN => (2, true),
                        _ => (2, false),
                    };
                    state.coalescer.push(InputEvent::PointerButton {
                        button,
                        pressed,
                        x,
                        y,
                    });
                    return 0;
                }
                WM_MOUSEWHEEL => {
                    let delta = f32::from(((w_param >> 16) & 0xFFFF) as i16) / 120.0;
                    state
                        .coalescer
                        .push(InputEvent::Scroll { dx: 0.0, dy: delta });
                    return 0;
                }
                WM_KEYDOWN | WM_KEYUP => {
                    state.coalescer.push(InputEvent::Key {
                        key_code: (w_param & 0xFFFF) as u32,
                        pressed: msg == WM_KEYDOWN,
                    });
                    return 0;
                }
                WM_SETTINGCHANGE => {
                    state.theme = probe_theme_info();
                    return 0;
                }
                WM_PAINT => {
                    // SAFETY: `hwnd` is a valid live window handle during `WM_PAINT`.
                    let _ = unsafe { ValidateRect(hwnd, ptr::null()) };
                    return 0;
                }
                WM_CLOSE => {
                    state.close_requested = true;
                    state.coalescer.push(InputEvent::CloseRequested);
                    return 0;
                }
                WM_DESTROY => {
                    return 0;
                }
                _ => {}
            }
        }
        // SAFETY: Forwarding unhandled messages to `DefWindowProcW` is required by Win32.
        unsafe { DefWindowProcW(hwnd, msg, w_param, l_param) }
    }

    /// Cross-thread wake handle posting `WM_DIAM_UI_WAKE` to a live [`Win32Window`].
    #[derive(Clone, Copy, Debug)]
    pub struct Win32DispatcherWakeup {
        hwnd: usize,
    }

    impl Win32DispatcherWakeup {
        /// Posts a wake message to unblock the window's event loop.
        pub fn wake(&self) {
            if self.hwnd != 0 {
                // SAFETY: Posting a custom message to a valid `HWND` is thread-safe in Win32.
                let _ = unsafe { PostMessageW(self.hwnd as Hwnd, WM_DIAM_UI_WAKE, 0, 0) };
            }
        }
    }

    /// Live Windows native window backed by `CreateWindowExW` and DWM backdrop composition.
    pub struct Win32Window {
        hinstance: Hinstance,
        hwnd: Hwnd,
        dwmapi: *mut c_void,
        gdi32: *mut c_void,
        state: Box<WindowSharedState>,
        bgra_scratch: Vec<u8>,
    }

    impl Win32Window {
        /// Creates and displays a live Win32 window applying the requested [`BackdropMode`].
        ///
        /// # Errors
        ///
        /// Returns [`DiamUiError::PlatformInitFailed`] if window class registration or creation fails.
        #[allow(clippy::cast_possible_wrap, clippy::cast_precision_loss)]
        pub fn new(config: &WindowConfig) -> Result<Self, DiamUiError> {
            // SAFETY: Passing null returns the module handle of the current executable.
            let hinstance = unsafe { GetModuleHandleW(ptr::null()) };
            if hinstance.is_null() {
                return Err(DiamUiError::PlatformInitFailed);
            }

            let class_name = encode_utf16_null("DiamUiWindowClass");
            let wcx = WndClassExW {
                cb_size: u32::try_from(core::mem::size_of::<WndClassExW>()).unwrap_or(0),
                style: 0x0003, // CS_HREDRAW | CS_VREDRAW
                lpfn_wnd_proc: Some(wnd_proc),
                cb_cls_extra: 0,
                cb_wnd_extra: 0,
                h_instance: hinstance,
                h_icon: ptr::null_mut(),
                h_cursor: ptr::null_mut(),
                hbr_background: ptr::null_mut(),
                lpsz_menu_name: ptr::null(),
                lpsz_class_name: class_name.as_ptr(),
                h_icon_sm: ptr::null_mut(),
            };
            // SAFETY: `wcx` and `class_name` are valid for the duration of the call.
            let _ = unsafe { RegisterClassExW(&raw const wcx) };

            let title = encode_utf16_null(&config.title);
            let style = if config.resizable {
                WS_OVERLAPPEDWINDOW | WS_VISIBLE
            } else {
                WS_POPUP | WS_VISIBLE
            };
            let req_w = i32::try_from(config.width).unwrap_or(CW_USEDEFAULT);
            let req_h = i32::try_from(config.height).unwrap_or(CW_USEDEFAULT);

            let ex_style = if config.backdrop == BackdropMode::Opaque {
                0
            } else {
                WS_EX_NOREDIRECTIONBITMAP
            };
            // SAFETY: Valid registered class name, null-terminated UTF-16 title, valid `hinstance`.
            let mut hwnd = unsafe {
                CreateWindowExW(
                    ex_style,
                    class_name.as_ptr(),
                    title.as_ptr(),
                    style,
                    CW_USEDEFAULT,
                    CW_USEDEFAULT,
                    req_w,
                    req_h,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    hinstance,
                    ptr::null_mut(),
                )
            };
            if hwnd.is_null() && ex_style != 0 {
                // SAFETY: Fallback retry without `WS_EX_NOREDIRECTIONBITMAP`.
                hwnd = unsafe {
                    CreateWindowExW(
                        0,
                        class_name.as_ptr(),
                        title.as_ptr(),
                        style,
                        CW_USEDEFAULT,
                        CW_USEDEFAULT,
                        req_w,
                        req_h,
                        ptr::null_mut(),
                        ptr::null_mut(),
                        hinstance,
                        ptr::null_mut(),
                    )
                };
            }
            if hwnd.is_null() {
                return Err(DiamUiError::PlatformInitFailed);
            }

            // SAFETY: `hwnd` is a valid newly created window handle.
            let dpi = unsafe { GetDpiForWindow(hwnd) };
            let dpi_scale = if dpi > 0 { dpi as f32 / 96.0 } else { 1.0 };
            let theme = probe_theme_info();
            let mut state = Box::new(WindowSharedState {
                width: config.width,
                height: config.height,
                dpi_scale,
                theme,
                coalescer: PointerCoalescer::new(),
                close_requested: false,
            });
            let state_ptr = ptr::from_mut::<WindowSharedState>(state.as_mut()) as isize;
            // SAFETY: `state` is heap-pinned in `Box` and cleared in `Drop` before `DestroyWindow`.
            let _ = unsafe { SetWindowLongPtrW(hwnd, GWLP_USERDATA, state_ptr) };

            let dwm_name = encode_utf16_null("dwmapi.dll");
            let gdi_name = encode_utf16_null("gdi32.dll");
            // SAFETY: Null-terminated UTF-16 DLL names.
            let dwmapi = unsafe { LoadLibraryW(dwm_name.as_ptr()) };
            let gdi32 = unsafe { LoadLibraryW(gdi_name.as_ptr()) };

            let window = Self {
                hinstance,
                hwnd,
                dwmapi,
                gdi32,
                state,
                bgra_scratch: Vec::new(),
            };
            window.apply_dwm_backdrop(config.backdrop, theme.dark_mode);
            Ok(window)
        }

        /// Returns a thread-safe wake handle for this window.
        #[must_use]
        pub fn wakeup_handle(&self) -> Win32DispatcherWakeup {
            Win32DispatcherWakeup {
                hwnd: self.hwnd as usize,
            }
        }

        fn apply_dwm_backdrop(&self, backdrop: BackdropMode, dark_mode: bool) {
            type DwmSetAttrFn = unsafe extern "system" fn(Hwnd, u32, *const c_void, u32) -> i32;
            type DwmExtendFn = unsafe extern "system" fn(Hwnd, *const Margins) -> i32;
            type DwmEnableBlurBehindFn =
                unsafe extern "system" fn(Hwnd, *const DwmBlurBehind) -> i32;
            type CreateRectRgnFn = unsafe extern "system" fn(i32, i32, i32, i32) -> *mut c_void;
            type DeleteObjectFn = unsafe extern "system" fn(*mut c_void) -> i32;

            if self.dwmapi.is_null() {
                return;
            }

            // SAFETY: `self.dwmapi` is non-null and symbol names are null-terminated.
            let set_attr_sym = unsafe {
                GetProcAddress(self.dwmapi, c"DwmSetWindowAttribute".as_ptr().cast::<u8>())
            };
            if !set_attr_sym.is_null() {
                // SAFETY: Signature matches `DwmSetWindowAttribute`.
                let set_attr: DwmSetAttrFn = unsafe { core::mem::transmute(set_attr_sym) };
                let dark_val: i32 = i32::from(dark_mode);
                // SAFETY: `dark_val` is a valid `i32` (4 bytes).
                let _ = unsafe {
                    set_attr(
                        self.hwnd,
                        DWMWA_USE_IMMERSIVE_DARK_MODE,
                        (&raw const dark_val).cast::<c_void>(),
                        4,
                    )
                };
                let backdrop_type = match backdrop {
                    BackdropMode::NativeAcrylic | BackdropMode::Auto => DWMSBT_TRANSIENTWINDOW,
                    BackdropMode::ShaderBlur => DWMSBT_MAINWINDOW,
                    BackdropMode::Opaque => 1,
                };
                // SAFETY: `backdrop_type` is a valid `i32` (4 bytes).
                let _ = unsafe {
                    set_attr(
                        self.hwnd,
                        DWMWA_SYSTEMBACKDROP_TYPE,
                        (&raw const backdrop_type).cast::<c_void>(),
                        4,
                    )
                };
            }

            if matches!(backdrop, BackdropMode::NativeAcrylic | BackdropMode::Auto) {
                // SAFETY: `self.dwmapi` is non-null and symbol name is null-terminated.
                let extend_sym = unsafe {
                    GetProcAddress(
                        self.dwmapi,
                        c"DwmExtendFrameIntoClientArea".as_ptr().cast::<u8>(),
                    )
                };
                if !extend_sym.is_null() {
                    // SAFETY: Signature matches `DwmExtendFrameIntoClientArea`.
                    let extend: DwmExtendFn = unsafe { core::mem::transmute(extend_sym) };
                    let margins = Margins {
                        cx_left_width: -1,
                        cx_right_width: -1,
                        cy_top_height: -1,
                        cy_bottom_height: -1,
                    };
                    // SAFETY: `margins` is a valid initialized stack struct.
                    let _ = unsafe { extend(self.hwnd, &raw const margins) };
                }

                // Enable DWM blur-behind with a 1×1 region so swapchains with
                // alpha composite cleanly over the live Windows 11 desktop.
                if !self.gdi32.is_null() {
                    // SAFETY: `self.dwmapi` and `self.gdi32` are non-null and symbols are null-terminated.
                    let blur_sym = unsafe {
                        GetProcAddress(
                            self.dwmapi,
                            c"DwmEnableBlurBehindWindow".as_ptr().cast::<u8>(),
                        )
                    };
                    let rgn_sym = unsafe {
                        GetProcAddress(self.gdi32, c"CreateRectRgn".as_ptr().cast::<u8>())
                    };
                    let del_sym = unsafe {
                        GetProcAddress(self.gdi32, c"DeleteObject".as_ptr().cast::<u8>())
                    };
                    if !blur_sym.is_null() && !rgn_sym.is_null() && !del_sym.is_null() {
                        // SAFETY: Signatures match the corresponding Win32/DWM/GDI functions.
                        let enable_blur: DwmEnableBlurBehindFn =
                            unsafe { core::mem::transmute(blur_sym) };
                        let create_rgn: CreateRectRgnFn = unsafe { core::mem::transmute(rgn_sym) };
                        let delete_obj: DeleteObjectFn = unsafe { core::mem::transmute(del_sym) };
                        // SAFETY: Creating a 1×1 region with valid integer bounds.
                        let rgn = unsafe { create_rgn(0, 0, 1, 1) };
                        let bb = DwmBlurBehind {
                            dw_flags: DWM_BB_ENABLE | DWM_BB_BLURREGION,
                            f_enable: 1,
                            h_rgn_blur: rgn,
                            f_transition_on_maximized: 0,
                        };
                        // SAFETY: `bb` and `self.hwnd` are valid for the duration of the call.
                        let _ = unsafe { enable_blur(self.hwnd, &raw const bb) };
                        if !rgn.is_null() {
                            // SAFETY: `rgn` was returned by `CreateRectRgn`.
                            let _ = unsafe { delete_obj(rgn) };
                        }
                    }
                }
            }
        }
    }

    impl PlatformWindow for Win32Window {
        fn physical_size(&self) -> (u32, u32) {
            (self.state.width, self.state.height)
        }

        fn dpi_scale(&self) -> f32 {
            self.state.dpi_scale
        }

        fn power_state(&self) -> PowerState {
            probe_power_state()
        }

        fn theme_info(&self) -> OsThemeInfo {
            self.state.theme
        }

        fn native_handle(&self) -> NativeWindowHandle {
            NativeWindowHandle::Win32 {
                hinstance: self.hinstance as usize,
                hwnd: self.hwnd as usize,
            }
        }

        fn set_ime_cursor_rect(&mut self, _x: f32, _y: f32, _width: f32, _height: f32) {}

        fn poll_events(&mut self) -> Vec<InputEvent> {
            let mut msg = Msg::default();
            // SAFETY: Valid `Msg` stack struct; pumps all queued messages for `self.hwnd`.
            while unsafe { PeekMessageW(&raw mut msg, self.hwnd, 0, 0, PM_REMOVE) } != 0 {
                // SAFETY: `msg` was just populated by `PeekMessageW`.
                unsafe {
                    let _ = TranslateMessage(&raw const msg);
                    let _ = DispatchMessageW(&raw const msg);
                }
            }
            self.state.coalescer.drain()
        }

        #[allow(clippy::cast_possible_wrap)]
        fn present_software_rgba(&mut self, width: u32, height: u32, rgba: &[u8]) {
            type StretchDiBitsFn = unsafe extern "system" fn(
                Hdc,
                i32,
                i32,
                i32,
                i32,
                i32,
                i32,
                i32,
                i32,
                *const c_void,
                *const BitmapInfo,
                u32,
                u32,
            ) -> i32;

            if self.gdi32.is_null() || width == 0 || height == 0 {
                return;
            }
            let expected = (width as usize)
                .saturating_mul(height as usize)
                .saturating_mul(4);
            if rgba.len() < expected {
                return;
            }
            self.bgra_scratch.clear();
            self.bgra_scratch.reserve(expected);
            for &[r, g, b, a] in rgba
                .as_chunks::<4>()
                .0
                .iter()
                .take((width as usize).saturating_mul(height as usize))
            {
                self.bgra_scratch.push(b);
                self.bgra_scratch.push(g);
                self.bgra_scratch.push(r);
                self.bgra_scratch.push(a);
            }
            // SAFETY: `self.gdi32` is non-null and symbol name is null-terminated.
            let sym = unsafe { GetProcAddress(self.gdi32, c"StretchDIBits".as_ptr().cast::<u8>()) };
            if sym.is_null() {
                return;
            }
            // SAFETY: Signature matches `gdi32::StretchDIBits`.
            let stretch: StretchDiBitsFn = unsafe { core::mem::transmute(sym) };
            // SAFETY: `self.hwnd` is a valid window handle.
            let hdc = unsafe { GetDC(self.hwnd) };
            if hdc.is_null() {
                return;
            }
            let bmi = BitmapInfo {
                bmi_header: BitmapInfoHeader {
                    bi_size: u32::try_from(core::mem::size_of::<BitmapInfoHeader>()).unwrap_or(40),
                    bi_width: width as i32,
                    bi_height: -(height as i32), // top-down DIB
                    bi_planes: 1,
                    bi_bit_count: 32,
                    bi_compression: 0, // BI_RGB
                    bi_size_image: u32::try_from(expected).unwrap_or(0),
                    ..BitmapInfoHeader::default()
                },
                bmi_colors: [0],
            };
            // SAFETY: `hdc`, `self.bgra_scratch`, and `bmi` are valid for the call duration.
            let _ = unsafe {
                stretch(
                    hdc,
                    0,
                    0,
                    width as i32,
                    height as i32,
                    0,
                    0,
                    width as i32,
                    height as i32,
                    self.bgra_scratch.as_ptr().cast::<c_void>(),
                    &raw const bmi,
                    DIB_RGB_COLORS,
                    SRCCOPY,
                )
            };
            // SAFETY: `hdc` was acquired from `GetDC(self.hwnd)`.
            let _ = unsafe { ReleaseDC(self.hwnd, hdc) };
        }
    }

    impl Drop for Win32Window {
        fn drop(&mut self) {
            if !self.hwnd.is_null() {
                // SAFETY: Clear user data pointer before destroying the window so `wnd_proc` never
                // observes a dangling `WindowSharedState` pointer during teardown.
                unsafe {
                    let _ = SetWindowLongPtrW(self.hwnd, GWLP_USERDATA, 0);
                    let _ = DestroyWindow(self.hwnd);
                }
            }
            if !self.dwmapi.is_null() {
                // SAFETY: `self.dwmapi` was returned non-null by `LoadLibraryW`.
                let _ = unsafe { FreeLibrary(self.dwmapi) };
            }
            if !self.gdi32.is_null() {
                // SAFETY: `self.gdi32` was returned non-null by `LoadLibraryW`.
                let _ = unsafe { FreeLibrary(self.gdi32) };
            }
        }
    }

    /// Probes whether a system DLL can be loaded dynamically via `LoadLibraryW`.
    #[must_use]
    pub fn can_load_library(name: &str) -> bool {
        let wide = encode_utf16_null(name);
        // SAFETY: `wide` is a valid null-terminated UTF-16 buffer living for the call duration.
        let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
        if handle.is_null() {
            return false;
        }
        // SAFETY: `handle` was just returned non-null by `LoadLibraryW`.
        let _ = unsafe { FreeLibrary(handle) };
        true
    }

    /// Checks whether a symbol exists in a loaded DLL via `GetProcAddress`.
    #[must_use]
    pub fn has_proc_address(dll: &str, symbol: &[u8]) -> bool {
        if symbol.last() != Some(&0) {
            return false;
        }
        let wide = encode_utf16_null(dll);
        // SAFETY: `wide` is a valid null-terminated UTF-16 buffer.
        let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
        if handle.is_null() {
            return false;
        }
        // SAFETY: `handle` is non-null and `symbol` is verified null-terminated.
        let addr = unsafe { GetProcAddress(handle, symbol.as_ptr()) };
        // SAFETY: `handle` was returned non-null by `LoadLibraryW`.
        let _ = unsafe { FreeLibrary(handle) };
        !addr.is_null()
    }

    /// Reads the live Windows power state via `GetSystemPowerStatus`.
    #[must_use]
    pub fn probe_power_state() -> PowerState {
        let mut status = SystemPowerStatus::default();
        // SAFETY: `status` is a valid initialized `SystemPowerStatus` stack struct.
        let ok = unsafe { GetSystemPowerStatus(&raw mut status) };
        if ok == 0 {
            return PowerState::Ac;
        }
        if status.system_status_flag == 1 {
            PowerState::LowPower
        } else if status.ac_line_status == 0 {
            PowerState::Battery
        } else {
            PowerState::Ac
        }
    }

    /// Reads live Windows reduced-motion setting via dynamically resolved `SystemParametersInfoW`.
    #[must_use]
    pub fn probe_theme_info() -> OsThemeInfo {
        let mut animations_enabled: i32 = 1;
        let dll = encode_utf16_null("user32.dll");
        // SAFETY: `dll` is a valid null-terminated UTF-16 buffer.
        let handle = unsafe { LoadLibraryW(dll.as_ptr()) };
        let mut reduced_motion = false;
        if !handle.is_null() {
            // SAFETY: `handle` is non-null and symbol name is null-terminated.
            let sym =
                unsafe { GetProcAddress(handle, c"SystemParametersInfoW".as_ptr().cast::<u8>()) };
            if !sym.is_null() {
                type SysParamFn = unsafe extern "system" fn(u32, u32, *mut c_void, u32) -> i32;
                // SAFETY: `SystemParametersInfoW` matches `SysParamFn` on Windows ABI.
                let func: SysParamFn = unsafe { core::mem::transmute(sym) };
                // SAFETY: `animations_enabled` is a valid `i32` stack variable.
                let ok = unsafe {
                    func(
                        SPI_GETCLIENTAREAANIMATIONS,
                        0,
                        (&raw mut animations_enabled).cast::<c_void>(),
                        0,
                    )
                };
                reduced_motion = ok != 0 && animations_enabled == 0;
            }
            // SAFETY: `handle` was returned non-null by `LoadLibraryW`.
            let _ = unsafe { FreeLibrary(handle) };
        }
        OsThemeInfo {
            reduced_motion,
            ..OsThemeInfo::default()
        }
    }
}

#[cfg(target_os = "windows")]
pub use imp::{
    Win32DispatcherWakeup, Win32Window, can_load_library, has_proc_address, probe_power_state,
    probe_theme_info,
};

/// Probes whether a system DLL can be loaded dynamically (returns `false` off Windows).
#[cfg(not(target_os = "windows"))]
#[must_use]
pub fn can_load_library(_name: &str) -> bool {
    false
}

/// Checks whether a symbol exists in a loaded DLL (returns `false` off Windows).
#[cfg(not(target_os = "windows"))]
#[must_use]
pub fn has_proc_address(_dll: &str, _symbol: &[u8]) -> bool {
    false
}

/// Reads the live OS power state (defaults to `Ac` off Windows).
#[cfg(not(target_os = "windows"))]
#[must_use]
pub fn probe_power_state() -> PowerState {
    PowerState::Ac
}

/// Reads the live OS theme info (defaults to standard dark theme off Windows).
#[cfg(not(target_os = "windows"))]
#[must_use]
pub fn probe_theme_info() -> OsThemeInfo {
    OsThemeInfo::default()
}

/// Non-Windows stub type keeping cross-platform API signatures uniform.
#[cfg(not(target_os = "windows"))]
#[derive(Clone, Copy, Debug)]
pub struct Win32DispatcherWakeup;

#[cfg(not(target_os = "windows"))]
impl Win32DispatcherWakeup {
    /// No-op off Windows.
    pub fn wake(&self) {}
}

/// Non-Windows error constructor keeping cross-platform API signatures uniform.
#[cfg(not(target_os = "windows"))]
#[derive(Debug)]
pub struct Win32Window;

#[cfg(not(target_os = "windows"))]
impl Win32Window {
    /// Always returns [`DiamUiError::PlatformInitFailed`] off Windows.
    ///
    /// # Errors
    ///
    /// Always returns [`DiamUiError::PlatformInitFailed`].
    pub fn new(_config: &WindowConfig) -> Result<Self, DiamUiError> {
        Err(DiamUiError::PlatformInitFailed)
    }
}

#[cfg(test)]
mod tests {
    use super::encode_utf16_null;

    #[test]
    fn utf16_encoding_is_null_terminated() {
        let buf = encode_utf16_null("diam-ui");
        assert_eq!(buf.last().copied(), Some(0));
        assert_eq!(buf.len(), 8);
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn win32_dwm_and_user32_symbols_resolve() {
        assert!(super::can_load_library("user32.dll"));
        assert!(super::can_load_library("dwmapi.dll"));
        assert!(super::has_proc_address(
            "dwmapi.dll",
            b"DwmSetWindowAttribute\0"
        ));
    }
}