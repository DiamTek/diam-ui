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

use crate::{BackdropMode, OsThemeInfo, PowerState, WindowConfig};
#[cfg(target_os = "windows")]
use crate::{InputEvent, NativeWindowHandle, PlatformWindow, PointerCoalescer};

const DWMSBT_NONE: i32 = 1;
const DWMSBT_MAINWINDOW: i32 = 2; // Mica
const DWMSBT_TRANSIENTWINDOW: i32 = 3; // Acrylic
const DWMSBT_TABBEDWINDOW: i32 = 4; // Mica Alt

/// Windows 11 DWM system backdrop material for [`Win32Window`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WindowBackdrop {
    /// No DWM system backdrop (`DWMSBT_NONE = 1`); opaque client surface.
    None,
    /// Fluent 2 translucent Acrylic backdrop (`DWMSBT_TRANSIENTWINDOW = 3`).
    #[default]
    Acrylic,
    /// Windows 11 Mica backdrop (`DWMSBT_MAINWINDOW = 2`).
    Mica,
    /// Windows 11 Mica Alt tabbed backdrop (`DWMSBT_TABBEDWINDOW = 4`).
    MicaAlt,
}

impl WindowBackdrop {
    /// Returns the Win32 `DWM_SYSTEMBACKDROP_TYPE` value for this backdrop mode.
    #[must_use]
    pub const fn dwm_system_backdrop_type(self) -> i32 {
        match self {
            Self::None => DWMSBT_NONE,
            Self::Mica => DWMSBT_MAINWINDOW,
            Self::Acrylic => DWMSBT_TRANSIENTWINDOW,
            Self::MicaAlt => DWMSBT_TABBEDWINDOW,
        }
    }

    /// Maps a platform-agnostic [`BackdropMode`] to a Win32 [`WindowBackdrop`].
    #[must_use]
    pub const fn from_backdrop_mode(mode: BackdropMode) -> Self {
        match mode {
            BackdropMode::Auto | BackdropMode::NativeAcrylic => Self::Acrylic,
            BackdropMode::ShaderBlur => Self::Mica,
            BackdropMode::Opaque => Self::None,
        }
    }

    /// Returns `true` when this backdrop requires translucent DWM swapchain compositing.
    #[must_use]
    pub const fn is_translucent(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Height in pixels of the custom borderless glass titlebar.
pub const TITLEBAR_HEIGHT_PX: i32 = 36;
/// Width in pixels reserved on the top-right of the titlebar for the three `46 px` caption buttons.
pub const TITLEBAR_CAPTION_BUTTONS_WIDTH_PX: i32 = 138;
/// Outer resize-border thickness in pixels for a restored borderless window.
pub const RESIZE_BORDER_PX: i32 = 6;

/// Win32 `WM_NCHITTEST` return value: inside the client area.
pub const HTCLIENT: isize = 1;
/// Win32 `WM_NCHITTEST` return value: draggable titlebar caption region.
pub const HTCAPTION: isize = 2;
/// Win32 `WM_NCHITTEST` return value: left resize edge.
pub const HTLEFT: isize = 10;
/// Win32 `WM_NCHITTEST` return value: right resize edge.
pub const HTRIGHT: isize = 11;
/// Win32 `WM_NCHITTEST` return value: top resize edge.
pub const HTTOP: isize = 12;
/// Win32 `WM_NCHITTEST` return value: top-left resize corner.
pub const HTTOPLEFT: isize = 13;
/// Win32 `WM_NCHITTEST` return value: top-right resize corner.
pub const HTTOPRIGHT: isize = 14;
/// Win32 `WM_NCHITTEST` return value: bottom resize edge.
pub const HTBOTTOM: isize = 15;
/// Win32 `WM_NCHITTEST` return value: bottom-left resize corner.
pub const HTBOTTOMLEFT: isize = 16;
/// Win32 `WM_NCHITTEST` return value: bottom-right resize corner.
pub const HTBOTTOMRIGHT: isize = 17;

/// Classifies a client-relative cursor position for a borderless resizable window frame.
#[must_use]
pub const fn hit_test_borderless_frame(
    client_x: i32,
    client_y: i32,
    width: u32,
    height: u32,
    maximized: bool,
) -> isize {
    let w = if width > i32::MAX as u32 {
        i32::MAX
    } else {
        #[allow(clippy::cast_possible_wrap)]
        {
            width as i32
        }
    };
    let h = if height > i32::MAX as u32 {
        i32::MAX
    } else {
        #[allow(clippy::cast_possible_wrap)]
        {
            height as i32
        }
    };
    if w <= 0 || h <= 0 {
        return HTCLIENT;
    }

    if !maximized {
        let on_left = client_x >= 0 && client_x < RESIZE_BORDER_PX;
        let on_right = client_x < w && client_x >= w.saturating_sub(RESIZE_BORDER_PX);
        let on_top = client_y >= 0 && client_y < RESIZE_BORDER_PX;
        let on_bottom = client_y < h && client_y >= h.saturating_sub(RESIZE_BORDER_PX);

        if on_top && on_left {
            return HTTOPLEFT;
        }
        if on_top && on_right {
            return HTTOPRIGHT;
        }
        if on_bottom && on_left {
            return HTBOTTOMLEFT;
        }
        if on_bottom && on_right {
            return HTBOTTOMRIGHT;
        }
        if on_left {
            return HTLEFT;
        }
        if on_right {
            return HTRIGHT;
        }
        if on_top {
            return HTTOP;
        }
        if on_bottom {
            return HTBOTTOM;
        }
    }

    if client_y >= 0 && client_y < TITLEBAR_HEIGHT_PX && client_x >= 0 && client_x < w {
        let buttons_left = w.saturating_sub(TITLEBAR_CAPTION_BUTTONS_WIDTH_PX);
        if client_x >= buttons_left {
            return HTCLIENT;
        }
        return HTCAPTION;
    }

    HTCLIENT
}

/// Custom Win32 wake message posted by [`Win32DispatcherWakeup`] to unblock `GetMessageW`.
pub const WM_DIAM_UI_WAKE: u32 = 0x8001;

const WM_SIZE_MSG: u32 = 0x0005;
const WM_ACTIVATE_MSG: u32 = 0x0006;
const WM_SETTINGCHANGE_MSG: u32 = 0x001A;
const WM_THEMECHANGED_MSG: u32 = 0x031A;
const WM_DWMCOMPOSITIONCHANGED_MSG: u32 = 0x031E;
const SIZE_MINIMIZED: usize = 1;

/// Returns `true` when handling `msg` should schedule a coalesced DWM backdrop
/// and immersive dark-mode reapply after draining the message queue.
#[must_use]
pub const fn should_reapply_dwm_on_message(
    msg: u32,
    w_param: usize,
    width: u32,
    height: u32,
) -> bool {
    match msg {
        WM_DWMCOMPOSITIONCHANGED_MSG
        | WM_THEMECHANGED_MSG
        | WM_SETTINGCHANGE_MSG
        | WM_ACTIVATE_MSG => true,
        WM_SIZE_MSG => w_param != SIZE_MINIMIZED && width > 0 && height > 0,
        _ => false,
    }
}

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
    use std::sync::{Arc, Mutex, OnceLock};

    use diam_ui_core::error::DiamUiError;

    use crate::WindowAction;

    use super::{
        InputEvent, NativeWindowHandle, OsThemeInfo, PlatformWindow, PointerCoalescer, PowerState,
        WM_DIAM_UI_WAKE, WindowBackdrop, WindowConfig, encode_utf16_null,
        hit_test_borderless_frame, should_reapply_dwm_on_message,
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
    const WM_ACTIVATE: u32 = 0x0006;
    const WM_GETMINMAXINFO: u32 = 0x0024;
    const MONITOR_DEFAULTTONEAREST: u32 = 2;
    const WM_PAINT: u32 = 0x000F;
    const WM_CLOSE: u32 = 0x0010;
    const WM_ERASEBKGND: u32 = 0x0014;
    const WM_SETTINGCHANGE: u32 = 0x001A;
    const WM_NCCALCSIZE: u32 = 0x0083;
    const WM_NCHITTEST: u32 = 0x0084;
    const WM_NCMOUSEMOVE: u32 = 0x00A0;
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
    const WM_THEMECHANGED: u32 = 0x031A;
    const WM_DWMCOMPOSITIONCHANGED: u32 = 0x031E;
    const GWLP_USERDATA: i32 = -21;

    const DWMWA_USE_IMMERSIVE_DARK_MODE: u32 = 20;
    const DWMWA_WINDOW_CORNER_PREFERENCE: u32 = 33;
    const DWMWCP_ROUND: i32 = 2;
    const DWMWA_SYSTEMBACKDROP_TYPE: u32 = 38;
    const DWM_BB_ENABLE: u32 = 0x0000_0001;
    const DWM_BB_BLURREGION: u32 = 0x0000_0002;
    const DWM_BB_TRANSITIONONMAXIMIZED: u32 = 0x0000_0004;

    const SW_MAXIMIZE: i32 = 3;
    const SW_MINIMIZE: i32 = 6;
    const SW_RESTORE: i32 = 9;
    const SWP_FRAMECHANGED: u32 = 0x0037;
    // `WS_POPUP | WS_THICKFRAME | WS_MINIMIZEBOX | WS_MAXIMIZEBOX | WS_SYSMENU` (no `WS_CAPTION`,
    // so DWM never draws duplicate native caption buttons underneath our DirectComposition surface).
    const WS_BORDERLESS_RESIZABLE: u32 =
        WS_POPUP | 0x0004_0000 | 0x0002_0000 | 0x0001_0000 | 0x0008_0000;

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
    struct MinMaxInfo {
        reserved: PointW,
        max_size: PointW,
        max_position: PointW,
        min_track_size: PointW,
        max_track_size: PointW,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct MonitorInfo {
        cb_size: u32,
        rc_monitor: RectW,
        rc_work: RectW,
        dw_flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct RectW {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    const IID_IDXGIDEVICE: Guid = Guid {
        data1: 0x54ec_77fa,
        data2: 0x1377,
        data3: 0x44e6,
        data4: [0x8c, 0x32, 0x88, 0xfd, 0x5f, 0x44, 0xc8, 0x4c],
    };
    const IID_IDXGIFACTORY2: Guid = Guid {
        data1: 0x50c8_3a1c,
        data2: 0xe072,
        data3: 0x4c48,
        data4: [0x87, 0xb0, 0x36, 0x30, 0xfa, 0x36, 0xa6, 0xd0],
    };
    const IID_ID3D11TEXTURE2D: Guid = Guid {
        data1: 0x6f15_aaf2,
        data2: 0xd208,
        data3: 0x4e89,
        data4: [0x9a, 0xb4, 0x48, 0x95, 0x35, 0xd3, 0x4f, 0x9c],
    };
    const IID_IDXGIRESOURCE: Guid = Guid {
        data1: 0x035f_3ab4,
        data2: 0x482e,
        data3: 0x4e50,
        data4: [0xb4, 0x1f, 0x8a, 0x7f, 0x8b, 0xd8, 0x96, 0x0b],
    };
    const IID_IDCOMPOSITIONDEVICE: Guid = Guid {
        data1: 0xC37E_A93A,
        data2: 0xE7AA,
        data3: 0x450D,
        data4: [0xB1, 0x6F, 0x97, 0x46, 0xCB, 0x04, 0x07, 0xF3],
    };

    const D3D_DRIVER_TYPE_HARDWARE: i32 = 1;
    const D3D11_CREATE_DEVICE_BGRA_SUPPORT: u32 = 0x20;
    const D3D11_SDK_VERSION: u32 = 7;
    const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;
    const DXGI_USAGE_RENDER_TARGET_OUTPUT: u32 = 0x20;
    const DXGI_SCALING_STRETCH: u32 = 0;
    const DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL: u32 = 3;
    const DXGI_SWAP_EFFECT_FLIP_DISCARD: u32 = 4;
    const DXGI_ALPHA_MODE_PREMULTIPLIED: u32 = 1;
    const D3D11_BIND_SHADER_RESOURCE: u32 = 0x08;
    const D3D11_BIND_RENDER_TARGET: u32 = 0x20;
    const D3D11_RESOURCE_MISC_SHARED: u32 = 0x02;

    #[repr(C)]
    struct DxgiSwapChainDesc1 {
        width: u32,
        height: u32,
        format: u32,
        stereo: i32,
        sample_count: u32,
        sample_quality: u32,
        buffer_usage: u32,
        buffer_count: u32,
        scaling: u32,
        swap_effect: u32,
        alpha_mode: u32,
        flags: u32,
    }

    #[repr(C)]
    struct DxgiAdapterDesc {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid_low: u32,
        adapter_luid_high: i32,
    }

    #[repr(C)]
    struct D3d11Texture2dDesc {
        width: u32,
        height: u32,
        mip_levels: u32,
        array_size: u32,
        format: u32,
        sample_count: u32,
        sample_quality: u32,
        usage: u32,
        bind_flags: u32,
        cpu_access_flags: u32,
        misc_flags: u32,
    }

    /// Reads a COM vtable slot function pointer from a live non-null interface pointer.
    ///
    /// # Safety
    ///
    /// `obj` must be a valid COM interface pointer whose vtable contains at least `index + 1`
    /// entries matching type `T`.
    unsafe fn com_vtable_fn<T: Copy>(obj: *mut c_void, index: usize) -> T {
        // SAFETY: Valid COM object starts with a pointer to its immutable vtable.
        let vtable = unsafe { *obj.cast::<*const *const c_void>() };
        // SAFETY: Caller guarantees `index` is within this interface's vtable.
        let fn_ptr = unsafe { *vtable.add(index) };
        // SAFETY: Caller supplies the exact `extern "system"` signature for slot `index`.
        unsafe { core::mem::transmute_copy(&fn_ptr) }
    }

    unsafe fn com_query_interface(obj: *mut c_void, iid: &Guid) -> Option<*mut c_void> {
        type QiFn = unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
        if obj.is_null() {
            return None;
        }
        // SAFETY: Slot 0 of every COM interface is `IUnknown::QueryInterface`.
        let qi: QiFn = unsafe { com_vtable_fn(obj, 0) };
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: `obj`, `iid`, and `out` are valid pointers.
        if unsafe { qi(obj, ptr::from_ref(iid), &raw mut out) } == 0 && !out.is_null() {
            Some(out)
        } else {
            None
        }
    }

    unsafe fn com_release(obj: *mut c_void) {
        type ReleaseFn = unsafe extern "system" fn(*mut c_void) -> u32;
        if obj.is_null() {
            return;
        }
        // SAFETY: Slot 2 of every COM interface is `IUnknown::Release`.
        let release: ReleaseFn = unsafe { com_vtable_fn(obj, 2) };
        // SAFETY: `obj` is a valid non-null COM interface pointer owned by the caller.
        let _ = unsafe { release(obj) };
    }

    /// Runtime-loaded Direct3D 11 + `DirectComposition` bridge providing a
    /// `DXGI_ALPHA_MODE_PREMULTIPLIED` composition swapchain attached to a Win32 `HWND`.
    pub struct Win32DirectComposition {
        d3d11_dll: *mut c_void,
        dcomp_dll: *mut c_void,
        d3d11_device: *mut c_void,
        d3d11_context: *mut c_void,
        dxgi_device: *mut c_void,
        factory2: *mut c_void,
        swapchain: *mut c_void,
        dcomp_device: *mut c_void,
        dcomp_target: *mut c_void,
        dcomp_visual: *mut c_void,
        shared_texture: *mut c_void,
        shared_kmt_handle: usize,
        adapter_vendor_id: u32,
        adapter_device_id: u32,
        width: u32,
        height: u32,
        commit_pending: bool,
    }

    // SAFETY: Access to `Win32DirectComposition` is serialized behind `Arc<Mutex<...>>`.
    unsafe impl Send for Win32DirectComposition {}

    impl Win32DirectComposition {
        #[allow(clippy::too_many_lines)]
        fn create_device() -> Option<Self> {
            type D3d11CreateDeviceFn = unsafe extern "system" fn(
                *mut c_void,
                i32,
                *mut c_void,
                u32,
                *const u32,
                u32,
                u32,
                *mut *mut c_void,
                *mut u32,
                *mut *mut c_void,
            ) -> i32;
            type DCompCreateDeviceFn =
                unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
            type GetAdapterFn = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32;
            type GetDescFn = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc) -> i32;
            type GetParentFn =
                unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;

            let d3d11_name = encode_utf16_null("d3d11.dll");
            let dcomp_name = encode_utf16_null("dcomp.dll");
            // SAFETY: Null-terminated UTF-16 system DLL names.
            let d3d11_dll = unsafe { LoadLibraryW(d3d11_name.as_ptr()) };
            if d3d11_dll.is_null() {
                return None;
            }
            // SAFETY: Null-terminated UTF-16 system DLL name.
            let dcomp_dll = unsafe { LoadLibraryW(dcomp_name.as_ptr()) };
            if dcomp_dll.is_null() {
                // SAFETY: `d3d11_dll` was returned non-null by `LoadLibraryW`.
                let _ = unsafe { FreeLibrary(d3d11_dll) };
                return None;
            }
            // SAFETY: Both DLL handles are non-null and symbols are null-terminated.
            let d3d_sym =
                unsafe { GetProcAddress(d3d11_dll, c"D3D11CreateDevice".as_ptr().cast::<u8>()) };
            let dc_sym = unsafe {
                GetProcAddress(dcomp_dll, c"DCompositionCreateDevice".as_ptr().cast::<u8>())
            };
            if d3d_sym.is_null() || dc_sym.is_null() {
                unsafe {
                    let _ = FreeLibrary(dcomp_dll);
                    let _ = FreeLibrary(d3d11_dll);
                }
                return None;
            }
            // SAFETY: Signatures match `D3D11CreateDevice` and `DCompositionCreateDevice`.
            let create_d3d: D3d11CreateDeviceFn = unsafe { core::mem::transmute(d3d_sym) };
            let create_dc: DCompCreateDeviceFn = unsafe { core::mem::transmute(dc_sym) };

            let mut d3d11_device: *mut c_void = ptr::null_mut();
            let mut d3d11_context: *mut c_void = ptr::null_mut();
            let mut feature_level: u32 = 0;
            // SAFETY: Creating a hardware D3D11 device with BGRA support for DirectComposition.
            if unsafe {
                create_d3d(
                    ptr::null_mut(),
                    D3D_DRIVER_TYPE_HARDWARE,
                    ptr::null_mut(),
                    D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                    ptr::null(),
                    0,
                    D3D11_SDK_VERSION,
                    &raw mut d3d11_device,
                    &raw mut feature_level,
                    &raw mut d3d11_context,
                )
            } != 0
                || d3d11_device.is_null()
                || d3d11_context.is_null()
            {
                unsafe {
                    com_release(d3d11_context);
                    com_release(d3d11_device);
                    let _ = FreeLibrary(dcomp_dll);
                    let _ = FreeLibrary(d3d11_dll);
                }
                return None;
            }

            // SAFETY: `d3d11_device` is a valid non-null COM object.
            let Some(dxgi_device) =
                (unsafe { com_query_interface(d3d11_device, &IID_IDXGIDEVICE) })
            else {
                unsafe {
                    com_release(d3d11_context);
                    com_release(d3d11_device);
                    let _ = FreeLibrary(dcomp_dll);
                    let _ = FreeLibrary(d3d11_dll);
                }
                return None;
            };

            let mut adapter: *mut c_void = ptr::null_mut();
            // SAFETY: `IDXGIDevice::GetAdapter` is vtable slot 7.
            let get_adapter: GetAdapterFn = unsafe { com_vtable_fn(dxgi_device, 7) };
            let mut vendor_id = 0_u32;
            let mut device_id = 0_u32;
            let mut factory2: *mut c_void = ptr::null_mut();
            if unsafe { get_adapter(dxgi_device, &raw mut adapter) } == 0 && !adapter.is_null() {
                let mut desc: DxgiAdapterDesc = unsafe { core::mem::zeroed() };
                // SAFETY: `IDXGIAdapter::GetDesc` is vtable slot 8.
                let get_desc: GetDescFn = unsafe { com_vtable_fn(adapter, 8) };
                if unsafe { get_desc(adapter, &raw mut desc) } == 0 {
                    vendor_id = desc.vendor_id;
                    device_id = desc.device_id;
                }
                // SAFETY: `IDXGIObject::GetParent` is vtable slot 6.
                let get_parent: GetParentFn = unsafe { com_vtable_fn(adapter, 6) };
                let _ = unsafe {
                    get_parent(
                        adapter,
                        ptr::from_ref(&IID_IDXGIFACTORY2),
                        &raw mut factory2,
                    )
                };
                // SAFETY: Release temporary adapter reference.
                unsafe { com_release(adapter) };
            }

            let mut dcomp_device: *mut c_void = ptr::null_mut();
            // SAFETY: `dxgi_device` is valid and `IID_IDCOMPOSITIONDEVICE` matches `IDCompositionDevice`.
            let dc_hr = unsafe {
                create_dc(
                    dxgi_device,
                    ptr::from_ref(&IID_IDCOMPOSITIONDEVICE),
                    &raw mut dcomp_device,
                )
            };
            if factory2.is_null() || dc_hr != 0 || dcomp_device.is_null() {
                unsafe {
                    com_release(dcomp_device);
                    com_release(factory2);
                    com_release(dxgi_device);
                    com_release(d3d11_context);
                    com_release(d3d11_device);
                    let _ = FreeLibrary(dcomp_dll);
                    let _ = FreeLibrary(d3d11_dll);
                }
                return None;
            }

            Some(Self {
                d3d11_dll,
                dcomp_dll,
                d3d11_device,
                d3d11_context,
                dxgi_device,
                factory2,
                swapchain: ptr::null_mut(),
                dcomp_device,
                dcomp_target: ptr::null_mut(),
                dcomp_visual: ptr::null_mut(),
                shared_texture: ptr::null_mut(),
                shared_kmt_handle: 0,
                adapter_vendor_id: vendor_id,
                adapter_device_id: device_id,
                width: 0,
                height: 0,
                commit_pending: false,
            })
        }

        fn bind_hwnd(&mut self, hwnd: Hwnd, width: u32, height: u32) -> bool {
            type CreateSwapChainForCompFn = unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                *const DxgiSwapChainDesc1,
                *mut c_void,
                *mut *mut c_void,
            ) -> i32;
            type CreateTargetForHwndFn =
                unsafe extern "system" fn(*mut c_void, Hwnd, i32, *mut *mut c_void) -> i32;
            type CreateVisualFn = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32;
            type SetContentFn = unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32;
            type SetRootFn = unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32;
            type CommitFn = unsafe extern "system" fn(*mut c_void) -> i32;

            let w = width.max(1);
            let h = height.max(1);
            // SAFETY: `IDXGIFactory2::CreateSwapChainForComposition` is vtable slot 24.
            let create_sc: CreateSwapChainForCompFn = unsafe { com_vtable_fn(self.factory2, 24) };
            let mut swapchain: *mut c_void = ptr::null_mut();
            let mut hr = -1_i32;
            for swap_effect in [
                DXGI_SWAP_EFFECT_FLIP_DISCARD,
                DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
            ] {
                let desc = DxgiSwapChainDesc1 {
                    width: w,
                    height: h,
                    format: DXGI_FORMAT_B8G8R8A8_UNORM,
                    stereo: 0,
                    sample_count: 1,
                    sample_quality: 0,
                    buffer_usage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                    buffer_count: 2,
                    scaling: DXGI_SCALING_STRETCH,
                    swap_effect,
                    alpha_mode: DXGI_ALPHA_MODE_PREMULTIPLIED,
                    flags: 0,
                };
                // SAFETY: Valid factory2, D3D11 device, and swapchain descriptor.
                hr = unsafe {
                    create_sc(
                        self.factory2,
                        self.d3d11_device,
                        &raw const desc,
                        ptr::null_mut(),
                        &raw mut swapchain,
                    )
                };
                if hr == 0 && !swapchain.is_null() {
                    break;
                }
            }
            if hr != 0 || swapchain.is_null() {
                return false;
            }

            let mut target: *mut c_void = ptr::null_mut();
            // SAFETY: `IDCompositionDevice::CreateTargetForHwnd` is vtable slot 6.
            // Use `topmost = 0` so native Windows 11 DWM caption buttons and hover states
            // composite cleanly above the translucent client surface.
            let create_target: CreateTargetForHwndFn =
                unsafe { com_vtable_fn(self.dcomp_device, 6) };
            if unsafe { create_target(self.dcomp_device, hwnd, 0, &raw mut target) } != 0
                || target.is_null()
            {
                unsafe { com_release(swapchain) };
                return false;
            }

            let mut visual: *mut c_void = ptr::null_mut();
            // SAFETY: `IDCompositionDevice::CreateVisual` is vtable slot 7.
            let create_visual: CreateVisualFn = unsafe { com_vtable_fn(self.dcomp_device, 7) };
            if unsafe { create_visual(self.dcomp_device, &raw mut visual) } != 0 || visual.is_null()
            {
                unsafe {
                    com_release(target);
                    com_release(swapchain);
                }
                return false;
            }

            // SAFETY: `IDCompositionVisual::SetContent` is vtable slot 15.
            let set_content: SetContentFn = unsafe { com_vtable_fn(visual, 15) };
            // SAFETY: `IDCompositionTarget::SetRoot` is vtable slot 3.
            let set_root: SetRootFn = unsafe { com_vtable_fn(target, 3) };
            // SAFETY: `IDCompositionDevice::Commit` is vtable slot 3.
            let commit: CommitFn = unsafe { com_vtable_fn(self.dcomp_device, 3) };
            if unsafe { set_content(visual, swapchain) } != 0
                || unsafe { set_root(target, visual) } != 0
                || unsafe { commit(self.dcomp_device) } != 0
            {
                unsafe {
                    com_release(visual);
                    com_release(target);
                    com_release(swapchain);
                }
                return false;
            }

            self.swapchain = swapchain;
            self.dcomp_target = target;
            self.dcomp_visual = visual;
            self.width = w;
            self.height = h;
            self.commit_pending = false;
            self.recreate_shared_texture(w, h);
            true
        }

        fn release_shared_texture(&mut self) {
            if !self.shared_texture.is_null() {
                // SAFETY: Release owned shared `ID3D11Texture2D`.
                unsafe { com_release(self.shared_texture) };
                self.shared_texture = ptr::null_mut();
            }
            self.shared_kmt_handle = 0;
        }

        fn recreate_shared_texture(&mut self, width: u32, height: u32) {
            type CreateTexture2dFn = unsafe extern "system" fn(
                *mut c_void,
                *const D3d11Texture2dDesc,
                *const c_void,
                *mut *mut c_void,
            ) -> i32;
            type GetSharedHandleFn =
                unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32;

            self.release_shared_texture();
            let desc = D3d11Texture2dDesc {
                width: width.max(1),
                height: height.max(1),
                mip_levels: 1,
                array_size: 1,
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                sample_count: 1,
                sample_quality: 0,
                usage: 0, // D3D11_USAGE_DEFAULT
                bind_flags: D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: 0,
                misc_flags: D3D11_RESOURCE_MISC_SHARED,
            };
            let mut tex: *mut c_void = ptr::null_mut();
            // SAFETY: `ID3D11Device::CreateTexture2D` is vtable slot 5.
            let create_tex: CreateTexture2dFn = unsafe { com_vtable_fn(self.d3d11_device, 5) };
            if unsafe {
                create_tex(
                    self.d3d11_device,
                    &raw const desc,
                    ptr::null(),
                    &raw mut tex,
                )
            } != 0
                || tex.is_null()
            {
                return;
            }

            // SAFETY: Query `IDXGIResource` on the newly created shared texture.
            let Some(dxgi_res) = (unsafe { com_query_interface(tex, &IID_IDXGIRESOURCE) }) else {
                unsafe { com_release(tex) };
                return;
            };
            let mut kmt_handle: *mut c_void = ptr::null_mut();
            // SAFETY: `IDXGIResource::GetSharedHandle` is vtable slot 8.
            let get_shared: GetSharedHandleFn = unsafe { com_vtable_fn(dxgi_res, 8) };
            let hr = unsafe { get_shared(dxgi_res, &raw mut kmt_handle) };
            // SAFETY: Release temporary `IDXGIResource` reference.
            unsafe { com_release(dxgi_res) };
            if hr != 0 || kmt_handle.is_null() {
                unsafe { com_release(tex) };
                return;
            }
            self.shared_texture = tex;
            self.shared_kmt_handle = kmt_handle as usize;
        }

        fn commit_if_pending(&mut self) {
            type CommitFn = unsafe extern "system" fn(*mut c_void) -> i32;
            if !self.commit_pending || self.dcomp_device.is_null() {
                return;
            }
            // SAFETY: `IDCompositionDevice::Commit` is vtable slot 3.
            let commit: CommitFn = unsafe { com_vtable_fn(self.dcomp_device, 3) };
            if unsafe { commit(self.dcomp_device) } == 0 {
                self.commit_pending = false;
            }
        }

        /// Returns the current composition swapchain dimensions `(width, height)`.
        #[must_use]
        pub const fn size(&self) -> (u32, u32) {
            (self.width, self.height)
        }

        /// Returns the DXGI adapter PCI identifiers `(vendor_id, device_id)`.
        #[must_use]
        pub const fn adapter_pci_ids(&self) -> (u32, u32) {
            (self.adapter_vendor_id, self.adapter_device_id)
        }

        /// Returns the active shared D3D11 KMT texture handle, or `0` if unavailable.
        #[must_use]
        pub const fn shared_kmt_handle(&self) -> usize {
            self.shared_kmt_handle
        }

        /// Resizes the composition swapchain and recreates the shared D3D11 texture.
        ///
        /// # Errors
        ///
        /// Returns [`DiamUiError::PlatformInitFailed`] if `ResizeBuffers` fails.
        pub fn resize(&mut self, width: u32, height: u32) -> Result<usize, DiamUiError> {
            type ResizeBuffersFn =
                unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32, u32) -> i32;

            let w = width.max(1);
            let h = height.max(1);
            if self.swapchain.is_null() {
                return Err(DiamUiError::PlatformInitFailed);
            }
            self.release_shared_texture();
            // SAFETY: `IDXGISwapChain::ResizeBuffers` is vtable slot 13.
            let resize_bufs: ResizeBuffersFn = unsafe { com_vtable_fn(self.swapchain, 13) };
            if unsafe { resize_bufs(self.swapchain, 2, w, h, DXGI_FORMAT_B8G8R8A8_UNORM, 0) } != 0 {
                return Err(DiamUiError::PlatformInitFailed);
            }
            self.width = w;
            self.height = h;
            self.recreate_shared_texture(w, h);
            self.commit_pending = true;
            self.commit_if_pending();
            Ok(self.shared_kmt_handle)
        }

        /// Copies the shared Vulkan-rendered D3D11 texture into the composition backbuffer and presents it.
        ///
        /// # Errors
        ///
        /// Returns [`DiamUiError::PlatformInitFailed`] if buffer acquisition or presentation fails.
        pub fn present_shared_texture(&mut self, sync_interval: u32) -> Result<(), DiamUiError> {
            type GetBufferFn =
                unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> i32;
            type CopyResourceFn = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void);
            type FlushFn = unsafe extern "system" fn(*mut c_void);
            type PresentFn = unsafe extern "system" fn(*mut c_void, u32, u32) -> i32;

            if self.swapchain.is_null() || self.shared_texture.is_null() {
                return Err(DiamUiError::PlatformInitFailed);
            }
            let mut backbuffer: *mut c_void = ptr::null_mut();
            // SAFETY: `IDXGISwapChain::GetBuffer` is vtable slot 9.
            let get_buf: GetBufferFn = unsafe { com_vtable_fn(self.swapchain, 9) };
            if unsafe {
                get_buf(
                    self.swapchain,
                    0,
                    ptr::from_ref(&IID_ID3D11TEXTURE2D),
                    &raw mut backbuffer,
                )
            } != 0
                || backbuffer.is_null()
            {
                return Err(DiamUiError::PlatformInitFailed);
            }
            // SAFETY: `ID3D11DeviceContext::CopyResource` is vtable slot 47.
            let copy_res: CopyResourceFn = unsafe { com_vtable_fn(self.d3d11_context, 47) };
            // SAFETY: `ID3D11DeviceContext::Flush` is vtable slot 111.
            let flush: FlushFn = unsafe { com_vtable_fn(self.d3d11_context, 111) };
            unsafe {
                copy_res(self.d3d11_context, backbuffer, self.shared_texture);
                com_release(backbuffer);
            }
            // SAFETY: `IDXGISwapChain::Present` is vtable slot 8.
            let present: PresentFn = unsafe { com_vtable_fn(self.swapchain, 8) };
            if unsafe { present(self.swapchain, sync_interval, 0) } < 0 {
                return Err(DiamUiError::PlatformInitFailed);
            }
            // SAFETY: Flush D3D11 command queue so the shared texture copy completes promptly.
            unsafe { flush(self.d3d11_context) };
            self.commit_if_pending();
            Ok(())
        }

        /// Uploads premultiplied `BGRA8` CPU pixels into the composition backbuffer and presents it.
        ///
        /// # Errors
        ///
        /// Returns [`DiamUiError::PlatformInitFailed`] if buffer size, resize, upload, or present fails.
        pub fn present_cpu_bgra8(
            &mut self,
            width: u32,
            height: u32,
            premul_bgra: &[u8],
            sync_interval: u32,
        ) -> Result<(), DiamUiError> {
            type GetBufferFn =
                unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> i32;
            type UpdateSubresourceFn = unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                u32,
                *const c_void,
                *const c_void,
                u32,
                u32,
            );
            type PresentFn = unsafe extern "system" fn(*mut c_void, u32, u32) -> i32;

            if width == 0 || height == 0 || self.swapchain.is_null() {
                return Err(DiamUiError::PlatformInitFailed);
            }
            let row_pitch = width.saturating_mul(4);
            let expected = (row_pitch as usize).saturating_mul(height as usize);
            if premul_bgra.len() < expected {
                return Err(DiamUiError::PlatformInitFailed);
            }
            if width != self.width || height != self.height {
                let _ = self.resize(width, height)?;
            }
            let mut backbuffer: *mut c_void = ptr::null_mut();
            // SAFETY: `IDXGISwapChain::GetBuffer` is vtable slot 9.
            let get_buf: GetBufferFn = unsafe { com_vtable_fn(self.swapchain, 9) };
            if unsafe {
                get_buf(
                    self.swapchain,
                    0,
                    ptr::from_ref(&IID_ID3D11TEXTURE2D),
                    &raw mut backbuffer,
                )
            } != 0
                || backbuffer.is_null()
            {
                return Err(DiamUiError::PlatformInitFailed);
            }
            // SAFETY: `ID3D11DeviceContext::UpdateSubresource` is vtable slot 48.
            let update_sub: UpdateSubresourceFn = unsafe { com_vtable_fn(self.d3d11_context, 48) };
            let depth_pitch = u32::try_from(expected).unwrap_or(0);
            unsafe {
                update_sub(
                    self.d3d11_context,
                    backbuffer,
                    0,
                    ptr::null(),
                    premul_bgra.as_ptr().cast::<c_void>(),
                    row_pitch,
                    depth_pitch,
                );
                com_release(backbuffer);
            }
            // SAFETY: `IDXGISwapChain::Present` is vtable slot 8.
            let present: PresentFn = unsafe { com_vtable_fn(self.swapchain, 8) };
            if unsafe { present(self.swapchain, sync_interval, 0) } < 0 {
                return Err(DiamUiError::PlatformInitFailed);
            }
            self.commit_if_pending();
            Ok(())
        }
    }

    impl Drop for Win32DirectComposition {
        fn drop(&mut self) {
            // SAFETY: Release COM interfaces in reverse creation order before unloading DLLs.
            unsafe {
                self.release_shared_texture();
                com_release(self.dcomp_visual);
                com_release(self.dcomp_target);
                com_release(self.swapchain);
                com_release(self.dcomp_device);
                com_release(self.factory2);
                com_release(self.dxgi_device);
                com_release(self.d3d11_context);
                com_release(self.d3d11_device);
                if !self.dcomp_dll.is_null() {
                    let _ = FreeLibrary(self.dcomp_dll);
                }
                if !self.d3d11_dll.is_null() {
                    let _ = FreeLibrary(self.d3d11_dll);
                }
            }
        }
    }

    type DcompRegistry = Vec<(usize, Arc<Mutex<Win32DirectComposition>>)>;

    fn dcomp_registry() -> &'static Mutex<DcompRegistry> {
        static REGISTRY: OnceLock<Mutex<DcompRegistry>> = OnceLock::new();
        REGISTRY.get_or_init(|| Mutex::new(Vec::new()))
    }

    fn register_direct_composition(hwnd: usize, bridge: Arc<Mutex<Win32DirectComposition>>) {
        if let Ok(mut reg) = dcomp_registry().lock() {
            reg.retain(|(id, _)| *id != hwnd);
            reg.push((hwnd, bridge));
        }
    }

    fn unregister_direct_composition(hwnd: usize) {
        if let Ok(mut reg) = dcomp_registry().lock() {
            reg.retain(|(id, _)| *id != hwnd);
        }
    }

    /// Looks up the active [`Win32DirectComposition`] bridge registered for `hwnd`.
    #[must_use]
    pub fn lookup_direct_composition(hwnd: usize) -> Option<Arc<Mutex<Win32DirectComposition>>> {
        dcomp_registry().lock().ok().and_then(|reg| {
            reg.iter()
                .find(|(id, _)| *id == hwnd)
                .map(|(_, bridge)| Arc::clone(bridge))
        })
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
        fn GetClientRect(hwnd: Hwnd, lp_rect: *mut RectW) -> i32;
        fn ScreenToClient(hwnd: Hwnd, lp_point: *mut PointW) -> i32;
        fn IsZoomed(hwnd: Hwnd) -> i32;
        fn ShowWindow(hwnd: Hwnd, n_cmd_show: i32) -> i32;
        fn SetWindowPos(
            hwnd: Hwnd,
            h_wnd_insert_after: Hwnd,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            u_flags: u32,
        ) -> i32;
        fn LoadCursorW(h_instance: Hinstance, lp_cursor_name: *const u16) -> *mut c_void;
        fn MonitorFromWindow(hwnd: Hwnd, dw_flags: u32) -> *mut c_void;
        fn GetMonitorInfoW(h_monitor: *mut c_void, lpmi: *mut MonitorInfo) -> i32;
    }

    const IDC_ARROW: *const u16 = 32512 as *const u16;
    const DWMWA_BORDER_COLOR: u32 = 34;
    const DWMWA_COLOR_NONE: u32 = 0xFFFF_FFFE;
    const HTMINBUTTON: usize = 8;
    const HTMAXBUTTON: usize = 9;
    const HTCLOSE: usize = 20;

    type DwmDefWindowProcFn =
        unsafe extern "system" fn(Hwnd, u32, Wparam, Lparam, *mut Lresult) -> i32;

    #[allow(clippy::struct_excessive_bools)]
    struct WindowSharedState {
        width: u32,
        height: u32,
        dpi_scale: f32,
        theme: OsThemeInfo,
        coalescer: PointerCoalescer,
        close_requested: bool,
        dwm_dirty: bool,
        active: bool,
        resizable: bool,
        nc_hover_cleared: bool,
        dwm_def_wnd_proc: Option<DwmDefWindowProcFn>,
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::too_many_lines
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
                    if should_reapply_dwm_on_message(msg, w_param, w, h) {
                        state.dwm_dirty = true;
                    }
                    state.coalescer.push(InputEvent::Resize {
                        width: w,
                        height: h,
                        dpi_scale: state.dpi_scale,
                    });
                    return 0;
                }
                WM_ACTIVATE => {
                    state.active = (w_param & 0xFFFF) != 0;
                    state.dwm_dirty = true;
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
                WM_GETMINMAXINFO => {
                    if state.resizable && l_param != 0 {
                        // SAFETY: `hwnd` is a valid live window handle.
                        let hmon = unsafe { MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) };
                        if !hmon.is_null() {
                            let mut mi = MonitorInfo {
                                cb_size: u32::try_from(core::mem::size_of::<MonitorInfo>())
                                    .unwrap_or(40),
                                ..MonitorInfo::default()
                            };
                            // SAFETY: `hmon` and `mi` are valid pointers.
                            if unsafe { GetMonitorInfoW(hmon, &raw mut mi) } != 0 {
                                // SAFETY: `l_param` points to a valid `MINMAXINFO` struct.
                                let mmi = unsafe { &mut *(l_param as *mut MinMaxInfo) };
                                mmi.max_position.x =
                                    mi.rc_work.left.saturating_sub(mi.rc_monitor.left);
                                mmi.max_position.y =
                                    mi.rc_work.top.saturating_sub(mi.rc_monitor.top);
                                mmi.max_size.x = mi.rc_work.right.saturating_sub(mi.rc_work.left);
                                mmi.max_size.y = mi.rc_work.bottom.saturating_sub(mi.rc_work.top);
                                return 0;
                            }
                        }
                    }
                }
                WM_NCCALCSIZE => {
                    if state.resizable && w_param != 0 && l_param != 0 {
                        // `WM_GETMINMAXINFO` already clamps maximized bounds to `rc_work`,
                        // so returning `0` keeps the client area 100% edge-to-edge flush.
                        return 0;
                    }
                }
                WM_NCHITTEST => {
                    if state.resizable {
                        let _ = state.dwm_def_wnd_proc;
                        let mut pt = PointW {
                            x: i32::from((l_param as usize & 0xFFFF) as i16),
                            y: i32::from(((l_param as usize >> 16) & 0xFFFF) as i16),
                        };
                        // SAFETY: `hwnd` and `pt` are valid pointers.
                        let _ = unsafe { ScreenToClient(hwnd, &raw mut pt) };
                        // SAFETY: `hwnd` is a valid live window handle.
                        let maximized = unsafe { IsZoomed(hwnd) } != 0;
                        let scale = state.dpi_scale.max(1.0);
                        let logical_x = (pt.x as f32 / scale) as i32;
                        let logical_y = (pt.y as f32 / scale) as i32;
                        let logical_w = (state.width as f32 / scale).max(1.0) as u32;
                        let logical_h = (state.height as f32 / scale).max(1.0) as u32;
                        return hit_test_borderless_frame(
                            logical_x, logical_y, logical_w, logical_h, maximized,
                        );
                    }
                }
                WM_NCMOUSEMOVE => {
                    if matches!(w_param, HTMINBUTTON | HTMAXBUTTON | HTCLOSE) {
                        state.nc_hover_cleared = false;
                        let mut pt = PointW {
                            x: i32::from((l_param as usize & 0xFFFF) as i16),
                            y: i32::from(((l_param as usize >> 16) & 0xFFFF) as i16),
                        };
                        // SAFETY: `hwnd` and `pt` are valid pointers.
                        let _ = unsafe { ScreenToClient(hwnd, &raw mut pt) };
                        state.coalescer.push(InputEvent::PointerMove {
                            x: pt.x as f32,
                            y: pt.y as f32,
                            pointer_id: 0,
                        });
                    } else if !state.nc_hover_cleared {
                        state.nc_hover_cleared = true;
                        state.coalescer.push(InputEvent::PointerMove {
                            x: -1.0,
                            y: -1.0,
                            pointer_id: 0,
                        });
                    }
                }
                WM_MOUSEMOVE => {
                    state.nc_hover_cleared = false;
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
                WM_SETTINGCHANGE | WM_THEMECHANGED => {
                    let probed = probe_theme_info();
                    state.theme.reduced_motion = probed.reduced_motion;
                    state.theme.accent_rgba = probed.accent_rgba;
                    state.dwm_dirty = true;
                    return 0;
                }
                WM_DWMCOMPOSITIONCHANGED => {
                    state.dwm_dirty = true;
                    return 0;
                }
                WM_ERASEBKGND => {
                    // Suppress GDI opaque background erase so translucent DWM frames never flicker.
                    return 1;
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

    /// Live Windows native window backed by `CreateWindowExW`, `DirectComposition`, and DWM backdrop composition.
    pub struct Win32Window {
        hinstance: Hinstance,
        hwnd: Hwnd,
        dwmapi: *mut c_void,
        gdi32: *mut c_void,
        dcomp: Option<Arc<Mutex<Win32DirectComposition>>>,
        backdrop: WindowBackdrop,
        state: Box<WindowSharedState>,
        bgra_scratch: Vec<u8>,
    }

    impl Win32Window {
        /// Creates and displays a live Win32 window applying the requested [`crate::BackdropMode`].
        ///
        /// # Errors
        ///
        /// Returns [`DiamUiError::PlatformInitFailed`] if window class registration or creation fails.
        #[allow(
            clippy::cast_possible_wrap,
            clippy::cast_precision_loss,
            clippy::too_many_lines
        )]
        pub fn new(config: &WindowConfig) -> Result<Self, DiamUiError> {
            // Enable Per-Monitor DPI Awareness v2 so Windows renders at native physical pixels
            // with zero DWM bitmap upscaling.
            let user32_name = encode_utf16_null("user32.dll");
            // SAFETY: Null-terminated UTF-16 system DLL name.
            let user32 = unsafe { LoadLibraryW(user32_name.as_ptr()) };
            if !user32.is_null() {
                type SetDpiCtxFn = unsafe extern "system" fn(*mut c_void) -> i32;
                // SAFETY: `user32` is non-null and symbol name is null-terminated.
                let dpi_sym = unsafe {
                    GetProcAddress(
                        user32,
                        c"SetProcessDpiAwarenessContext".as_ptr().cast::<u8>(),
                    )
                };
                if !dpi_sym.is_null() {
                    // SAFETY: Signature matches `SetProcessDpiAwarenessContext`.
                    let set_dpi_ctx: SetDpiCtxFn = unsafe { core::mem::transmute(dpi_sym) };
                    // `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2` == `(HANDLE)-4`.
                    let _ = unsafe { set_dpi_ctx((-4_isize) as *mut c_void) };
                }
                // SAFETY: `user32` was returned non-null by `LoadLibraryW`.
                let _ = unsafe { FreeLibrary(user32) };
            }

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
                // SAFETY: `IDC_ARROW` is a standard Win32 system cursor resource ID.
                h_cursor: unsafe { LoadCursorW(ptr::null_mut(), IDC_ARROW) },
                hbr_background: ptr::null_mut(),
                lpsz_menu_name: ptr::null(),
                lpsz_class_name: class_name.as_ptr(),
                h_icon_sm: ptr::null_mut(),
            };
            // SAFETY: `wcx` and `class_name` are valid for the duration of the call.
            let _ = unsafe { RegisterClassExW(&raw const wcx) };

            let title = encode_utf16_null(&config.title);
            let _ = WS_OVERLAPPEDWINDOW;
            let style = if config.resizable {
                WS_BORDERLESS_RESIZABLE | WS_VISIBLE
            } else {
                WS_POPUP | WS_VISIBLE
            };
            let req_w = i32::try_from(config.width).unwrap_or(CW_USEDEFAULT);
            let req_h = i32::try_from(config.height).unwrap_or(CW_USEDEFAULT);

            let mut dcomp_dev = Win32DirectComposition::create_device();
            let ex_style = if dcomp_dev.is_some() {
                WS_EX_NOREDIRECTIONBITMAP
            } else {
                0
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
            if hwnd.is_null() {
                return Err(DiamUiError::PlatformInitFailed);
            }

            let dwm_name = encode_utf16_null("dwmapi.dll");
            let gdi_name = encode_utf16_null("gdi32.dll");
            // SAFETY: Null-terminated UTF-16 DLL names.
            let dwmapi = unsafe { LoadLibraryW(dwm_name.as_ptr()) };
            let gdi32 = unsafe { LoadLibraryW(gdi_name.as_ptr()) };
            let dwm_def_wnd_proc = if dwmapi.is_null() {
                None
            } else {
                // SAFETY: `dwmapi` is non-null and symbol name is null-terminated.
                let sym =
                    unsafe { GetProcAddress(dwmapi, c"DwmDefWindowProc".as_ptr().cast::<u8>()) };
                if sym.is_null() {
                    None
                } else {
                    // SAFETY: Signature matches `DwmDefWindowProc`.
                    Some(unsafe { core::mem::transmute::<*mut c_void, DwmDefWindowProcFn>(sym) })
                }
            };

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
                dwm_dirty: false,
                active: true,
                resizable: config.resizable,
                nc_hover_cleared: false,
                dwm_def_wnd_proc,
            });
            let state_ptr = ptr::from_mut::<WindowSharedState>(state.as_mut()) as isize;
            // SAFETY: `state` is heap-pinned in `Box` and cleared in `Drop` before `DestroyWindow`.
            let _ = unsafe { SetWindowLongPtrW(hwnd, GWLP_USERDATA, state_ptr) };

            if config.resizable {
                // Trigger `WM_NCCALCSIZE` immediately and launch maximized for a clean full-screen showcase.
                // SAFETY: `hwnd` is a valid live window handle.
                let _ =
                    unsafe { SetWindowPos(hwnd, ptr::null_mut(), 0, 0, 0, 0, SWP_FRAMECHANGED) };
                // SAFETY: `hwnd` is a valid live window handle.
                let _ = unsafe { ShowWindow(hwnd, SW_MAXIMIZE) };
            }
            let mut rect = RectW::default();
            // SAFETY: `hwnd` and `rect` are valid pointers.
            if unsafe { GetClientRect(hwnd, &raw mut rect) } != 0 {
                let cw =
                    u32::try_from(rect.right.saturating_sub(rect.left)).unwrap_or(config.width);
                let ch =
                    u32::try_from(rect.bottom.saturating_sub(rect.top)).unwrap_or(config.height);
                if cw > 0 && ch > 0 {
                    state.width = cw;
                    state.height = ch;
                }
            }

            let dcomp = if let Some(mut dc) = dcomp_dev.take() {
                if dc.bind_hwnd(hwnd, state.width, state.height) {
                    let shared = Arc::new(Mutex::new(dc));
                    register_direct_composition(hwnd as usize, Arc::clone(&shared));
                    Some(shared)
                } else {
                    drop(dc);
                    // Recreate without `WS_EX_NOREDIRECTIONBITMAP` so standard Win32/GDI fallback works.
                    // SAFETY: Clear user data and destroy the failed DirectComposition window.
                    unsafe {
                        let _ = SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                        let _ = DestroyWindow(hwnd);
                    }
                    // SAFETY: Valid registered class name, null-terminated UTF-16 title, valid `hinstance`.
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
                    if hwnd.is_null() {
                        return Err(DiamUiError::PlatformInitFailed);
                    }
                    // SAFETY: Reinstall `state_ptr` on the fallback window handle.
                    let _ = unsafe { SetWindowLongPtrW(hwnd, GWLP_USERDATA, state_ptr) };
                    if config.resizable {
                        let _ = unsafe {
                            SetWindowPos(hwnd, ptr::null_mut(), 0, 0, 0, 0, SWP_FRAMECHANGED)
                        };
                    }
                    None
                }
            } else {
                None
            };
            let _ = state.coalescer.drain();
            let backdrop = WindowBackdrop::from_backdrop_mode(config.backdrop);

            let window = Self {
                hinstance,
                hwnd,
                dwmapi,
                gdi32,
                dcomp,
                backdrop,
                state,
                bgra_scratch: Vec::new(),
            };
            window.apply_dwm_backdrop(backdrop, theme.dark_mode);
            Ok(window)
        }

        /// Returns `true` when `DirectComposition` per-pixel alpha compositing is active.
        #[must_use]
        pub const fn has_direct_composition(&self) -> bool {
            self.dcomp.is_some()
        }

        /// Returns a thread-safe wake handle for this window.
        #[must_use]
        pub fn wakeup_handle(&self) -> Win32DispatcherWakeup {
            Win32DispatcherWakeup {
                hwnd: self.hwnd as usize,
            }
        }

        /// Returns the active Windows 11 DWM backdrop material for this window.
        #[must_use]
        pub const fn backdrop(&self) -> WindowBackdrop {
            self.backdrop
        }

        /// Updates the Windows 11 DWM backdrop material and reapplies blur-behind state.
        pub fn set_backdrop(&mut self, backdrop: WindowBackdrop) {
            self.backdrop = backdrop;
            self.apply_dwm_backdrop(backdrop, self.state.theme.dark_mode);
        }

        fn apply_dwm_backdrop(&self, backdrop: WindowBackdrop, dark_mode: bool) {
            type DwmSetAttrFn = unsafe extern "system" fn(Hwnd, u32, *const c_void, u32) -> i32;
            type DwmExtendFn = unsafe extern "system" fn(Hwnd, *const Margins) -> i32;

            if self.dwmapi.is_null() {
                return;
            }

            let translucent = backdrop.is_translucent();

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
                let margins = if translucent {
                    Margins {
                        cx_left_width: -1,
                        cx_right_width: -1,
                        cy_top_height: -1,
                        cy_bottom_height: -1,
                    }
                } else {
                    Margins {
                        cx_left_width: 0,
                        cx_right_width: 0,
                        cy_top_height: 1,
                        cy_bottom_height: 0,
                    }
                };
                // SAFETY: `margins` is a valid initialized stack struct.
                let _ = unsafe { extend(self.hwnd, &raw const margins) };
            }

            // SAFETY: `self.dwmapi` is non-null and symbol name is null-terminated.
            let set_attr_sym = unsafe {
                GetProcAddress(self.dwmapi, c"DwmSetWindowAttribute".as_ptr().cast::<u8>())
            };
            let mut backdrop_attr_ok = false;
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
                // SAFETY: `self.hwnd` is a valid live window handle.
                let corner_pref: i32 = if unsafe { IsZoomed(self.hwnd) } != 0 {
                    1 // DWMWCP_DONOTROUND: flush edge-to-edge when maximized
                } else {
                    DWMWCP_ROUND
                };
                // SAFETY: `corner_pref` is a valid `i32` (4 bytes).
                let _ = unsafe {
                    set_attr(
                        self.hwnd,
                        DWMWA_WINDOW_CORNER_PREFERENCE,
                        (&raw const corner_pref).cast::<c_void>(),
                        4,
                    )
                };
                let border_none: u32 = DWMWA_COLOR_NONE;
                // SAFETY: `border_none` is a valid `u32` (4 bytes).
                let _ = unsafe {
                    set_attr(
                        self.hwnd,
                        DWMWA_BORDER_COLOR,
                        (&raw const border_none).cast::<c_void>(),
                        4,
                    )
                };
                let backdrop_type = backdrop.dwm_system_backdrop_type();
                // SAFETY: `backdrop_type` is a valid `i32` (4 bytes).
                let hr = unsafe {
                    set_attr(
                        self.hwnd,
                        DWMWA_SYSTEMBACKDROP_TYPE,
                        (&raw const backdrop_type).cast::<c_void>(),
                        4,
                    )
                };
                backdrop_attr_ok = hr >= 0;
            }

            if !translucent || !backdrop_attr_ok {
                self.apply_dwm_blur_behind(translucent);
            }
        }

        fn apply_dwm_blur_behind(&self, enable: bool) {
            type DwmEnableBlurBehindFn =
                unsafe extern "system" fn(Hwnd, *const DwmBlurBehind) -> i32;
            type CreateRectRgnFn = unsafe extern "system" fn(i32, i32, i32, i32) -> *mut c_void;
            type DeleteObjectFn = unsafe extern "system" fn(*mut c_void) -> i32;

            // SAFETY: `self.dwmapi` is non-null and symbol name is null-terminated.
            let blur_sym = unsafe {
                GetProcAddress(
                    self.dwmapi,
                    c"DwmEnableBlurBehindWindow".as_ptr().cast::<u8>(),
                )
            };
            if blur_sym.is_null() {
                return;
            }
            // SAFETY: Signature matches `DwmEnableBlurBehindWindow`.
            let enable_blur: DwmEnableBlurBehindFn = unsafe { core::mem::transmute(blur_sym) };

            if !enable {
                let bb = DwmBlurBehind {
                    dw_flags: DWM_BB_ENABLE | DWM_BB_TRANSITIONONMAXIMIZED,
                    f_enable: 0,
                    h_rgn_blur: ptr::null_mut(),
                    f_transition_on_maximized: 1,
                };
                // SAFETY: `bb` and `self.hwnd` are valid for the duration of the call.
                let _ = unsafe { enable_blur(self.hwnd, &raw const bb) };
                return;
            }

            if self.gdi32.is_null() {
                return;
            }
            // SAFETY: `self.gdi32` is non-null and symbols are null-terminated.
            let rgn_sym =
                unsafe { GetProcAddress(self.gdi32, c"CreateRectRgn".as_ptr().cast::<u8>()) };
            let del_sym =
                unsafe { GetProcAddress(self.gdi32, c"DeleteObject".as_ptr().cast::<u8>()) };
            if rgn_sym.is_null() || del_sym.is_null() {
                return;
            }
            // SAFETY: Signatures match the corresponding GDI functions.
            let create_rgn: CreateRectRgnFn = unsafe { core::mem::transmute(rgn_sym) };
            let delete_obj: DeleteObjectFn = unsafe { core::mem::transmute(del_sym) };
            // Empty blur region instructs DWM to honor swapchain per-pixel alpha
            // rather than forcing an opaque backing over the client area.
            // SAFETY: Creating a region handle with valid integer bounds.
            let rgn = unsafe { create_rgn(0, 0, -1, -1) };
            if rgn.is_null() {
                return;
            }
            let bb = DwmBlurBehind {
                dw_flags: DWM_BB_ENABLE | DWM_BB_BLURREGION | DWM_BB_TRANSITIONONMAXIMIZED,
                f_enable: 1,
                h_rgn_blur: rgn,
                f_transition_on_maximized: 0,
            };
            // SAFETY: `bb` and `self.hwnd` are valid for the duration of the call.
            let _ = unsafe { enable_blur(self.hwnd, &raw const bb) };
            // SAFETY: `rgn` was verified non-null and returned by `CreateRectRgn`.
            let _ = unsafe { delete_obj(rgn) };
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
            if self.state.dwm_dirty {
                self.state.dwm_dirty = false;
                self.apply_dwm_backdrop(self.backdrop, self.state.theme.dark_mode);
            }
            self.state.coalescer.drain()
        }

        fn set_dark_mode(&mut self, dark_mode: bool) {
            if self.state.theme.dark_mode != dark_mode {
                self.state.theme.dark_mode = dark_mode;
                self.apply_dwm_backdrop(self.backdrop, dark_mode);
            }
        }

        fn set_backdrop_mode(&mut self, mode: crate::BackdropMode) {
            let next = WindowBackdrop::from_backdrop_mode(mode);
            if self.backdrop != next {
                self.set_backdrop(next);
            }
        }

        fn is_maximized(&self) -> bool {
            // SAFETY: `self.hwnd` is a valid live window handle.
            !self.hwnd.is_null() && unsafe { IsZoomed(self.hwnd) } != 0
        }

        fn perform_window_action(&mut self, action: WindowAction) {
            if self.hwnd.is_null() {
                return;
            }
            match action {
                WindowAction::Minimize => {
                    // SAFETY: `self.hwnd` is a valid live window handle.
                    let _ = unsafe { ShowWindow(self.hwnd, SW_MINIMIZE) };
                }
                WindowAction::ToggleMaximize => {
                    let cmd = if self.is_maximized() {
                        SW_RESTORE
                    } else {
                        SW_MAXIMIZE
                    };
                    // SAFETY: `self.hwnd` is a valid live window handle.
                    let _ = unsafe { ShowWindow(self.hwnd, cmd) };
                }
                WindowAction::Close => {
                    // SAFETY: `self.hwnd` is a valid live window handle.
                    let _ = unsafe { PostMessageW(self.hwnd, WM_CLOSE, 0, 0) };
                }
            }
        }

        #[allow(clippy::cast_possible_wrap, clippy::too_many_lines)]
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

            if width == 0 || height == 0 {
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
            let use_dcomp = self.dcomp.is_some();
            for &[r, g, b, a] in rgba
                .as_chunks::<4>()
                .0
                .iter()
                .take((width as usize).saturating_mul(height as usize))
            {
                if use_dcomp {
                    let af = u16::from(a);
                    let pr = u8::try_from((u16::from(r) * af + 127) / 255).unwrap_or(r);
                    let pg = u8::try_from((u16::from(g) * af + 127) / 255).unwrap_or(g);
                    let pb = u8::try_from((u16::from(b) * af + 127) / 255).unwrap_or(b);
                    self.bgra_scratch.push(pb);
                    self.bgra_scratch.push(pg);
                    self.bgra_scratch.push(pr);
                    self.bgra_scratch.push(a);
                } else {
                    self.bgra_scratch.push(b);
                    self.bgra_scratch.push(g);
                    self.bgra_scratch.push(r);
                    self.bgra_scratch.push(a);
                }
            }
            if let Some(dcomp) = &self.dcomp
                && let Ok(mut dc) = dcomp.lock()
                && dc
                    .present_cpu_bgra8(width, height, &self.bgra_scratch, 1)
                    .is_ok()
            {
                return;
            }
            if self.gdi32.is_null() {
                return;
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
                unregister_direct_composition(self.hwnd as usize);
            }
            self.dcomp = None;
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
    Win32DirectComposition, Win32DispatcherWakeup, Win32Window, can_load_library, has_proc_address,
    lookup_direct_composition, probe_power_state, probe_theme_info,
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
pub struct Win32Window {
    backdrop: WindowBackdrop,
}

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

    /// Returns the stored backdrop material setting.
    #[must_use]
    pub const fn backdrop(&self) -> WindowBackdrop {
        self.backdrop
    }

    /// Updates the stored backdrop material setting (no-op off Windows).
    pub fn set_backdrop(&mut self, backdrop: WindowBackdrop) {
        self.backdrop = backdrop;
    }

    /// Always returns `false` off Windows.
    #[must_use]
    pub const fn has_direct_composition(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::{WindowBackdrop, encode_utf16_null};
    use crate::BackdropMode;

    #[test]
    fn utf16_encoding_is_null_terminated() {
        let buf = encode_utf16_null("diam-ui");
        assert_eq!(buf.last().copied(), Some(0));
        assert_eq!(buf.len(), 8);
    }

    #[test]
    fn window_backdrop_dwm_values_and_mappings() {
        assert_eq!(WindowBackdrop::default(), WindowBackdrop::Acrylic);
        assert_eq!(WindowBackdrop::None.dwm_system_backdrop_type(), 1);
        assert_eq!(WindowBackdrop::Mica.dwm_system_backdrop_type(), 2);
        assert_eq!(WindowBackdrop::Acrylic.dwm_system_backdrop_type(), 3);
        assert_eq!(WindowBackdrop::MicaAlt.dwm_system_backdrop_type(), 4);

        assert_eq!(
            WindowBackdrop::from_backdrop_mode(BackdropMode::Auto),
            WindowBackdrop::Acrylic
        );
        assert_eq!(
            WindowBackdrop::from_backdrop_mode(BackdropMode::NativeAcrylic),
            WindowBackdrop::Acrylic
        );
        assert_eq!(
            WindowBackdrop::from_backdrop_mode(BackdropMode::ShaderBlur),
            WindowBackdrop::Mica
        );
        assert_eq!(
            WindowBackdrop::from_backdrop_mode(BackdropMode::Opaque),
            WindowBackdrop::None
        );

        assert!(!WindowBackdrop::None.is_translucent());
        assert!(WindowBackdrop::Acrylic.is_translucent());
        assert!(WindowBackdrop::Mica.is_translucent());
        assert!(WindowBackdrop::MicaAlt.is_translucent());
    }

    #[test]
    fn dwm_reapply_predicate_covers_lifecycle_messages() {
        assert!(super::should_reapply_dwm_on_message(0x031E, 0, 1280, 720)); // WM_DWMCOMPOSITIONCHANGED
        assert!(super::should_reapply_dwm_on_message(0x031A, 0, 1280, 720)); // WM_THEMECHANGED
        assert!(super::should_reapply_dwm_on_message(0x001A, 0, 1280, 720)); // WM_SETTINGCHANGE
        assert!(super::should_reapply_dwm_on_message(0x0006, 1, 1280, 720)); // WM_ACTIVATE
        assert!(super::should_reapply_dwm_on_message(0x0005, 0, 1280, 720)); // WM_SIZE restored
        assert!(super::should_reapply_dwm_on_message(0x0005, 2, 1920, 1080)); // WM_SIZE maximized
        assert!(!super::should_reapply_dwm_on_message(0x0005, 1, 0, 0)); // WM_SIZE minimized
        assert!(!super::should_reapply_dwm_on_message(0x0005, 0, 0, 0)); // zero-size
        assert!(!super::should_reapply_dwm_on_message(0x0200, 0, 1280, 720)); // WM_MOUSEMOVE
    }

    #[test]
    fn borderless_hit_test_classifies_edges_caption_and_buttons() {
        assert_eq!(
            super::hit_test_borderless_frame(0, 0, 1280, 720, false),
            super::HTTOPLEFT
        );
        assert_eq!(
            super::hit_test_borderless_frame(1279, 0, 1280, 720, false),
            super::HTTOPRIGHT
        );
        assert_eq!(
            super::hit_test_borderless_frame(0, 719, 1280, 720, false),
            super::HTBOTTOMLEFT
        );
        assert_eq!(
            super::hit_test_borderless_frame(1279, 719, 1280, 720, false),
            super::HTBOTTOMRIGHT
        );
        assert_eq!(
            super::hit_test_borderless_frame(2, 300, 1280, 720, false),
            super::HTLEFT
        );
        assert_eq!(
            super::hit_test_borderless_frame(1277, 300, 1280, 720, false),
            super::HTRIGHT
        );
        assert_eq!(
            super::hit_test_borderless_frame(400, 2, 1280, 720, false),
            super::HTTOP
        );
        assert_eq!(
            super::hit_test_borderless_frame(400, 717, 1280, 720, false),
            super::HTBOTTOM
        );
        assert_eq!(
            super::hit_test_borderless_frame(400, 18, 1280, 720, false),
            super::HTCAPTION
        );
        assert_eq!(
            super::hit_test_borderless_frame(1142, 18, 1280, 720, false),
            super::HTCLIENT
        );
        assert_eq!(
            super::hit_test_borderless_frame(1279, 0, 1280, 720, true),
            super::HTCLIENT
        );
        assert_eq!(
            super::hit_test_borderless_frame(400, 2, 1280, 720, true),
            super::HTCAPTION
        );
        assert_eq!(
            super::hit_test_borderless_frame(400, 200, 1280, 720, false),
            super::HTCLIENT
        );
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn win32_dwm_and_user32_symbols_resolve() {
        assert!(super::can_load_library("user32.dll"));
        assert!(super::can_load_library("dwmapi.dll"));
        assert!(super::can_load_library("gdi32.dll"));
        assert!(super::can_load_library("dcomp.dll"));
        assert!(super::can_load_library("d3d11.dll"));
        assert!(super::has_proc_address(
            "dwmapi.dll",
            b"DwmSetWindowAttribute\0"
        ));
        assert!(super::has_proc_address(
            "dwmapi.dll",
            b"DwmExtendFrameIntoClientArea\0"
        ));
        assert!(super::has_proc_address(
            "dwmapi.dll",
            b"DwmEnableBlurBehindWindow\0"
        ));
        assert!(super::has_proc_address(
            "dcomp.dll",
            b"DCompositionCreateDevice\0"
        ));
        assert!(super::has_proc_address("d3d11.dll", b"D3D11CreateDevice\0"));
        assert!(super::has_proc_address("gdi32.dll", b"CreateRectRgn\0"));
        assert!(super::has_proc_address("gdi32.dll", b"DeleteObject\0"));
    }
}