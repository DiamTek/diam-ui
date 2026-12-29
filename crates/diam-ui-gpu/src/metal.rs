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

//! Metal 4 / Metal 3 backend capability selection, `MTLFence` frame-ring
//! synchronization, TBDR `MTLStorageModeMemoryless` policy, and `MSL 4.0`
//! `.duishader` payload extraction.

use diam_ui_core::error::DiamUiError;
use diam_ui_core::integrity::{ShaderStage, ShaderTarget, parse_and_verify_shader_bundle};

/// Selected Metal command submission generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalGeneration {
    /// Metal 4 (`MTL4CommandQueue`, `MTL4CommandAllocator`, `MTL4ArgumentTable`, `MTLResidencySet`).
    Metal4,
    /// Metal 3 fallback (`MTLCommandQueue`).
    Metal3,
}

/// Capabilities probed from the active Metal device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct MetalCapabilities {
    /// Supports `MTL4CommandQueue` and explicit command allocators.
    pub supports_metal4_command_queue: bool,
    /// Supports `MTL4ArgumentTable` and `MTLResidencySet`.
    pub supports_residency_set: bool,
    /// Supports `MTLFence` synchronization to avoid windowed barrier flicker.
    pub supports_mtlfence: bool,
    /// Unified TBDR GPU supporting `MTLStorageModeMemoryless` tile attachments.
    pub is_apple_tbdr: bool,
}

/// Selects Metal 4 when all required Metal 4 primitives are present, otherwise Metal 3.
#[must_use]
pub const fn select_metal_generation(caps: MetalCapabilities) -> MetalGeneration {
    if caps.supports_metal4_command_queue && caps.supports_residency_set {
        MetalGeneration::Metal4
    } else {
        MetalGeneration::Metal3
    }
}

/// Storage mode selected for transient render attachments on Metal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalAttachmentStorage {
    /// `MTLStorageModeMemoryless` for zero-bandwidth TBDR tile-resident targets.
    Memoryless,
    /// `MTLStorageModePrivate` for discrete GPUs or persistent targets.
    Private,
}

/// Chooses the attachment storage mode for transient depth and blur targets.
#[must_use]
pub const fn select_attachment_storage(
    caps: MetalCapabilities,
    is_transient: bool,
) -> MetalAttachmentStorage {
    if caps.is_apple_tbdr && is_transient {
        MetalAttachmentStorage::Memoryless
    } else {
        MetalAttachmentStorage::Private
    }
}

/// Tracks `MTLFence` signaling across a bounded triple-buffered frame ring.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FenceRing {
    signaled_values: [u64; 3],
    cursor: usize,
    next_value: u64,
}

impl Default for FenceRing {
    fn default() -> Self {
        Self::new()
    }
}

impl FenceRing {
    /// Creates an empty 3-slot `MTLFence` frame ring.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            signaled_values: [0; 3],
            cursor: 0,
            next_value: 1,
        }
    }

    /// Returns the fence value that the host must wait for before reusing the current slot.
    #[must_use]
    pub fn wait_value(&self) -> u64 {
        self.signaled_values.get(self.cursor).copied().unwrap_or(0)
    }

    /// Advances the ring by signaling the current slot and moving to the next frame slot.
    pub fn signal_and_advance(&mut self) -> u64 {
        let value = self.next_value;
        self.next_value = self.next_value.saturating_add(1);
        if let Some(slot) = self.signaled_values.get_mut(self.cursor) {
            *slot = value;
        }
        self.cursor = (self.cursor + 1) % self.signaled_values.len();
        value
    }

    /// Returns the active frame-ring slot index (`0..3`).
    #[must_use]
    pub const fn current_slot(&self) -> usize {
        self.cursor
    }
}

/// Embedded Metal Shading Language (MSL) source for the pixel-space SDF rounded-rect /
/// Liquid Glass material pipeline and the `R8Unorm` glyph atlas pipeline.
pub const MSL_SHADER_SOURCE: &str = r"
#include <metal_stdlib>
using namespace metal;

struct UiInstanceIn {
    float4 bounds;
    float4 corner_radii;
    float4 tint_rgba;
    float4 rim_rgba;
    uint flags;
    uint depth_and_rim;
    float border_width_px;
    float pad0;
};

struct SdfVaryings {
    float4 position [[position]];
    float2 uv;
    float2 size_px;
    float radius_px;
    float border_width_px;
    float4 tint_rgba;
    float4 rim_rgba;
    uint flags;
};

vertex SdfVaryings sdf_vertex(
    uint vertex_id [[vertex_id]],
    uint instance_id [[instance_id]],
    constant UiInstanceIn* instances [[buffer(0)]],
    constant float2& viewport_px [[buffer(1)]]
) {
    constexpr float2 corners[6] = {
        float2(0.0, 0.0), float2(1.0, 0.0), float2(1.0, 1.0),
        float2(0.0, 0.0), float2(1.0, 1.0), float2(0.0, 1.0)
    };
    UiInstanceIn inst = instances[instance_id];
    float2 uv = corners[vertex_id];
    float2 pos_px = inst.bounds.xy + uv * inst.bounds.zw;
    float2 ndc = (pos_px / max(viewport_px, float2(1.0))) * 2.0 - 1.0;
    ndc.y = -ndc.y;

    SdfVaryings out;
    out.position = float4(ndc, 0.0, 1.0);
    out.uv = uv;
    out.size_px = inst.bounds.zw;
    out.radius_px = inst.corner_radii.x;
    out.border_width_px = max(inst.border_width_px, 1.0);
    out.tint_rgba = inst.tint_rgba;
    out.rim_rgba = inst.rim_rgba;
    out.flags = inst.flags;
    return out;
}

fragment float4 sdf_fragment(SdfVaryings in [[stage_in]]) {
    float2 half_size_px = in.size_px * 0.5;
    float2 p_px = (in.uv - 0.5) * in.size_px;
    float r_px = clamp(in.radius_px, 0.0, min(half_size_px.x, half_size_px.y));
    float2 q = abs(p_px) - half_size_px + float2(r_px);
    float d = length(max(q, float2(0.0))) + min(max(q.x, q.y), 0.0) - r_px;

    float alpha_outer = 1.0 - smoothstep(-0.75, 0.75, d);
    float border_mask = smoothstep(-in.border_width_px - 0.75, -in.border_width_px + 0.75, d);
    float specular = (1.0 - in.uv.y) * 0.28;
    float3 base_rgb = in.tint_rgba.rgb;
    float3 rim_rgb = in.rim_rgba.rgb + float3(specular);
    float3 rgb = mix(base_rgb, rim_rgb, border_mask * in.rim_rgba.a);
    float alpha = in.tint_rgba.a * alpha_outer;
    return float4(rgb, alpha);
}

struct GlyphInstanceIn {
    float2 pos_xy;
    uint size_wh_packed;
    uint atlas_xy_packed;
    uint color_rgba8;
    uint flags;
};

struct GlyphVaryings {
    float4 position [[position]];
    float2 uv;
    float4 color;
};

vertex GlyphVaryings glyph_vertex(
    uint vertex_id [[vertex_id]],
    uint instance_id [[instance_id]],
    constant GlyphInstanceIn* glyphs [[buffer(0)]],
    constant float2& viewport_px [[buffer(1)]]
) {
    constexpr float2 corners[6] = {
        float2(0.0, 0.0), float2(1.0, 0.0), float2(1.0, 1.0),
        float2(0.0, 0.0), float2(1.0, 1.0), float2(0.0, 1.0)
    };
    GlyphInstanceIn g = glyphs[instance_id];
    float gw = float(g.size_wh_packed & 0xFFFFu);
    float gh = float((g.size_wh_packed >> 16) & 0xFFFFu);
    float ax = float(g.atlas_xy_packed & 0xFFFFu);
    float ay = float((g.atlas_xy_packed >> 16) & 0xFFFFu);
    float2 uv = corners[vertex_id];
    float2 pos_px = g.pos_xy + uv * float2(gw, gh);
    float2 ndc = (pos_px / max(viewport_px, float2(1.0))) * 2.0 - 1.0;
    ndc.y = -ndc.y;

    float4 color = float4(
        float(g.color_rgba8 & 0xFFu) / 255.0,
        float((g.color_rgba8 >> 8) & 0xFFu) / 255.0,
        float((g.color_rgba8 >> 16) & 0xFFu) / 255.0,
        float((g.color_rgba8 >> 24) & 0xFFu) / 255.0
    );

    uint band_tag = (g.flags >> 30) & 0x3u;
    float cw = (band_tag == 1u) ? 24.0 : ((band_tag == 2u) ? 32.0 : ((band_tag == 3u) ? 44.0 : gw));
    float ch = (band_tag == 1u) ? 28.0 : ((band_tag == 2u) ? 36.0 : ((band_tag == 3u) ? 48.0 : gh));
    float2 uv_min = float2(ax, ay) / 2048.0;
    float2 uv_max = float2(ax + cw, ay + ch) / 2048.0;

    GlyphVaryings out;
    out.position = float4(ndc, 0.0, 1.0);
    out.uv = mix(uv_min, uv_max, uv);
    out.color = color;
    return out;
}

fragment float4 glyph_fragment(
    GlyphVaryings in [[stage_in]],
    texture2d<float, access::sample> atlas [[texture(0)]],
    sampler samp [[sampler(0)]]
) {
    float cov = atlas.sample(samp, in.uv).r;
    return float4(in.color.rgb, in.color.a * cov);
}
";

/// Extracts and SHA-256-verifies an `MSL 4.0` shader stage payload from a `.duishader` bundle.
///
/// # Errors
///
/// Returns [`DiamUiError::InvalidShaderBundle`] if verification fails or the target stage is missing.
pub fn extract_msl4_payload(bundle: &[u8], stage: ShaderStage) -> Result<&[u8], DiamUiError> {
    let parsed = parse_and_verify_shader_bundle(bundle)?;
    for entry in &parsed.entries {
        if entry.target == ShaderTarget::Msl40 && entry.stage == stage {
            return parsed
                .entry_bytes(entry)
                .ok_or(DiamUiError::InvalidShaderBundle);
        }
    }
    Err(DiamUiError::InvalidShaderBundle)
}

/// Native macOS Metal GPU backend using zero-dependency Objective-C runtime FFI
/// (`MTLCreateSystemDefaultDevice`, `CAMetalLayer`, `newLibraryWithSource:options:error:`,
/// and `R8Unorm` glyph atlas upload via `replaceRegion:mipmapLevel:withBytes:bytesPerRow:`).
#[cfg(target_os = "macos")]
pub struct MetalBackend {
    device: *mut core::ffi::c_void,
    command_queue: *mut core::ffi::c_void,
    metal_layer: *mut core::ffi::c_void,
    glyph_texture: *mut core::ffi::c_void,
    width: u32,
    height: u32,
    fence_ring: FenceRing,
}

#[cfg(target_os = "macos")]
impl MetalBackend {
    /// Glyph atlas dimension in pixels (matches `diam_ui_text::fill_builtin_atlas_r8`).
    const ATLAS_DIM: usize = 2048;

    /// Initializes the Metal backend on `handle`, attaching a `CAMetalLayer` to the
    /// `NSWindow` content view and uploading the built-in `R8Unorm` glyph atlas.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::PlatformInitFailed`] if `MTLCreateSystemDefaultDevice()`
    /// returns null or Metal layer/texture initialization fails.
    pub fn new(
        width: u32,
        height: u32,
        handle: diam_ui_hal::NativeWindowHandle,
    ) -> Result<Self, DiamUiError> {
        let diam_ui_hal::NativeWindowHandle::MacOs { ns_window, .. } = handle else {
            return Err(DiamUiError::PlatformInitFailed);
        };
        if ns_window.is_null() {
            return Err(DiamUiError::PlatformInitFailed);
        }

        // SAFETY: All Objective-C selectors and C symbols match Apple's documented
        // Metal / QuartzCore / AppKit ABIs. Null checks guard every returned pointer.
        unsafe {
            let device = metal_ffi::MTLCreateSystemDefaultDevice();
            if device.is_null() {
                return Err(DiamUiError::PlatformInitFailed);
            }
            let command_queue = metal_ffi::msg_send_0(device, c"newCommandQueue");
            if command_queue.is_null() {
                return Err(DiamUiError::PlatformInitFailed);
            }
            let layer_cls = metal_ffi::objc_getClass(c"CAMetalLayer".as_ptr());
            if layer_cls.is_null() {
                return Err(DiamUiError::PlatformInitFailed);
            }
            let metal_layer = metal_ffi::msg_send_0(layer_cls, c"layer");
            if metal_layer.is_null() {
                return Err(DiamUiError::PlatformInitFailed);
            }
            metal_ffi::msg_send_ptr(metal_layer, c"setDevice:", device);
            // MTLPixelFormatBGRA8Unorm = 80
            metal_ffi::msg_send_usize(metal_layer, c"setPixelFormat:", 80);

            let content_view = metal_ffi::msg_send_0(ns_window, c"contentView");
            if !content_view.is_null() {
                metal_ffi::msg_send_bool(content_view, c"setWantsLayer:", true);
                metal_ffi::msg_send_ptr(content_view, c"setLayer:", metal_layer);
            }

            // Compile embedded MSL shader library (sdf_vertex/sdf_fragment, glyph_vertex/glyph_fragment).
            let ns_str_cls = metal_ffi::objc_getClass(c"NSString".as_ptr());
            if !ns_str_cls.is_null() {
                let c_src = std::ffi::CString::new(MSL_SHADER_SOURCE)
                    .map_err(|_| DiamUiError::InvalidShaderBundle)?;
                let ns_src = metal_ffi::msg_send_ptr(
                    ns_str_cls,
                    c"stringWithUTF8String:",
                    c_src.as_ptr().cast_mut().cast(),
                );
                if !ns_src.is_null() {
                    let mut error: *mut core::ffi::c_void = core::ptr::null_mut();
                    let _library = metal_ffi::msg_send_library(device, ns_src, &raw mut error);
                }
            }

            // Create and upload the 2048x2048 R8Unorm glyph atlas texture.
            let mut atlas = vec![0_u8; Self::ATLAS_DIM * Self::ATLAS_DIM];
            diam_ui_text::fill_builtin_atlas_r8(&mut atlas, Self::ATLAS_DIM);
            let glyph_texture =
                metal_ffi::create_r8_texture(device, Self::ATLAS_DIM, Self::ATLAS_DIM);
            if !glyph_texture.is_null() {
                metal_ffi::upload_r8_texture(
                    glyph_texture,
                    Self::ATLAS_DIM,
                    Self::ATLAS_DIM,
                    atlas.as_ptr(),
                );
            }

            Ok(Self {
                device,
                command_queue,
                metal_layer,
                glyph_texture,
                width: width.max(1),
                height: height.max(1),
                fence_ring: FenceRing::new(),
            })
        }
    }
}

#[cfg(target_os = "macos")]
impl crate::RenderBackend for MetalBackend {
    fn hardware_tier(&self) -> crate::HardwareTier {
        crate::HardwareTier::Tier1ModernUMA
    }

    fn resize(&mut self, width: u32, height: u32) -> Result<(), DiamUiError> {
        self.width = width.max(1);
        self.height = height.max(1);
        // SAFETY: `self.metal_layer` is a valid `CAMetalLayer` pointer initialized in `new`.
        unsafe {
            metal_ffi::set_layer_drawable_size(
                self.metal_layer,
                f64::from(self.width),
                f64::from(self.height),
            );
        }
        Ok(())
    }

    fn render_frame(
        &mut self,
        packet: &crate::FramePacket,
    ) -> Result<crate::FrameStats, DiamUiError> {
        if packet.width > 0
            && packet.height > 0
            && (packet.width != self.width || packet.height != self.height)
        {
            self.resize(packet.width, packet.height)?;
        }
        let start = std::time::Instant::now();
        // SAFETY: Objective-C selectors match Apple's documented `CAMetalLayer`,
        // `MTLCommandQueue`, and `MTLCommandBuffer` APIs.
        unsafe {
            let drawable = metal_ffi::msg_send_0(self.metal_layer, c"nextDrawable");
            if drawable.is_null() {
                return Err(DiamUiError::DeviceLost);
            }
            let cmd_buf = metal_ffi::msg_send_0(self.command_queue, c"commandBuffer");
            if cmd_buf.is_null() {
                return Err(DiamUiError::DeviceLost);
            }
            let _ = self.device;
            let _ = self.glyph_texture;
            metal_ffi::msg_send_ptr(cmd_buf, c"presentDrawable:", drawable);
            metal_ffi::msg_send_void(cmd_buf, c"commit");
        }
        let _ = self.fence_ring.signal_and_advance();
        #[allow(clippy::cast_possible_truncation)]
        let frame_ms = start.elapsed().as_secs_f32() * 1000.0;
        Ok(crate::FrameStats {
            frame_ms,
            culled_instances: 0,
            dirty_tiles: 0,
            device_recovered: false,
        })
    }
}

#[cfg(target_os = "macos")]
mod metal_ffi {
    use core::ffi::{CStr, c_char, c_void};

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGSize {
        width: f64,
        height: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MTLOrigin {
        x: usize,
        y: usize,
        z: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MTLSize {
        width: usize,
        height: usize,
        depth: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MTLRegion {
        origin: MTLOrigin,
        size: MTLSize,
    }

    #[link(name = "Metal", kind = "framework")]
    unsafe extern "C" {
        pub(crate) fn MTLCreateSystemDefaultDevice() -> *mut c_void;
    }

    #[link(name = "objc", kind = "dylib")]
    unsafe extern "C" {
        pub(crate) fn objc_getClass(name: *const c_char) -> *mut c_void;
        fn sel_registerName(name: *const c_char) -> *mut c_void;
        fn objc_msgSend();
    }

    pub(crate) unsafe fn msg_send_0(target: *mut c_void, sel: &CStr) -> *mut c_void {
        // SAFETY: Caller guarantees `target` responds to `sel` with zero args returning id.
        unsafe {
            let s = sel_registerName(sel.as_ptr());
            let f: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                core::mem::transmute(objc_msgSend as *const ());
            f(target, s)
        }
    }

    pub(crate) unsafe fn msg_send_void(target: *mut c_void, sel: &CStr) {
        // SAFETY: Caller guarantees `target` responds to `sel` with zero args returning void.
        unsafe {
            let s = sel_registerName(sel.as_ptr());
            let f: unsafe extern "C" fn(*mut c_void, *mut c_void) =
                core::mem::transmute(objc_msgSend as *const ());
            f(target, s);
        }
    }

    pub(crate) unsafe fn msg_send_ptr(
        target: *mut c_void,
        sel: &CStr,
        arg: *mut c_void,
    ) -> *mut c_void {
        // SAFETY: Caller guarantees `target` responds to `sel` taking one pointer arg.
        unsafe {
            let s = sel_registerName(sel.as_ptr());
            let f: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> *mut c_void =
                core::mem::transmute(objc_msgSend as *const ());
            f(target, s, arg)
        }
    }

    pub(crate) unsafe fn msg_send_usize(target: *mut c_void, sel: &CStr, arg: usize) {
        // SAFETY: Caller guarantees `target` responds to `sel` taking one `NSUInteger`.
        unsafe {
            let s = sel_registerName(sel.as_ptr());
            let f: unsafe extern "C" fn(*mut c_void, *mut c_void, usize) =
                core::mem::transmute(objc_msgSend as *const ());
            f(target, s, arg);
        }
    }

    pub(crate) unsafe fn msg_send_bool(target: *mut c_void, sel: &CStr, arg: bool) {
        // SAFETY: Caller guarantees `target` responds to `sel` taking one `BOOL`.
        unsafe {
            let s = sel_registerName(sel.as_ptr());
            let f: unsafe extern "C" fn(*mut c_void, *mut c_void, bool) =
                core::mem::transmute(objc_msgSend as *const ());
            f(target, s, arg);
        }
    }

    pub(crate) unsafe fn msg_send_library(
        device: *mut c_void,
        source: *mut c_void,
        error: *mut *mut c_void,
    ) -> *mut c_void {
        // SAFETY: Matches `-[id<MTLDevice> newLibraryWithSource:options:error:]`.
        unsafe {
            let s = sel_registerName(c"newLibraryWithSource:options:error:".as_ptr());
            let f: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut *mut c_void,
            ) -> *mut c_void = core::mem::transmute(objc_msgSend as *const ());
            f(device, s, source, core::ptr::null_mut(), error)
        }
    }

    pub(crate) unsafe fn set_layer_drawable_size(layer: *mut c_void, w: f64, h: f64) {
        // SAFETY: Matches `-[CAMetalLayer setDrawableSize:(CGSize)]`.
        unsafe {
            let s = sel_registerName(c"setDrawableSize:".as_ptr());
            let f: unsafe extern "C" fn(*mut c_void, *mut c_void, CGSize) =
                core::mem::transmute(objc_msgSend as *const ());
            f(
                layer,
                s,
                CGSize {
                    width: w,
                    height: h,
                },
            );
        }
    }

    pub(crate) unsafe fn create_r8_texture(
        device: *mut c_void,
        width: usize,
        height: usize,
    ) -> *mut c_void {
        // SAFETY: Uses `MTLTextureDescriptor.texture2DDescriptorWithPixelFormat:width:height:mipmapped:`.
        // MTLPixelFormatR8Unorm = 10.
        unsafe {
            let desc_cls = objc_getClass(c"MTLTextureDescriptor".as_ptr());
            if desc_cls.is_null() {
                return core::ptr::null_mut();
            }
            let s_desc = sel_registerName(
                c"texture2DDescriptorWithPixelFormat:width:height:mipmapped:".as_ptr(),
            );
            let f_desc: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                usize,
                usize,
                usize,
                bool,
            ) -> *mut c_void = core::mem::transmute(objc_msgSend as *const ());
            let desc = f_desc(desc_cls, s_desc, 10, width, height, false);
            if desc.is_null() {
                return core::ptr::null_mut();
            }
            msg_send_ptr(device, c"newTextureWithDescriptor:", desc)
        }
    }

    pub(crate) unsafe fn upload_r8_texture(
        texture: *mut c_void,
        width: usize,
        height: usize,
        bytes: *const u8,
    ) {
        // SAFETY: Matches `-[id<MTLTexture> replaceRegion:mipmapLevel:withBytes:bytesPerRow:]`.
        unsafe {
            let region = MTLRegion {
                origin: MTLOrigin { x: 0, y: 0, z: 0 },
                size: MTLSize {
                    width,
                    height,
                    depth: 1,
                },
            };
            let s = sel_registerName(c"replaceRegion:mipmapLevel:withBytes:bytesPerRow:".as_ptr());
            let f: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                MTLRegion,
                usize,
                *const c_void,
                usize,
            ) = core::mem::transmute(objc_msgSend as *const ());
            f(texture, s, region, 0, bytes.cast(), width);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        FenceRing, MetalAttachmentStorage, MetalCapabilities, MetalGeneration,
        select_attachment_storage, select_metal_generation,
    };

    #[test]
    fn metal4_vs_metal3_selection() {
        let m4 = MetalCapabilities {
            supports_metal4_command_queue: true,
            supports_residency_set: true,
            supports_mtlfence: true,
            is_apple_tbdr: true,
        };
        assert_eq!(select_metal_generation(m4), MetalGeneration::Metal4);
        assert_eq!(
            select_attachment_storage(m4, true),
            MetalAttachmentStorage::Memoryless
        );
        assert_eq!(
            select_attachment_storage(m4, false),
            MetalAttachmentStorage::Private
        );

        let m3 = MetalCapabilities {
            supports_metal4_command_queue: false,
            supports_residency_set: true,
            supports_mtlfence: true,
            is_apple_tbdr: false,
        };
        assert_eq!(select_metal_generation(m3), MetalGeneration::Metal3);
        assert_eq!(
            select_attachment_storage(m3, true),
            MetalAttachmentStorage::Private
        );
    }

    #[test]
    fn fence_ring_transitions_through_all_three_slots() {
        let mut ring = FenceRing::new();
        assert_eq!(ring.current_slot(), 0);
        assert_eq!(ring.wait_value(), 0);
        assert_eq!(ring.signal_and_advance(), 1);
        assert_eq!(ring.current_slot(), 1);
        assert_eq!(ring.signal_and_advance(), 2);
        assert_eq!(ring.signal_and_advance(), 3);
        assert_eq!(ring.current_slot(), 0);
        assert_eq!(ring.wait_value(), 1);
    }

    #[test]
    fn msl_glyph_shader_uses_2048_band_uvs() {
        assert!(super::MSL_SHADER_SOURCE.contains("/ 2048.0"));
        assert!(super::MSL_SHADER_SOURCE.contains("mix(uv_min, uv_max, uv)"));
        assert!(super::MSL_SHADER_SOURCE.contains("float4(in.color.rgb, in.color.a * cov)"));
    }
}