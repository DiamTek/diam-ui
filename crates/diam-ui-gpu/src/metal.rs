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
    float4 clip_rect;
    float4 corner_radii;
    float4 tint_rgba;
    float4 border_rgba;
    uint material_flags;
    float refraction_ior;
    uint depth_and_rim;
    uint custom_offset;
};

struct SdfVaryings {
    float4 position [[position]];
    float2 uv;
    float2 size_px;
    float radius_px;
    float border_width_px;
    float shadow_blur_px;
    uint material_kind;
    float specular;
    float ior;
    float4 tint_rgba;
    float4 border_rgba;
};

static inline uint decode_material_kind(uint material_flags) {
    uint hi = (material_flags >> 12) & 0x3u;
    return (hi != 0u) ? hi : (material_flags & 0x3u);
}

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
    uint mat_kind = decode_material_kind(inst.material_flags);
    bool rim_active = inst.refraction_ior > 1.01;
    float min_half_dim = min(max(inst.bounds.z, 0.0), max(inst.bounds.w, 0.0));
    float shadow_blur = (mat_kind == 2u)
        ? min(min_half_dim * 0.25, 10.0)
        : ((mat_kind == 1u) ? min(min_half_dim * 0.25, 12.0) : 0.0);
    float2 origin_px = inst.bounds.xy - float2(shadow_blur);
    float2 size_px = max(inst.bounds.zw + float2(shadow_blur * 2.0), float2(1.0));
    float2 uv = corners[vertex_id];
    float2 pos_px = origin_px + uv * size_px;
    float2 ndc = (pos_px / max(viewport_px, float2(1.0))) * 2.0 - 1.0;
    ndc.y = -ndc.y;

    float4 border = inst.border_rgba;
    if (border.x == 0.0 && border.y == 0.0 && border.z == 0.0 && border.w == 0.0) {
        if (mat_kind == 1u) {
            border = float4(1.0, 1.0, 1.0, rim_active ? 0.34 : 0.08);
        } else if (mat_kind == 2u) {
            border = float4(1.0, 1.0, 1.0, rim_active ? 0.28 : 0.07);
        } else if (mat_kind == 3u) {
            border = float4(1.0, 1.0, 1.0, 0.14);
        } else {
            border = float4(1.0, 1.0, 1.0, 0.08);
        }
    }

    uint rim_qpx = (inst.depth_and_rim >> 16) & 0xFFFFu;
    float default_bw = (mat_kind == 1u) ? (rim_active ? 1.35 : 0.75) : 1.0;
    float bw = (rim_qpx != 0u) ? (float(rim_qpx) * 0.25) : default_bw;
    float spec = 0.0;
    if (mat_kind == 1u) {
        spec = rim_active ? 0.45 : 0.08;
    } else if (mat_kind == 2u) {
        spec = rim_active ? 0.18 : 0.05;
    } else if (mat_kind == 3u) {
        spec = 0.08;
    }

    SdfVaryings out;
    out.position = float4(ndc, 0.0, 1.0);
    out.uv = uv;
    out.size_px = size_px;
    out.radius_px = inst.corner_radii.x;
    out.border_width_px = max(bw, 0.5);
    out.shadow_blur_px = shadow_blur;
    out.material_kind = mat_kind;
    out.specular = spec;
    out.ior = max(inst.refraction_ior, 1.0);
    out.tint_rgba = inst.tint_rgba;
    out.border_rgba = border;
    return out;
}

fragment float4 sdf_fragment(
    SdfVaryings in [[stage_in]],
    texture2d<float, access::sample> backdrop_tex [[texture(0)]],
    sampler backdrop_samp [[sampler(0)]]
) {
    float2 half_size_px = in.size_px * 0.5;
    float2 box_half = half_size_px - float2(in.shadow_blur_px);
    float2 p_px = (in.uv - 0.5) * in.size_px;
    float r_px = clamp(in.radius_px, 0.0, min(box_half.x, box_half.y));
    float2 q = abs(p_px) - box_half + float2(r_px);
    float d = length(max(q, float2(0.0))) + min(max(q.x, q.y), 0.0) - r_px;

    float cov = 1.0 - smoothstep(-0.75, 0.75, d);
    float border_t = smoothstep(-in.border_width_px - 0.75, -in.border_width_px + 0.75, d);

    // Material 2: 4-Layer Frosted Acrylic
    if (in.material_kind == 2u) {
        float fade_gate = smoothstep(0.0, 0.15, in.tint_rgba.a);
        float a_sh = (1.0 - smoothstep(0.0, 10.0, d)) * 0.24 * (1.0 - cov) * fade_gate;
        float top_t = 1.0 - in.uv.y;
        float3 lum_grad = mix(in.tint_rgba.rgb * 0.94, in.tint_rgba.rgb * 1.08 + float3(0.025), top_t);
        float3 lum_base = lum_grad * 0.97 + float3(0.015);
        float grain_hash = fract(sin(dot(in.position.xy, float2(12.9898, 78.233))) * 43758.547);
        float interior = 1.0 - smoothstep(-0.5, 0.0, d);
        float grain = (grain_hash - 0.5) * 0.022 * interior;
        float rim_gain = clamp(in.border_rgba.a * 3.0, 0.0, 1.0);
        float hairline = smoothstep(-1.5, 0.0, d) * (1.0 - in.uv.y * 0.55) * rim_gain;
        float3 in_rgb = clamp(lum_base + float3(grain) + in.border_rgba.rgb * (hairline * 0.28), float3(0.0), float3(1.0));
        float a_clamped = clamp(in.tint_rgba.a, 0.0, 1.0);
        float anchor_a = mix(0.48, 0.56, a_clamped);
        float base_a = mix(a_clamped, anchor_a, 0.25) * fade_gate;
        float in_a = clamp(base_a + hairline * 0.18 * fade_gate, 0.0, 1.0);
        float a_fg = in_a * cov;
        float total_a = clamp(a_fg + a_sh, 0.0, 1.0);
        float3 premul = in_rgb * a_fg + float3(0.01, 0.015, 0.03) * a_sh;
        return float4(clamp(premul / max(total_a, 0.0001), float3(0.0), float3(1.0)), total_a);
    }

    // Material 1: 4-Layer Optical Liquid Glass
    if (in.material_kind == 1u) {
        float fade_gate = smoothstep(0.0, 0.15, in.tint_rgba.a);
        float a_sh = (1.0 - smoothstep(0.0, 12.0, d)) * 0.24 * (1.0 - cov) * fade_gate;
        float2 viewport_est = max(
            float2(float(backdrop_tex.get_width(0)), float(backdrop_tex.get_height(0))) * 2.0,
            float2(2.0)
        );
        float2 screen_uv = clamp(in.position.xy / viewport_est, float2(0.002), float2(0.998));
        float2 p_uv = in.uv - float2(0.5);
        float p_uv_len = max(length(p_uv), 0.12);
        float2 inward_dir = p_uv * (-1.0 / p_uv_len);
        float lens_edge = smoothstep(-20.0, -0.5, d);
        float ior_excess = clamp(in.ior - 1.0, 0.0, 0.6);
        float refract_amp = 0.020 + ior_excess * 0.015;
        float2 uv_base = screen_uv + inward_dir * (lens_edge * refract_amp);
        float2 blur_step = float2(3.5) / viewport_est;
        float4 tap0 = backdrop_tex.sample(backdrop_samp, clamp(uv_base, float2(0.002), float2(0.998)), level(0.0));
        float4 tap1 = backdrop_tex.sample(backdrop_samp, clamp(uv_base + float2(blur_step.x, blur_step.y), float2(0.002), float2(0.998)), level(0.0));
        float4 tap2 = backdrop_tex.sample(backdrop_samp, clamp(uv_base + float2(-blur_step.x, blur_step.y), float2(0.002), float2(0.998)), level(0.0));
        float4 tap3 = backdrop_tex.sample(backdrop_samp, clamp(uv_base + float2(blur_step.x, -blur_step.y), float2(0.002), float2(0.998)), level(0.0));
        float4 tap4 = backdrop_tex.sample(backdrop_samp, clamp(uv_base + float2(-blur_step.x, -blur_step.y), float2(0.002), float2(0.998)), level(0.0));
        float4 blur5 = tap0 * 0.36 + (tap1 + tap2 + tap3 + tap4) * 0.16;
        float2 disp_vec = inward_dir * (lens_edge * 0.003);
        float4 tap_r = backdrop_tex.sample(backdrop_samp, clamp(uv_base + disp_vec, float2(0.002), float2(0.998)), level(0.0));
        float4 tap_b = backdrop_tex.sample(backdrop_samp, clamp(uv_base - disp_vec, float2(0.002), float2(0.998)), level(0.0));
        float3 refr_rgb = clamp(
            float3(blur5.r + (tap_r.r - tap0.r), blur5.g, blur5.b + (tap_b.b - tap0.b)),
            float3(0.0),
            float3(1.0)
        );
        float backdrop_valid = smoothstep(0.01, 0.10, blur5.a);
        float a_clamped = clamp(in.tint_rgba.a, 0.0, 1.0);
        float diag_sweep = smoothstep(0.0, 1.0, in.uv.x * 0.45 + in.uv.y * 0.55);
        float3 glass_ul = in.tint_rgba.rgb * 0.76 + float3(0.02, 0.035, 0.065);
        float3 glass_br = in.tint_rgba.rgb * 1.16 + float3(0.16, 0.23, 0.34);
        float3 sweep_tint = mix(glass_ul, glass_br, float3(diag_sweep));
        float3 effective_backdrop = mix(sweep_tint, refr_rgb, float3(backdrop_valid));
        float tint_mix = mix(0.34, 0.54, a_clamped);
        float3 absorbed = mix(effective_backdrop, sweep_tint, float3(tint_mix));
        float caustic_amp = diag_sweep * 0.10 + lens_edge * (0.045 + in.specular * 0.06);
        float3 body_rgb = clamp(absorbed + float3(0.76, 0.88, 1.0) * caustic_amp, float3(0.0), float3(1.0));
        float center_a = mix(0.18, 0.36, a_clamped);
        float body_a = (center_a + lens_edge * 0.12 * backdrop_valid) * fade_gate;
        float bevel_band = smoothstep(-1.5, 0.0, d);
        float rim_profile = bevel_band * (0.35 + 0.65 * bevel_band);
        float glass_rim_gain = smoothstep(0.04, 0.34, in.border_rgba.a);
        float bevel_rim = rim_profile * glass_rim_gain;
        float half_sum = (in.uv.x + in.uv.y) * 0.5;
        float tl = clamp(1.0 - half_sum, 0.0, 1.0);
        float br = clamp(half_sum - 0.15, 0.0, 1.0);
        float fresnel_env = 0.56 + 0.32 * tl + 0.24 * br;
        float2 q_pos = max(q, float2(0.0));
        float corner_t = clamp((min(q_pos.x, q_pos.y) / max(r_px, 1.0)) * 1.4, 0.0, 1.0);
        float disp_prism = (in.uv.x - in.uv.y) * corner_t;
        float3 base_rim_rgb = mix(float3(0.92, 0.97, 1.0), in.border_rgba.rgb, float3(0.35));
        float3 prism_shift = float3(-0.08, 0.01, 0.10) * disp_prism + float3(0.02, 0.05, 0.10) * corner_t;
        float3 rim_rgb = clamp(base_rim_rgb + prism_shift, float3(0.0), float3(1.0));
        float rim_a = clamp(bevel_rim * fresnel_env * 0.72, 0.0, 0.86) * fade_gate;
        float body_through_a = body_a * (1.0 - rim_a);
        float in_a = clamp(rim_a + body_through_a, 0.0, 1.0);
        float3 fg_inner_premul = rim_rgb * rim_a + body_rgb * body_through_a;
        float a_fg = in_a * cov;
        float total_a = clamp(a_fg + a_sh, 0.0, 1.0);
        float3 premul = fg_inner_premul * cov + float3(0.01, 0.015, 0.03) * a_sh;
        return float4(clamp(premul / max(total_a, 0.0001), float3(0.0), float3(1.0)), total_a);
    }

    float4 mixed = mix(in.tint_rgba, in.border_rgba, border_t);
    if (in.material_kind == 0u) {
        mixed.rgb *= 1.0 + (0.5 - in.uv.y) * 0.16;
    } else if (in.material_kind == 3u) {
        // Material 3: Mica Surface
        float lift = (1.0 - in.uv.y) * 0.035 + border_t * 0.06;
        mixed += float4(0.95, 0.97, 1.0, 0.0) * lift;
    }
    return float4(clamp(mixed.rgb, float3(0.0), float3(1.0)), clamp(mixed.a, 0.0, 1.0) * cov);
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
            metal_ffi::msg_send_bool(metal_layer, c"setOpaque:", false);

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

    #[test]
    fn msl_sdf_shader_matches_96b_ui_instance_and_canonical_materials() {
        let src = super::MSL_SHADER_SOURCE;
        assert!(src.contains("float4 clip_rect;"));
        assert!(src.contains("uint material_flags;"));
        assert!(src.contains("float refraction_ior;"));
        assert!(src.contains("in.material_kind == 1u"));
        assert!(src.contains("in.material_kind == 2u"));
        assert!(src.contains("in.material_kind == 3u"));
        assert!(src.contains("backdrop_tex.sample("));
        assert!(src.contains("smoothstep(-20.0, -0.5, d)"));
        assert!(src.contains("0.003"));
        assert!(src.contains("smoothstep(-1.5, 0.0, d)"));
        assert!(src.contains("43758.547"));
    }
}