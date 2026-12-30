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

//! Browser graphics backend selection (`WebGPU` -> `WebGL2` -> `Canvas2dSoftware`),
//! `GPURenderBundle` static-layer caching, `.duishader` payload extraction for
//! `WGSL_1_0` / `GLSL_ES_300`, and `BackdropSource::InApp` parity enforcement.

use diam_ui_core::error::DiamUiError;
use diam_ui_core::gpu_types::{SdfInstance, UiInstance};
use diam_ui_core::integrity::{ShaderStage, ShaderTarget, parse_and_verify_shader_bundle};
use diam_ui_hal::wasm::BackdropSource;

/// Canonical WGSL shader matching the 96-byte [`SdfInstance`] layout across all four
/// material presets (`0 = Solid`, `1 = Liquid Glass`, `2 = Acrylic`, `3 = Mica`).
pub const WGSL_SDF_SHADER_SOURCE: &str = r"
struct SdfInstance {
    rect_ndc: vec4<f32>,
    fill_color: vec4<f32>,
    corner_radius: vec4<f32>,
    border_color: vec4<f32>,
    params: vec4<f32>,
    size_and_ior: vec4<f32>,
};

struct SdfOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) fill_color: vec4<f32>,
    @location(2) border_color: vec4<f32>,
    @location(3) params: vec4<f32>,
    @location(4) size_and_ior: vec4<f32>,
    @location(5) radius: f32,
};

@group(0) @binding(0) var backdrop_tex: texture_2d<f32>;
@group(0) @binding(1) var backdrop_samp: sampler;

@fragment
fn fs_sdf(in: SdfOut) -> @location(0) vec4<f32> {
    let size_px = in.size_and_ior.xy;
    let half_size = size_px * 0.5;
    let shadow_pad = clamp(in.params.y, 0.0, min(half_size.x, half_size.y) * 0.5);
    let box_half = half_size - vec2<f32>(shadow_pad);
    let r = clamp(in.radius, 0.0, min(box_half.x, box_half.y));
    let p = (in.uv - vec2<f32>(0.5)) * size_px;
    let q = abs(p) - box_half + vec2<f32>(r);
    let d = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
    let cov = 1.0 - smoothstep(-0.75, 0.75, d);
    let border_w = max(in.params.x, 0.5);
    let border_t = smoothstep(-border_w - 0.75, -border_w + 0.75, d);
    let mat_kind = u32(round(clamp(in.params.z, 0.0, 3.0)));
    if (mat_kind == 2u) {
        let fade_gate = smoothstep(0.0, 0.15, in.fill_color.a);
        let a_sh = (1.0 - smoothstep(0.0, 10.0, d)) * 0.24 * (1.0 - cov) * fade_gate;
        let top_t = 1.0 - in.uv.y;
        let lum_grad = mix(in.fill_color.rgb * 0.94, in.fill_color.rgb * 1.08 + vec3<f32>(0.025), top_t);
        let lum_base = lum_grad * 0.97 + vec3<f32>(0.015);
        let hash = fract(sin(dot(in.pos.xy, vec2<f32>(12.9898, 78.233))) * 43758.547);
        let interior = 1.0 - smoothstep(-0.5, 0.0, d);
        let grain = (hash - 0.5) * 0.022 * interior;
        let rim_gain = clamp(in.border_color.a * 3.0, 0.0, 1.0);
        let hairline = smoothstep(-1.5, 0.0, d) * (1.0 - in.uv.y * 0.55) * rim_gain;
        let in_rgb = clamp(lum_base + vec3<f32>(grain) + in.border_color.rgb * (hairline * 0.28), vec3<f32>(0.0), vec3<f32>(1.0));
        let a_clamped = clamp(in.fill_color.a, 0.0, 1.0);
        let base_a = mix(a_clamped, mix(0.48, 0.56, a_clamped), 0.25) * fade_gate;
        let in_a = clamp(base_a + hairline * 0.18 * fade_gate, 0.0, 1.0);
        let a_fg = in_a * cov;
        let total_a = clamp(a_fg + a_sh, 0.0, 1.0);
        let premul = in_rgb * a_fg + vec3<f32>(0.01, 0.015, 0.03) * a_sh;
        return vec4<f32>(clamp(premul / max(total_a, 0.0001), vec3<f32>(0.0), vec3<f32>(1.0)), total_a);
    }
    if (mat_kind == 1u) {
        let fade_gate = smoothstep(0.0, 0.15, in.fill_color.a);
        let a_sh = (1.0 - smoothstep(0.0, 12.0, d)) * 0.24 * (1.0 - cov) * fade_gate;
        let viewport_est = max(vec2<f32>(textureDimensions(backdrop_tex, 0)) * 2.0, vec2<f32>(2.0));
        let screen_uv = clamp(in.pos.xy / viewport_est, vec2<f32>(0.002), vec2<f32>(0.998));
        let p_uv = in.uv - vec2<f32>(0.5);
        let p_uv_len = max(length(p_uv), 0.12);
        let inward_dir = p_uv * (-1.0 / p_uv_len);
        let lens_edge = smoothstep(-20.0, -0.5, d);
        let ior_excess = clamp(in.size_and_ior.w - 1.0, 0.0, 0.6);
        let refract_amp = 0.020 + ior_excess * 0.015;
        let uv_base = screen_uv + inward_dir * (lens_edge * refract_amp);
        let blur_step = vec2<f32>(3.5) / viewport_est;
        let tap0 = textureSampleLevel(backdrop_tex, backdrop_samp, clamp(uv_base, vec2<f32>(0.002), vec2<f32>(0.998)), 0.0);
        let tap1 = textureSampleLevel(backdrop_tex, backdrop_samp, clamp(uv_base + vec2<f32>(blur_step.x, blur_step.y), vec2<f32>(0.002), vec2<f32>(0.998)), 0.0);
        let tap2 = textureSampleLevel(backdrop_tex, backdrop_samp, clamp(uv_base + vec2<f32>(-blur_step.x, blur_step.y), vec2<f32>(0.002), vec2<f32>(0.998)), 0.0);
        let tap3 = textureSampleLevel(backdrop_tex, backdrop_samp, clamp(uv_base + vec2<f32>(blur_step.x, -blur_step.y), vec2<f32>(0.002), vec2<f32>(0.998)), 0.0);
        let tap4 = textureSampleLevel(backdrop_tex, backdrop_samp, clamp(uv_base + vec2<f32>(-blur_step.x, -blur_step.y), vec2<f32>(0.002), vec2<f32>(0.998)), 0.0);
        let blur5 = tap0 * 0.36 + (tap1 + tap2 + tap3 + tap4) * 0.16;
        let disp_vec = inward_dir * (lens_edge * 0.003);
        let tap_r = textureSampleLevel(backdrop_tex, backdrop_samp, clamp(uv_base + disp_vec, vec2<f32>(0.002), vec2<f32>(0.998)), 0.0);
        let tap_b = textureSampleLevel(backdrop_tex, backdrop_samp, clamp(uv_base - disp_vec, vec2<f32>(0.002), vec2<f32>(0.998)), 0.0);
        let refr_rgb = clamp(
            vec3<f32>(blur5.r + (tap_r.r - tap0.r), blur5.g, blur5.b + (tap_b.b - tap0.b)),
            vec3<f32>(0.0),
            vec3<f32>(1.0)
        );
        let backdrop_valid = smoothstep(0.01, 0.10, blur5.a);
        let a_clamped = clamp(in.fill_color.a, 0.0, 1.0);
        let diag_sweep = smoothstep(0.0, 1.0, in.uv.x * 0.45 + in.uv.y * 0.55);
        let glass_ul = in.fill_color.rgb * 0.76 + vec3<f32>(0.02, 0.035, 0.065);
        let glass_br = in.fill_color.rgb * 1.16 + vec3<f32>(0.16, 0.23, 0.34);
        let sweep_tint = mix(glass_ul, glass_br, vec3<f32>(diag_sweep));
        let effective_backdrop = mix(sweep_tint, refr_rgb, vec3<f32>(backdrop_valid));
        let tint_mix = mix(0.34, 0.54, a_clamped);
        let absorbed = mix(effective_backdrop, sweep_tint, vec3<f32>(tint_mix));
        let caustic_amp = diag_sweep * 0.10 + lens_edge * (0.045 + in.params.w * 0.06);
        let body_rgb = clamp(absorbed + vec3<f32>(0.76, 0.88, 1.0) * caustic_amp, vec3<f32>(0.0), vec3<f32>(1.0));
        let center_a = mix(0.18, 0.36, a_clamped);
        let body_a = (center_a + lens_edge * 0.12 * backdrop_valid) * fade_gate;
        let bevel_band = smoothstep(-1.5, 0.0, d);
        let rim_profile = bevel_band * (0.35 + 0.65 * bevel_band);
        let glass_rim_gain = smoothstep(0.04, 0.34, in.border_color.a);
        let bevel_rim = rim_profile * glass_rim_gain;
        let half_sum = (in.uv.x + in.uv.y) * 0.5;
        let tl = clamp(1.0 - half_sum, 0.0, 1.0);
        let br = clamp(half_sum - 0.15, 0.0, 1.0);
        let fresnel_env = 0.56 + 0.32 * tl + 0.24 * br;
        let q_pos = max(q, vec2<f32>(0.0));
        let corner_t = clamp((min(q_pos.x, q_pos.y) / max(r, 1.0)) * 1.4, 0.0, 1.0);
        let disp_prism = (in.uv.x - in.uv.y) * corner_t;
        let base_rim_rgb = mix(vec3<f32>(0.92, 0.97, 1.0), in.border_color.rgb, vec3<f32>(0.35));
        let prism_shift = vec3<f32>(-0.08, 0.01, 0.10) * disp_prism + vec3<f32>(0.02, 0.05, 0.10) * corner_t;
        let rim_rgb = clamp(base_rim_rgb + prism_shift, vec3<f32>(0.0), vec3<f32>(1.0));
        let rim_a = clamp(bevel_rim * fresnel_env * 0.72, 0.0, 0.86) * fade_gate;
        let body_through_a = body_a * (1.0 - rim_a);
        let in_a = clamp(rim_a + body_through_a, 0.0, 1.0);
        let fg_inner_premul = rim_rgb * rim_a + body_rgb * body_through_a;
        let a_fg = in_a * cov;
        let total_a = clamp(a_fg + a_sh, 0.0, 1.0);
        let premul = fg_inner_premul * cov + vec3<f32>(0.01, 0.015, 0.03) * a_sh;
        return vec4<f32>(clamp(premul / max(total_a, 0.0001), vec3<f32>(0.0), vec3<f32>(1.0)), total_a);
    }
    var mixed = mix(in.fill_color, in.border_color, border_t);
    if (mat_kind == 0u) {
        mixed = vec4<f32>(mixed.rgb * (1.0 + (0.5 - in.uv.y) * 0.16), mixed.a);
    } else if (mat_kind == 3u) {
        let lift = (1.0 - in.uv.y) * 0.035 + border_t * 0.06;
        mixed += vec4<f32>(0.95, 0.97, 1.0, 0.0) * lift;
    }
    return vec4<f32>(clamp(mixed.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(mixed.a, 0.0, 1.0) * cov);
}
";

/// Encodes a slice of [`UiInstance`]s into canonical 96-byte [`SdfInstance`] records
/// for WebGPU storage/uniform buffer upload.
#[must_use]
pub fn encode_sdf_instances(instances: &[UiInstance], width: u32, height: u32) -> Vec<SdfInstance> {
    #[allow(clippy::cast_precision_loss)]
    let (fw, fh) = (width.max(1) as f32, height.max(1) as f32);
    instances
        .iter()
        .map(|inst| SdfInstance::from_ui_instance(inst, fw, fh))
        .collect()
}

/// Browser rendering backend tier ordered from fastest to universal fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BrowserBackend {
    /// WebGPU with `GPURenderBundle` static-layer replay and `WGSL_1_0` shaders.
    WebGpu,
    /// WebGL2 fallback with instanced VAOs and `GLSL_ES_300` shaders.
    WebGl2,
    /// CPU software rasterizer (`diam-ui-sw`) blitted onto a 2D `<canvas>`.
    Canvas2dSoftware,
}

/// Selects the best available browser backend (`WebGPU -> WebGL2 -> Canvas2dSoftware`).
#[must_use]
pub const fn select_browser_backend(has_webgpu: bool, has_webgl2: bool) -> BrowserBackend {
    if has_webgpu {
        BrowserBackend::WebGpu
    } else if has_webgl2 {
        BrowserBackend::WebGl2
    } else {
        BrowserBackend::Canvas2dSoftware
    }
}

/// Enforces the browser backdrop parity policy (always in-app canvas sampling or
/// optional CSS `backdrop-filter`, never OS wallpaper capture).
#[must_use]
pub const fn browser_backdrop_policy(css_backdrop_filter: bool) -> BackdropSource {
    if css_backdrop_filter {
        BackdropSource::CssBackdropFilter
    } else {
        BackdropSource::InApp
    }
}

/// Cached `GPURenderBundle` handle for a static UI layer keyed by paint generation hash
/// and surface geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderBundleCache {
    bundle_id: Option<u64>,
    layer_hash: u64,
    width: u32,
    height: u32,
    dpi_bits: u32,
}

impl Default for RenderBundleCache {
    fn default() -> Self {
        Self::new()
    }
}

impl RenderBundleCache {
    /// Creates an empty [`RenderBundleCache`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bundle_id: None,
            layer_hash: 0,
            width: 0,
            height: 0,
            dpi_bits: 0,
        }
    }

    /// Returns the cached `GPURenderBundle` identifier if the layer hash, dimensions,
    /// and DPI scale all match.
    #[must_use]
    pub const fn lookup(
        &self,
        layer_hash: u64,
        width: u32,
        height: u32,
        dpi_scale: f32,
    ) -> Option<u64> {
        let dpi_bits = dpi_scale.to_bits();
        if self.layer_hash == layer_hash
            && self.width == width
            && self.height == height
            && self.dpi_bits == dpi_bits
        {
            self.bundle_id
        } else {
            None
        }
    }

    /// Stores a newly recorded `GPURenderBundle` handle for the current layer state.
    pub const fn store(
        &mut self,
        bundle_id: u64,
        layer_hash: u64,
        width: u32,
        height: u32,
        dpi_scale: f32,
    ) {
        self.bundle_id = Some(bundle_id);
        self.layer_hash = layer_hash;
        self.width = width;
        self.height = height;
        self.dpi_bits = dpi_scale.to_bits();
    }

    /// Invalidates the cached bundle (e.g. on `DIRTY_PAINT`, resize, or device loss).
    pub const fn invalidate(&mut self) {
        self.bundle_id = None;
        self.layer_hash = 0;
        self.width = 0;
        self.height = 0;
        self.dpi_bits = 0;
    }
}

/// Extracts and SHA-256-verifies a `WGSL_1_0` shader stage payload from a `.duishader` bundle.
///
/// # Errors
///
/// Returns [`DiamUiError::InvalidShaderBundle`] if verification fails or the target stage is missing.
pub fn extract_wgsl_payload(bundle: &[u8], stage: ShaderStage) -> Result<&[u8], DiamUiError> {
    extract_target_payload(bundle, ShaderTarget::Wgsl10, stage)
}

/// Extracts and SHA-256-verifies a `GLSL_ES_300` shader stage payload from a `.duishader` bundle.
///
/// # Errors
///
/// Returns [`DiamUiError::InvalidShaderBundle`] if verification fails or the target stage is missing.
pub fn extract_glsl_es300_payload(bundle: &[u8], stage: ShaderStage) -> Result<&[u8], DiamUiError> {
    extract_target_payload(bundle, ShaderTarget::GlslEs300, stage)
}

fn extract_target_payload(
    bundle: &[u8],
    target: ShaderTarget,
    stage: ShaderStage,
) -> Result<&[u8], DiamUiError> {
    let parsed = parse_and_verify_shader_bundle(bundle)?;
    for entry in &parsed.entries {
        if entry.target == target && entry.stage == stage {
            return parsed
                .entry_bytes(entry)
                .ok_or(DiamUiError::InvalidShaderBundle);
        }
    }
    Err(DiamUiError::InvalidShaderBundle)
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation)]
mod tests {
    use super::{
        BrowserBackend, RenderBundleCache, browser_backdrop_policy, extract_glsl_es300_payload,
        extract_wgsl_payload, select_browser_backend,
    };
    use diam_ui_core::integrity::{
        SHADER_BUNDLE_MAGIC, SHADER_BUNDLE_VERSION, ShaderStage, ShaderTarget, sha256,
    };
    use diam_ui_hal::wasm::BackdropSource;

    fn build_test_bundle(entries: &[(u32, ShaderTarget, ShaderStage, &[u8])]) -> Vec<u8> {
        let header_len = 48usize;
        let table_len = entries.len() * 24;
        let mut payload = Vec::with_capacity(table_len);
        let mut data_bytes = Vec::new();
        let mut cursor = (header_len + table_len) as u64;

        for (shader_id, target, stage, bytes) in entries {
            payload.extend_from_slice(&shader_id.to_le_bytes());
            payload.extend_from_slice(&(*target as u16).to_le_bytes());
            payload.extend_from_slice(&(*stage as u16).to_le_bytes());
            payload.extend_from_slice(&cursor.to_le_bytes());
            payload.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            data_bytes.extend_from_slice(bytes);
            cursor += bytes.len() as u64;
        }
        payload.extend_from_slice(&data_bytes);

        let digest = sha256(&payload);
        let total_len = (header_len + payload.len()) as u64;
        let mut out = Vec::with_capacity(header_len + payload.len());
        out.extend_from_slice(&SHADER_BUNDLE_MAGIC);
        out.extend_from_slice(&SHADER_BUNDLE_VERSION.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&total_len.to_le_bytes());
        out.extend_from_slice(&digest);
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn browser_backend_fallback_ladder() {
        assert_eq!(select_browser_backend(true, true), BrowserBackend::WebGpu);
        assert_eq!(select_browser_backend(true, false), BrowserBackend::WebGpu);
        assert_eq!(select_browser_backend(false, true), BrowserBackend::WebGl2);
        assert_eq!(
            select_browser_backend(false, false),
            BrowserBackend::Canvas2dSoftware
        );
        assert_eq!(browser_backdrop_policy(false), BackdropSource::InApp);
        assert_eq!(
            browser_backdrop_policy(true),
            BackdropSource::CssBackdropFilter
        );
    }

    #[test]
    fn render_bundle_cache_hits_and_invalidates() {
        let mut cache = RenderBundleCache::new();
        assert_eq!(cache.lookup(0xABCD, 1280, 720, 2.0), None);
        cache.store(42, 0xABCD, 1280, 720, 2.0);
        assert_eq!(cache.lookup(0xABCD, 1280, 720, 2.0), Some(42));
        assert_eq!(cache.lookup(0xABCE, 1280, 720, 2.0), None);
        assert_eq!(cache.lookup(0xABCD, 800, 600, 2.0), None);
        assert_eq!(cache.lookup(0xABCD, 1280, 720, 1.0), None);
        cache.invalidate();
        assert_eq!(cache.lookup(0xABCD, 1280, 720, 2.0), None);
    }

    #[test]
    fn extracts_wgsl_and_glsl_es300_payloads() {
        let wgsl = b"@fragment fn main() -> @location(0) vec4<f32> { return vec4(1.0); }";
        let glsl = b"#version 300 es\nvoid main() {}";
        let bundle = build_test_bundle(&[
            (1, ShaderTarget::Wgsl10, ShaderStage::Fragment, wgsl),
            (2, ShaderTarget::GlslEs300, ShaderStage::Vertex, glsl),
        ]);
        assert_eq!(
            extract_wgsl_payload(&bundle, ShaderStage::Fragment),
            Ok(wgsl.as_slice())
        );
        assert_eq!(
            extract_glsl_es300_payload(&bundle, ShaderStage::Vertex),
            Ok(glsl.as_slice())
        );
        assert!(extract_wgsl_payload(&bundle, ShaderStage::Compute).is_err());
    }

    #[test]
    fn wgsl_sdf_encoder_preserves_canonical_materials_and_alpha() {
        use diam_ui_core::gpu_types::{
            MATERIAL_ACRYLIC, MATERIAL_LIQUID_GLASS, MATERIAL_MICA, MATERIAL_SOLID, UiInstance,
        };
        let instances = [
            MATERIAL_SOLID,
            MATERIAL_LIQUID_GLASS,
            MATERIAL_ACRYLIC,
            MATERIAL_MICA,
        ]
        .map(|kind| UiInstance {
            bounds: [10.0, 20.0, 180.0, 96.0],
            corner_radii: [12.0; 4],
            tint_rgba: [0.2, 0.25, 0.35, 0.42],
            refraction_ior: 1.45,
            material_flags: UiInstance::pack_material_flags(kind),
            ..UiInstance::default()
        });
        let encoded = super::encode_sdf_instances(&instances, 1280, 720);
        assert_eq!(encoded.len(), 4);
        for (idx, sdf) in encoded.iter().enumerate() {
            assert_eq!(sdf.material_kind(), u32::try_from(idx).unwrap_or(0));
            assert!((sdf.fill_color[3] - 0.42).abs() < 1e-6);
        }
        assert!(super::WGSL_SDF_SHADER_SOURCE.contains("mat_kind == 1u"));
        assert!(super::WGSL_SDF_SHADER_SOURCE.contains("mat_kind == 2u"));
        assert!(super::WGSL_SDF_SHADER_SOURCE.contains("mat_kind == 3u"));
        assert!(super::WGSL_SDF_SHADER_SOURCE.contains("textureSampleLevel(backdrop_tex"));
        assert!(super::WGSL_SDF_SHADER_SOURCE.contains("smoothstep(-20.0, -0.5, d)"));
        assert!(super::WGSL_SDF_SHADER_SOURCE.contains("0.003"));
        assert!(super::WGSL_SDF_SHADER_SOURCE.contains("smoothstep(-1.5, 0.0, d)"));
    }
}