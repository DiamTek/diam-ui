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

//! CPU reference evaluator for Specification Section 5.8 SDFs, Dual-Kawase blur,
//! 4-layer Acrylic, hollow-rim Liquid Glass, and `R8` atlas glyph blitting.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use diam_ui_core::geometry::{Color, Rect};

use crate::framebuffer::Framebuffer;

/// Converts a single linear-light channel in `[0, 1]` to sRGB.
#[must_use]
pub fn linear_to_srgb(v: f32) -> f32 {
    let c = v.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * pow_f32(c, 1.0 / 2.4) - 0.055
    }
}

/// Evaluates the signed distance from local point `(px, py)` to a rounded box
/// with half-extents `(half_w, half_h)` and corner radius `radius`.
#[must_use]
pub fn sdf_rounded_box(px: f32, py: f32, half_w: f32, half_h: f32, radius: f32) -> f32 {
    let hw = if half_w.is_finite() {
        half_w.max(0.0)
    } else {
        0.0
    };
    let hh = if half_h.is_finite() {
        half_h.max(0.0)
    } else {
        0.0
    };
    let r = sanitize_radius(radius, hw, hh);
    let qx = px.abs() - hw + r;
    let qy = py.abs() - hh + r;
    let outside = sqrt_f32(qx.max(0.0) * qx.max(0.0) + qy.max(0.0) * qy.max(0.0));
    let inside = qx.max(qy).min(0.0);
    outside + inside - r
}

fn sanitize_radius(radius: f32, half_w: f32, half_h: f32) -> f32 {
    if !radius.is_finite() {
        return 0.0;
    }
    let max_r = half_w.min(half_h).max(0.0);
    radius.clamp(0.0, max_r)
}

/// Standard deterministic Acrylic micro-grain noise amplitude (`0.022`).
pub const ACRYLIC_MICRO_GRAIN_STRENGTH: f32 = 0.022;

/// Interleaved Gradient Noise (IGN) ALU grain generator in `[0, 1)`.
#[must_use]
pub fn ign_noise(x: f32, y: f32) -> f32 {
    let dot = x * 0.067_110_56 + y * 0.005_837_15;
    let inner = dot - floor_f32(dot);
    let v = 52.982_918 * inner;
    v - floor_f32(v)
}

/// Evaluates deterministic screen-space Acrylic micro-grain hash noise in `[-0.5, 0.5]`
/// matching the SPIR-V 1.6 `fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5` kernel.
#[must_use]
pub fn acrylic_micro_grain(fx: f32, fy: f32) -> f32 {
    let dot = fx * 12.9898 + fy * 78.233;
    // 43758.5453 rounded to IEEE-754 f32 to match the SPIR-V constant table.
    let hash = fract_f32(sin_f32(dot) * 43_758.547_f32);
    hash - 0.5
}

/// Schlick Fresnel approximation for index of refraction `ior`.
#[must_use]
pub fn schlick_fresnel(cos_theta: f32, ior: f32) -> f32 {
    let n = ior.max(1.0);
    let r0 = ((1.0 - n) / (1.0 + n)) * ((1.0 - n) / (1.0 + n));
    let t = (1.0 - cos_theta.clamp(0.0, 1.0)).clamp(0.0, 1.0);
    let t2 = t * t;
    r0 + (1.0 - r0) * (t2 * t2 * t)
}

/// Performs one Dual-Kawase 5-tap downsample pass on a linear `Color` buffer.
#[must_use]
pub fn kawase_downsample(src: &[Color], width: u32, height: u32, offset: f32) -> Vec<Color> {
    let out_w = width.div_ceil(2).max(1);
    let out_h = height.div_ceil(2).max(1);
    let mut out = vec![Color::TRANSPARENT; (out_w as usize) * (out_h as usize)];
    for y in 0..out_h {
        for x in 0..out_w {
            #[allow(clippy::cast_precision_loss)]
            let cx = (x * 2) as f32 + 0.5;
            #[allow(clippy::cast_precision_loss)]
            let cy = (y * 2) as f32 + 0.5;
            let c0 = sample_clamped(src, width, height, cx, cy);
            let c1 = sample_clamped(src, width, height, cx - offset, cy - offset);
            let c2 = sample_clamped(src, width, height, cx + offset, cy + offset);
            let c3 = sample_clamped(src, width, height, cx + offset, cy - offset);
            let c4 = sample_clamped(src, width, height, cx - offset, cy + offset);
            let idx = (y as usize) * (out_w as usize) + (x as usize);
            if let Some(dst) = out.get_mut(idx) {
                *dst = Color::new(
                    (c0.r * 4.0 + c1.r + c2.r + c3.r + c4.r) * 0.125,
                    (c0.g * 4.0 + c1.g + c2.g + c3.g + c4.g) * 0.125,
                    (c0.b * 4.0 + c1.b + c2.b + c3.b + c4.b) * 0.125,
                    (c0.a * 4.0 + c1.a + c2.a + c3.a + c4.a) * 0.125,
                );
            }
        }
    }
    out
}

/// Performs one Dual-Kawase 8-tap upsample pass back to `(dst_w, dst_h)`.
#[must_use]
#[allow(clippy::many_single_char_names)]
pub fn kawase_upsample(
    src: &[Color],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    offset: f32,
) -> Vec<Color> {
    let mut out = vec![Color::TRANSPARENT; (dst_w as usize) * (dst_h as usize)];
    for y in 0..dst_h {
        for x in 0..dst_w {
            #[allow(clippy::cast_precision_loss)]
            let cx = (x as f32) * (src_w as f32 / dst_w.max(1) as f32);
            #[allow(clippy::cast_precision_loss)]
            let cy = (y as f32) * (src_h as f32 / dst_h.max(1) as f32);
            let h = offset;
            let taps = [
                (cx - h * 2.0, cy, 1.0),
                (cx - h, cy + h, 2.0),
                (cx, cy + h * 2.0, 1.0),
                (cx + h, cy + h, 2.0),
                (cx + h * 2.0, cy, 1.0),
                (cx + h, cy - h, 2.0),
                (cx, cy - h * 2.0, 1.0),
                (cx - h, cy - h, 2.0),
            ];
            let (mut r, mut g, mut b, mut a) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
            for (tx, ty, w) in taps {
                let c = sample_clamped(src, src_w, src_h, tx, ty);
                r += c.r * w;
                g += c.g * w;
                b += c.b * w;
                a += c.a * w;
            }
            let idx = (y as usize) * (dst_w as usize) + (x as usize);
            if let Some(dst) = out.get_mut(idx) {
                *dst = Color::new(r / 12.0, g / 12.0, b / 12.0, a / 12.0);
            }
        }
    }
    out
}

/// Parameters for drawing a 4-layer Acrylic material panel.
#[derive(Clone, Copy, Debug)]
pub struct AcrylicParams {
    /// Tint color (linear RGB + opacity in `a`).
    pub tint: Color,
    /// Directional 1px inner specular border color.
    pub border: Color,
    /// Corner radius in physical pixels.
    pub radius: f32,
    /// Noise amplitude (`0.022` standard Acrylic micro-grain).
    pub noise_strength: f32,
}

impl Default for AcrylicParams {
    fn default() -> Self {
        Self {
            tint: Color::new(0.16, 0.19, 0.26, 0.56),
            border: Color::new(1.0, 1.0, 1.0, 0.24),
            radius: 12.0,
            noise_strength: ACRYLIC_MICRO_GRAIN_STRENGTH,
        }
    }
}

/// Parameters for drawing a Liquid Glass panel (full-card or hollow-rim split).
#[derive(Clone, Copy, Debug)]
pub struct LiquidGlassParams {
    /// Tint color (linear RGB + opacity in `a`).
    pub tint: Color,
    /// Corner radius in physical pixels.
    pub radius: f32,
    /// Index of refraction (`1.33..=1.55`).
    pub ior: f32,
    /// Thickness of the refractive outer rim in pixels.
    pub rim_width: f32,
}

/// Draws a solid anti-aliased rounded rectangle into `fb`.
pub fn draw_rounded_rect(fb: &mut Framebuffer, rect: Rect, radius: f32, fill: Color) {
    let half_w = rect.width * 0.5;
    let half_h = rect.height * 0.5;
    let clamped_r = sanitize_radius(radius, half_w, half_h);
    let cx = rect.x + half_w;
    let cy = rect.y + half_h;
    let (x0, y0, x1, y1) = rect_pixel_bounds(rect, fb.width(), fb.height());
    for y in y0..y1 {
        for x in x0..x1 {
            #[allow(clippy::cast_precision_loss)]
            let d = sdf_rounded_box(
                x as f32 + 0.5 - cx,
                y as f32 + 0.5 - cy,
                half_w,
                half_h,
                clamped_r,
            );
            let aa = (0.5 - d).clamp(0.0, 1.0);
            if aa > 0.0 {
                fb.blend_pixel(
                    x,
                    y,
                    Color::new(fill.r * aa, fill.g * aa, fill.b * aa, fill.a * aa),
                );
            }
        }
    }
}

/// Draws a 4-layer Acrylic panel (ambient corner drop shadow, blurred backdrop
/// luminosity & exclusion tint gradient, screen-space micro-grain noise, and
/// crisp 1.0 px top-lit hairline border).
#[allow(clippy::many_single_char_names)]
pub fn draw_acrylic_panel(
    fb: &mut Framebuffer,
    backdrop: &[Color],
    rect: Rect,
    params: AcrylicParams,
) {
    let half_w = rect.width * 0.5;
    let half_h = rect.height * 0.5;
    let cx = rect.x + half_w;
    let cy = rect.y + half_h;
    let radius = sanitize_radius(params.radius, half_w, half_h);
    let w = fb.width();
    let h = fb.height();
    let (x0, y0, x1, y1) = rect_pixel_bounds(rect, w, h);
    let fade_gate = smoothstep_f32(0.0, 0.15, params.tint.a);
    let tint_a_clamped = params.tint.a.clamp(0.0, 1.0);
    let anchor_a = 0.48 + 0.08 * tint_a_clamped;
    let ta = (tint_a_clamped * 0.75 + anchor_a * 0.25) * fade_gate;
    let border_base_amp = if params.border.a <= 0.0 {
        0.0
    } else {
        (params.border.a.clamp(0.0, 1.0) * 1.25).clamp(0.0, 0.35)
    };
    let noise_strength = params.noise_strength.max(0.0);
    let inv_h = 1.0 / rect.height.max(1.0);

    for y in y0..y1 {
        for x in x0..x1 {
            #[allow(clippy::cast_precision_loss)]
            let fx = x as f32 + 0.5;
            #[allow(clippy::cast_precision_loss)]
            let fy = y as f32 + 0.5;
            let d = sdf_rounded_box(fx - cx, fy - cy, half_w, half_h, radius);
            let cov = 1.0 - smoothstep_f32(-0.75, 0.75, d);
            let shadow_falloff = 1.0 - smoothstep_f32(0.0, 10.0, d);
            let a_sh = shadow_falloff * 0.24 * (1.0 - cov) * fade_gate;
            if cov <= 0.0 && a_sh <= 0.0 {
                continue;
            }
            let bg = if backdrop.is_empty() {
                fb.get_pixel(x, y)
            } else {
                sample_clamped(backdrop, w, h, fx, fy)
            };
            let luma = bg.r * 0.2126 + bg.g * 0.7152 + bg.b * 0.0722;
            let lum_r = bg.r + (luma - bg.r) * 0.15;
            let lum_g = bg.g + (luma - bg.g) * 0.15;
            let lum_b = bg.b + (luma - bg.b) * 0.15;

            let uv_y = ((fy - rect.y) * inv_h).clamp(0.0, 1.0);
            let top_t = 1.0 - uv_y;
            let tint_r = ((params.tint.r * 0.94)
                + ((params.tint.r * 1.08 + 0.025) - (params.tint.r * 0.94)) * top_t)
                * 0.97
                + 0.015;
            let tint_g = ((params.tint.g * 0.94)
                + ((params.tint.g * 1.08 + 0.025) - (params.tint.g * 0.94)) * top_t)
                * 0.97
                + 0.015;
            let tint_b = ((params.tint.b * 0.94)
                + ((params.tint.b * 1.08 + 0.025) - (params.tint.b * 0.94)) * top_t)
                * 0.97
                + 0.015;

            let interior_mask = 1.0 - smoothstep_f32(-0.5, 0.0, d);
            let grain = acrylic_micro_grain(fx, fy) * noise_strength * interior_mask;
            let hairline = smoothstep_f32(-1.5, 0.0, d);
            let top_lit = 1.0 - uv_y * 0.55;
            let border_amp = border_base_amp * hairline * top_lit;

            let r = (lum_r + (tint_r - lum_r) * ta + grain + params.border.r * border_amp)
                .clamp(0.0, 1.0);
            let g = (lum_g + (tint_g - lum_g) * ta + grain + params.border.g * border_amp)
                .clamp(0.0, 1.0);
            let b = (lum_b + (tint_b - lum_b) * ta + grain + params.border.b * border_amp)
                .clamp(0.0, 1.0);
            let out_a = (cov + a_sh).clamp(0.0, 1.0);
            fb.blend_pixel(
                x,
                y,
                Color::new(
                    r * cov + 0.01 * a_sh,
                    g * cov + 0.015 * a_sh,
                    b * cov + 0.03 * a_sh,
                    out_a,
                ),
            );
        }
    }
}

/// Evaluates a single Liquid Glass pixel color (used by both full-card and hollow-rim paths).
#[allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
fn eval_liquid_glass_pixel(
    backdrop: &[Color],
    w: u32,
    h: u32,
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
    half_w: f32,
    half_h: f32,
    params: LiquidGlassParams,
) -> Option<Color> {
    let radius = sanitize_radius(params.radius, half_w, half_h);
    let d = sdf_rounded_box(fx - cx, fy - cy, half_w, half_h, radius);
    let cov = 1.0 - smoothstep_f32(-0.75, 0.75, d);
    if cov <= 0.0 {
        return None;
    }
    let uv_x = ((fx - (cx - half_w)) / (half_w * 2.0).max(1.0)).clamp(0.0, 1.0);
    let uv_y = ((fy - (cy - half_h)) / (half_h * 2.0).max(1.0)).clamp(0.0, 1.0);
    let ta = if params.tint.a.is_finite() {
        params.tint.a.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let fade_gate = smoothstep_f32(0.0, 0.15, ta);
    let rim_w = if params.rim_width.is_finite() {
        params.rim_width.max(1.0)
    } else {
        1.0
    };
    let is_rim = d > -rim_w;
    let lens_edge = if is_rim {
        smoothstep_f32(-rim_w, -0.5, d)
    } else {
        0.0
    };
    let ior = if params.ior.is_finite() {
        params.ior.max(1.0)
    } else {
        1.0
    };
    let rim_active = ior > 1.01;
    let spec_strength = if rim_active { 0.45_f32 } else { 0.08_f32 };

    let diag_sweep = smoothstep_f32(0.0, 1.0, uv_x * 0.45 + uv_y * 0.55);
    let ul_r = params.tint.r * 0.76 + 0.02;
    let ul_g = params.tint.g * 0.76 + 0.035;
    let ul_b = params.tint.b * 0.76 + 0.065;
    let br_r = params.tint.r * 1.16 + 0.16;
    let br_g = params.tint.g * 1.16 + 0.23;
    let br_b = params.tint.b * 1.16 + 0.34;
    let sweep_r = ul_r + (br_r - ul_r) * diag_sweep;
    let sweep_g = ul_g + (br_g - ul_g) * diag_sweep;
    let sweep_b = ul_b + (br_b - ul_b) * diag_sweep;

    let (eff_r, eff_g, eff_b, backdrop_valid) = if backdrop.is_empty() {
        (sweep_r, sweep_g, sweep_b, 0.0_f32)
    } else if is_rim {
        let p_uv_x = uv_x - 0.5;
        let p_uv_y = uv_y - 0.5;
        let p_uv_len = sqrt_f32(p_uv_x * p_uv_x + p_uv_y * p_uv_y).max(0.12);
        let in_x = -p_uv_x / p_uv_len;
        let in_y = -p_uv_y / p_uv_len;
        let ior_excess = (ior - 1.0).clamp(0.0, 0.60);
        let refract_amp = 0.020 + ior_excess * 0.015;
        #[allow(clippy::cast_precision_loss)]
        let fw = w.max(1) as f32;
        #[allow(clippy::cast_precision_loss)]
        let fh = h.max(1) as f32;
        let shift_x = in_x * (lens_edge * refract_amp * fw);
        let shift_y = in_y * (lens_edge * refract_amp * fh);
        let disp_x = in_x * (lens_edge * 0.003 * fw);
        let disp_y = in_y * (lens_edge * 0.003 * fh);
        let c0 = sample_clamped(backdrop, w, h, fx + shift_x, fy + shift_y);
        let cr = sample_clamped(backdrop, w, h, fx + shift_x + disp_x, fy + shift_y + disp_y);
        let cb = sample_clamped(backdrop, w, h, fx + shift_x - disp_x, fy + shift_y - disp_y);
        let valid = smoothstep_f32(0.01, 0.10, c0.a);
        (
            sweep_r + (cr.r - sweep_r) * valid,
            sweep_g + (c0.g - sweep_g) * valid,
            sweep_b + (cb.b - sweep_b) * valid,
            valid,
        )
    } else {
        let bg = sample_clamped(backdrop, w, h, fx, fy);
        let valid = smoothstep_f32(0.01, 0.10, bg.a);
        (
            sweep_r + (bg.r - sweep_r) * valid,
            sweep_g + (bg.g - sweep_g) * valid,
            sweep_b + (bg.b - sweep_b) * valid,
            valid,
        )
    };

    let tint_mix = 0.34 + 0.20 * ta;
    let caustic_amp = diag_sweep * 0.10 + lens_edge * (0.045 + spec_strength * 0.06);
    let body_r = (eff_r + (sweep_r - eff_r) * tint_mix + 0.76 * caustic_amp).clamp(0.0, 1.0);
    let body_g = (eff_g + (sweep_g - eff_g) * tint_mix + 0.88 * caustic_amp).clamp(0.0, 1.0);
    let body_b = (eff_b + (sweep_b - eff_b) * tint_mix + caustic_amp).clamp(0.0, 1.0);
    let center_a = 0.18 + 0.18 * ta;
    let body_a = (center_a + lens_edge * 0.12 * backdrop_valid) * fade_gate;

    let (rim_r, rim_g, rim_b, rim_a) = if is_rim {
        let bevel_band = smoothstep_f32(-1.5, 0.0, d);
        let rim_profile = bevel_band * (0.35 + 0.65 * bevel_band);
        let glass_rim_gain = if rim_active { 1.0_f32 } else { 0.05_f32 };
        let half_sum = f32::midpoint(uv_x, uv_y);
        let tl_diag = (1.0 - half_sum).clamp(0.0, 1.0);
        let br_diag = (half_sum - 0.15).clamp(0.0, 1.0);
        let fresnel_env = 0.56 + 0.32 * tl_diag + 0.24 * br_diag;
        let qx_pos = ((fx - cx).abs() - half_w + radius).max(0.0);
        let qy_pos = ((fy - cy).abs() - half_h + radius).max(0.0);
        let corner_t = ((qx_pos.min(qy_pos) / radius.max(1.0)) * 1.4).clamp(0.0, 1.0);
        let disp_prism = (uv_x - uv_y) * corner_t;
        let rr = (0.948 - 0.08 * disp_prism + 0.02 * corner_t).clamp(0.0, 1.0);
        let rg = (0.9805 + 0.01 * disp_prism + 0.05 * corner_t).clamp(0.0, 1.0);
        let rb = (1.0 + 0.10 * disp_prism + 0.10 * corner_t).clamp(0.0, 1.0);
        let ra = (rim_profile * glass_rim_gain * fresnel_env * 0.72).clamp(0.0, 0.86) * fade_gate;
        (rr, rg, rb, ra)
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };

    let body_through_a = body_a * (1.0 - rim_a);
    let fg_a = (rim_a + body_through_a).clamp(0.0, 1.0);
    let fg_r = rim_r * rim_a + body_r * body_through_a;
    let fg_g = rim_g * rim_a + body_g * body_through_a;
    let fg_b = rim_b * rim_a + body_b * body_through_a;
    Some(Color::new(fg_r * cov, fg_g * cov, fg_b * cov, fg_a * cov))
}

/// Renders a Liquid Glass card using the full-card single-pass evaluator.
pub fn draw_liquid_glass_full(
    fb: &mut Framebuffer,
    backdrop: &[Color],
    rect: Rect,
    params: LiquidGlassParams,
) {
    let half_w = rect.width * 0.5;
    let half_h = rect.height * 0.5;
    let cx = rect.x + half_w;
    let cy = rect.y + half_h;
    let (w, h) = (fb.width(), fb.height());
    let (x0, y0, x1, y1) = rect_pixel_bounds(rect, w, h);
    for y in y0..y1 {
        for x in x0..x1 {
            #[allow(clippy::cast_precision_loss)]
            let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
            if let Some(c) =
                eval_liquid_glass_pixel(backdrop, w, h, fx, fy, cx, cy, half_w, half_h, params)
            {
                fb.blend_pixel(x, y, c);
            }
        }
    }
}

/// Renders a Liquid Glass card using the split hollow-rim + flat-interior path.
#[allow(clippy::many_single_char_names)]
pub fn draw_liquid_glass_hollow_rim(
    fb: &mut Framebuffer,
    backdrop: &[Color],
    rect: Rect,
    params: LiquidGlassParams,
) {
    let half_w = rect.width * 0.5;
    let half_h = rect.height * 0.5;
    let cx = rect.x + half_w;
    let cy = rect.y + half_h;
    let radius = sanitize_radius(params.radius, half_w, half_h);
    let rim_w = if params.rim_width.is_finite() {
        params.rim_width.max(1.0)
    } else {
        1.0
    };
    let (w, h) = (fb.width(), fb.height());
    let (x0, y0, x1, y1) = rect_pixel_bounds(rect, w, h);
    let ta = if params.tint.a.is_finite() {
        params.tint.a.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let fade_gate = smoothstep_f32(0.0, 0.15, ta);
    let tint_mix = 0.34 + 0.20 * ta;
    let center_a = (0.18 + 0.18 * ta) * fade_gate;
    let inv_w = 1.0 / (half_w * 2.0).max(1.0);
    let inv_h = 1.0 / (half_h * 2.0).max(1.0);
    let left = cx - half_w;
    let top = cy - half_h;
    // Pass 1: Interior (skip refractive rim math, preserving exact parity with full-card pass).
    for y in y0..y1 {
        for x in x0..x1 {
            #[allow(clippy::cast_precision_loss)]
            let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
            let d = sdf_rounded_box(fx - cx, fy - cy, half_w, half_h, radius);
            if d <= -rim_w {
                let uv_x = ((fx - left) * inv_w).clamp(0.0, 1.0);
                let uv_y = ((fy - top) * inv_h).clamp(0.0, 1.0);
                let diag_sweep = smoothstep_f32(0.0, 1.0, uv_x * 0.45 + uv_y * 0.55);
                let ul_r = params.tint.r * 0.76 + 0.02;
                let ul_g = params.tint.g * 0.76 + 0.035;
                let ul_b = params.tint.b * 0.76 + 0.065;
                let br_r = params.tint.r * 1.16 + 0.16;
                let br_g = params.tint.g * 1.16 + 0.23;
                let br_b = params.tint.b * 1.16 + 0.34;
                let sweep_r = ul_r + (br_r - ul_r) * diag_sweep;
                let sweep_g = ul_g + (br_g - ul_g) * diag_sweep;
                let sweep_b = ul_b + (br_b - ul_b) * diag_sweep;
                let (eff_r, eff_g, eff_b) = if backdrop.is_empty() {
                    (sweep_r, sweep_g, sweep_b)
                } else {
                    let bg = sample_clamped(backdrop, w, h, fx, fy);
                    let valid = smoothstep_f32(0.01, 0.10, bg.a);
                    (
                        sweep_r + (bg.r - sweep_r) * valid,
                        sweep_g + (bg.g - sweep_g) * valid,
                        sweep_b + (bg.b - sweep_b) * valid,
                    )
                };
                let caustic_amp = diag_sweep * 0.10;
                let body_r =
                    (eff_r + (sweep_r - eff_r) * tint_mix + 0.76 * caustic_amp).clamp(0.0, 1.0);
                let body_g =
                    (eff_g + (sweep_g - eff_g) * tint_mix + 0.88 * caustic_amp).clamp(0.0, 1.0);
                let body_b = (eff_b + (sweep_b - eff_b) * tint_mix + caustic_amp).clamp(0.0, 1.0);
                fb.blend_pixel(
                    x,
                    y,
                    Color::new(
                        body_r * center_a,
                        body_g * center_a,
                        body_b * center_a,
                        center_a,
                    ),
                );
            }
        }
    }
    // Pass 2: Hollow refractive rim.
    for y in y0..y1 {
        for x in x0..x1 {
            #[allow(clippy::cast_precision_loss)]
            let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
            let d = sdf_rounded_box(fx - cx, fy - cy, half_w, half_h, radius);
            if d > -rim_w
                && d < 0.75
                && let Some(c) =
                    eval_liquid_glass_pixel(backdrop, w, h, fx, fy, cx, cy, half_w, half_h, params)
            {
                fb.blend_pixel(x, y, c);
            }
        }
    }
}

/// Blits an `R8` coverage glyph bitmap into `fb` tinted with premultiplied linear `color`,
/// safely clipping negative or out-of-bounds viewport and buffer coordinates without underflow.
pub fn blit_glyph_r8(
    fb: &mut Framebuffer,
    origin_x: i32,
    origin_y: i32,
    glyph_w: u32,
    glyph_h: u32,
    coverage: &[u8],
    color: Color,
) {
    let fb_w = i64::from(fb.width());
    let fb_h = i64::from(fb.height());
    let ox = i64::from(origin_x);
    let oy = i64::from(origin_y);
    let gw = i64::from(glyph_w);
    let gh = i64::from(glyph_h);
    if fb_w <= 0 || fb_h <= 0 || gw <= 0 || gh <= 0 || coverage.is_empty() {
        return;
    }
    let x_start = ox.max(0);
    let y_start = oy.max(0);
    let x_end = ox.saturating_add(gw).min(fb_w);
    let y_end = oy.saturating_add(gh).min(fb_h);
    if x_start >= x_end || y_start >= y_end {
        return;
    }
    let Ok(stride) = usize::try_from(glyph_w) else {
        return;
    };
    for py in y_start..y_end {
        let Ok(dy) = u32::try_from(py) else {
            continue;
        };
        let Ok(gy) = usize::try_from(py - oy) else {
            continue;
        };
        let Some(row_base) = gy.checked_mul(stride) else {
            continue;
        };
        for px in x_start..x_end {
            let Ok(dx) = u32::try_from(px) else {
                continue;
            };
            let Ok(gx) = usize::try_from(px - ox) else {
                continue;
            };
            let Some(idx) = row_base.checked_add(gx) else {
                continue;
            };
            let cov = f32::from(coverage.get(idx).copied().unwrap_or(0)) / 255.0;
            if cov > 0.0 {
                fb.blend_pixel(
                    dx,
                    dy,
                    Color::new(color.r * cov, color.g * cov, color.b * cov, color.a * cov),
                );
            }
        }
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn rect_pixel_bounds(rect: Rect, width: u32, height: u32) -> (u32, u32, u32, u32) {
    if !rect.x.is_finite()
        || !rect.y.is_finite()
        || !rect.width.is_finite()
        || !rect.height.is_finite()
        || rect.width <= 0.0
        || rect.height <= 0.0
        || rect.right() <= 0.0
        || rect.bottom() <= 0.0
    {
        return (0, 0, 0, 0);
    }
    let x0 = (rect.x.max(0.0) as u32).min(width);
    let y0 = (rect.y.max(0.0) as u32).min(height);
    let x1 = ((rect.right().max(0.0) + 1.0) as u32).min(width);
    let y1 = ((rect.bottom().max(0.0) + 1.0) as u32).min(height);
    (x0, y0, x1, y1)
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn sample_clamped(buf: &[Color], width: u32, height: u32, x: f32, y: f32) -> Color {
    if width == 0 || height == 0 {
        return Color::TRANSPARENT;
    }
    let ix = (x.max(0.0) as u32).min(width - 1);
    let iy = (y.max(0.0) as u32).min(height - 1);
    let idx = (iy as usize)
        .saturating_mul(width as usize)
        .saturating_add(ix as usize);
    buf.get(idx).copied().unwrap_or(Color::TRANSPARENT)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn floor_f32(v: f32) -> f32 {
    if !v.is_finite() || v.abs() >= 8_388_608.0 {
        return v;
    }
    let i = v as i32;
    if v < (i as f32) {
        i.saturating_sub(1) as f32
    } else {
        i as f32
    }
}

fn fract_f32(v: f32) -> f32 {
    (v - floor_f32(v)).clamp(0.0, 1.0)
}

fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let span = edge1 - edge0;
    if span <= 0.0 {
        return 0.0;
    }
    let t = ((x - edge0) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn floor_f64(v: f64) -> f64 {
    if !v.is_finite() || v.abs() >= 4_503_599_627_370_496.0 {
        return v;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    let i = v as i64;
    #[allow(clippy::cast_precision_loss)]
    let fi = i as f64;
    if v < fi { fi - 1.0 } else { fi }
}

#[allow(clippy::cast_possible_truncation)]
fn sin_f32(x: f32) -> f32 {
    let xd = f64::from(x);
    let tau = core::f64::consts::TAU;
    let mut r = xd - floor_f64(xd / tau) * tau;
    if r > core::f64::consts::PI {
        r -= core::f64::consts::TAU;
    }
    if r > core::f64::consts::FRAC_PI_2 {
        r = core::f64::consts::PI - r;
    } else if r < -core::f64::consts::FRAC_PI_2 {
        r = -core::f64::consts::PI - r;
    }
    let r2 = r * r;
    let mut term = r;
    let mut sum = r;
    // Odd Taylor series through r^11 / 11! gives full f32 precision on [-pi/2, pi/2].
    for k in 1_u32..=5 {
        let d0 = f64::from(2 * k);
        let d1 = f64::from(2 * k + 1);
        term *= -r2 / (d0 * d1);
        sum += term;
    }
    sum as f32
}

fn sqrt_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut guess = x.max(1.0);
    for _ in 0..8 {
        guess = f32::midpoint(guess, x / guess);
    }
    guess
}

fn pow_f32(base: f32, exp: f32) -> f32 {
    if base <= 0.0 {
        return 0.0;
    }
    // High-accuracy approximation via exp(exp * ln(base)) using range reduction.
    let ln_x = ln_f32(base);
    exp_f32(exp * ln_x)
}

fn ln_f32(x: f32) -> f32 {
    let mut v = x;
    let mut k = 0_i32;
    while v > 2.0 {
        v *= 0.5;
        k += 1;
    }
    while v < 0.5 {
        v *= 2.0;
        k -= 1;
    }
    let y = (v - 1.0) / (v + 1.0);
    let y2 = y * y;
    let mut term = y;
    let mut sum = y;
    for i in 1..=6_u32 {
        term *= y2;
        #[allow(clippy::cast_precision_loss)]
        {
            sum += term / ((2 * i + 1) as f32);
        }
    }
    #[allow(clippy::cast_precision_loss)]
    {
        2.0 * sum + (k as f32) * core::f32::consts::LN_2
    }
}

fn exp_f32(x: f32) -> f32 {
    let mut term = 1.0_f32;
    let mut sum = 1.0_f32;
    for i in 1..=10_u32 {
        #[allow(clippy::cast_precision_loss)]
        {
            term *= x / (i as f32);
        }
        sum += term;
    }
    sum
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::{
        ACRYLIC_MICRO_GRAIN_STRENGTH, AcrylicParams, LiquidGlassParams, acrylic_micro_grain,
        blit_glyph_r8, draw_acrylic_panel, draw_liquid_glass_full, draw_liquid_glass_hollow_rim,
        kawase_downsample, kawase_upsample,
    };
    use crate::framebuffer::Framebuffer;
    use diam_ui_core::geometry::{Color, Rect};

    #[test]
    fn liquid_glass_hollow_rim_matches_full_card_within_one_lsb() {
        let mut fb_full = Framebuffer::new(64, 64).unwrap();
        let mut fb_rim = Framebuffer::new(64, 64).unwrap();
        let bg_color = Color::new(0.2, 0.4, 0.8, 1.0);
        fb_full.clear(bg_color);
        fb_rim.clear(bg_color);
        let backdrop = fb_full.snapshot();
        let rect = Rect::new(8.0, 8.0, 48.0, 48.0);
        let params = LiquidGlassParams {
            tint: Color::new(0.9, 0.95, 1.0, 0.25),
            radius: 10.0,
            ior: 1.45,
            rim_width: 6.0,
        };
        draw_liquid_glass_full(&mut fb_full, &backdrop, rect, params);
        draw_liquid_glass_hollow_rim(&mut fb_rim, &backdrop, rect, params);

        let a = fb_full.to_srgb_rgba8();
        let b = fb_rim.to_srgb_rgba8();
        let max_diff = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| x.abs_diff(y))
            .max()
            .unwrap_or(0);
        assert!(max_diff <= 1, "max pixel diff was {max_diff}");
    }

    #[test]
    fn acrylic_kawase_glyph_and_dirty_tiles() {
        let mut fb = Framebuffer::new(64, 64).unwrap();
        fb.clear(Color::new(0.1, 0.2, 0.3, 1.0));
        let snap = fb.snapshot();
        let down = kawase_downsample(&snap, 64, 64, 1.5);
        let up = kawase_upsample(&down, 32, 32, 64, 64, 1.5);
        fb.clear_dirty_tiles();
        assert_eq!(fb.dirty_tile_count(), 0);

        draw_acrylic_panel(
            &mut fb,
            &up,
            Rect::new(4.0, 4.0, 20.0, 20.0),
            AcrylicParams {
                tint: Color::new(0.15, 0.15, 0.18, 0.6),
                border: Color::new(1.0, 1.0, 1.0, 0.12),
                radius: 4.0,
                noise_strength: 0.025,
            },
        );
        // Only the top-left 32x32 tile should be marked dirty.
        assert_eq!(fb.dirty_tile_count(), 1);

        let cov = [255_u8; 4];
        blit_glyph_r8(&mut fb, 8, 8, 2, 2, &cov, Color::WHITE);
        let px = fb.get_pixel(8, 8);
        assert!(px.r > 0.99 && px.g > 0.99 && px.b > 0.99);
    }

    #[test]
    fn blit_glyph_r8_clips_negative_and_out_of_bounds_safely() {
        let mut fb = Framebuffer::new(8, 8).unwrap();
        fb.clear(Color::new(0.0, 0.0, 0.0, 1.0));
        let cov = [255_u8; 16]; // 4x4

        // Partially off top-left: only (0..2, 0..3) should receive ink.
        blit_glyph_r8(&mut fb, -2, -1, 4, 4, &cov, Color::WHITE);
        assert!(fb.get_pixel(0, 0).r > 0.99);
        assert!(fb.get_pixel(1, 2).r > 0.99);
        assert!(fb.get_pixel(2, 0).r < 0.01);
        assert!(fb.get_pixel(0, 3).r < 0.01);

        // Partially off bottom-right: only (6..8, 6..8) should receive ink.
        blit_glyph_r8(&mut fb, 6, 6, 4, 4, &cov, Color::WHITE);
        assert!(fb.get_pixel(7, 7).r > 0.99);
        assert!(fb.get_pixel(5, 7).r < 0.01);

        // Completely off-screen and extreme bounds must be no-ops without overflow.
        blit_glyph_r8(
            &mut fb,
            i32::MIN,
            i32::MIN,
            u32::MAX,
            u32::MAX,
            &cov,
            Color::WHITE,
        );
        blit_glyph_r8(&mut fb, i32::MAX, i32::MAX, 4, 4, &cov, Color::WHITE);
        blit_glyph_r8(&mut fb, 2, 2, 4, 4, &[], Color::WHITE);
        assert!(fb.get_pixel(3, 3).r < 0.01);
    }

    fn sin_f64_ref(x: f64) -> f64 {
        let tau = core::f64::consts::TAU;
        let mut r = x - super::floor_f64(x / tau) * tau;
        if r > core::f64::consts::PI {
            r -= tau;
        }
        let r2 = r * r;
        let mut term = r;
        let mut sum = r;
        for k in 1_u32..=12 {
            term *= -r2 / f64::from((2 * k) * (2 * k + 1));
            sum += term;
        }
        sum
    }

    #[test]
    fn acrylic_micro_grain_matches_reference_hash_and_is_bounded() {
        let coords = [
            (0.5_f32, 0.5_f32),
            (1.5, 0.5),
            (0.5, 1.5),
            (63.5, 47.5),
            (640.5, 360.5),
            (1279.5, 719.5),
            (1920.5, 1080.5),
        ];
        let mut samples = alloc::vec::Vec::new();
        for (fx, fy) in coords {
            let g = acrylic_micro_grain(fx, fy);
            assert!((-0.5..=0.5).contains(&g), "grain {g} out of range");
            assert!(
                (g - acrylic_micro_grain(fx, fy)).abs() < 1e-7,
                "grain must be deterministic"
            );
            let dot = f64::from(fx * 12.9898 + fy * 78.233);
            let ref_prod = sin_f64_ref(dot) * f64::from(43_758.547_f32);
            let ref_g = (ref_prod - super::floor_f64(ref_prod)) - 0.5;
            #[allow(clippy::cast_possible_truncation)]
            let diff = (g - ref_g as f32).abs();
            assert!(
                diff < 0.02,
                "grain mismatch at ({fx}, {fy}): got {g}, ref {ref_g}"
            );
            samples.push(g);
        }
        let first = samples.first().copied().unwrap();
        assert!(
            samples.iter().any(|&v| (v - first).abs() > 0.05),
            "micro-grain should vary across screen coordinates"
        );
    }

    #[test]
    fn acrylic_panel_has_top_lit_hairline_micro_grain_and_empty_backdrop_support() {
        let mut fb_grain = Framebuffer::new(64, 64).unwrap();
        let mut fb_smooth = Framebuffer::new(64, 64).unwrap();
        let bg = Color::new(0.10, 0.14, 0.22, 1.0);
        fb_grain.clear(bg);
        fb_smooth.clear(bg);
        let rect = Rect::new(8.0, 8.0, 48.0, 48.0);
        let defaults = AcrylicParams::default();
        assert!(
            (defaults.noise_strength - ACRYLIC_MICRO_GRAIN_STRENGTH).abs() < 1e-6,
            "default AcrylicParams should use 0.022 micro-grain"
        );
        let params_grain = AcrylicParams {
            tint: Color::new(0.20, 0.24, 0.32, 0.56),
            border: Color::new(1.0, 1.0, 1.0, 0.24),
            radius: 8.0,
            noise_strength: ACRYLIC_MICRO_GRAIN_STRENGTH,
        };
        let params_smooth = AcrylicParams {
            noise_strength: 0.0,
            ..params_grain
        };
        let backdrop = fb_grain.snapshot();
        draw_acrylic_panel(&mut fb_grain, &backdrop, rect, params_grain);
        draw_acrylic_panel(&mut fb_smooth, &[], rect, params_smooth);

        // Top border pixel (uv_y near 0) must be measurably brighter than bottom border pixel (uv_y near 1).
        let top_px = fb_smooth.get_pixel(32, 8);
        let bot_px = fb_smooth.get_pixel(32, 55);
        assert!(
            top_px.r > bot_px.r + 0.01 && top_px.g > bot_px.g + 0.01 && top_px.b > bot_px.b + 0.01,
            "expected top-lit hairline border: top={top_px:?} bot={bot_px:?}"
        );

        // Micro-grain interior (d < -2.0) must exhibit subtle bounded ~2.2% variation vs. smooth panel.
        let mut max_delta = 0.0_f32;
        let mut nonzero_deltas = 0_usize;
        for y in 16..48 {
            for x in 16..48 {
                let d = (fb_grain.get_pixel(x, y).r - fb_smooth.get_pixel(x, y).r).abs();
                if d > 1e-4 {
                    nonzero_deltas += 1;
                }
                if d > max_delta {
                    max_delta = d;
                }
            }
        }
        assert!(nonzero_deltas > 100, "expected interior grain variation");
        assert!(
            max_delta > 0.002 && max_delta <= ACRYLIC_MICRO_GRAIN_STRENGTH * 0.65,
            "unexpected grain amplitude max_delta={max_delta}"
        );
    }

    #[test]
    fn liquid_glass_has_diagonal_sheen_and_crisp_fresnel_rim() {
        let mut fb_rim = Framebuffer::new(96, 96).unwrap();
        let mut fb_norim = Framebuffer::new(96, 96).unwrap();
        let bg = Color::new(0.08, 0.10, 0.14, 1.0);
        fb_rim.clear(bg);
        fb_norim.clear(bg);
        let backdrop = fb_rim.snapshot();
        let rect = Rect::new(8.0, 8.0, 80.0, 80.0);
        draw_liquid_glass_full(
            &mut fb_rim,
            &backdrop,
            rect,
            LiquidGlassParams {
                tint: Color::new(0.16, 0.21, 0.31, 0.42),
                radius: 14.0,
                ior: 1.45,
                rim_width: 20.0,
            },
        );
        draw_liquid_glass_full(
            &mut fb_norim,
            &backdrop,
            rect,
            LiquidGlassParams {
                tint: Color::new(0.16, 0.21, 0.31, 0.42),
                radius: 14.0,
                ior: 1.0,
                rim_width: 4.0,
            },
        );
        let ul = fb_rim.get_pixel(24, 24);
        let br = fb_rim.get_pixel(72, 72);
        let ul_lum = ul.r + ul.g + ul.b;
        let br_lum = br.r + br.g + br.b;
        assert!(
            br_lum > ul_lum + 0.03,
            "expected lower-right diagonal sheen brighter than upper-left: ul={ul:?} br={br:?}"
        );
        let rim_on = fb_rim.get_pixel(48, 8);
        let rim_off = fb_norim.get_pixel(48, 8);
        assert!(
            (rim_on.r + rim_on.g + rim_on.b) > (rim_off.r + rim_off.g + rim_off.b) + 0.25,
            "expected crisp Fresnel rim brighter when ior=1.45: on={rim_on:?} off={rim_off:?}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn liquid_glass_edge_case_radii_thin_widgets_and_backdrop_slices() {
        let bg = Color::new(0.18, 0.30, 0.56, 1.0);
        let rect = Rect::new(2.0, 2.0, 12.0, 12.0);
        let base_params = LiquidGlassParams {
            tint: Color::new(0.85, 0.92, 1.0, 0.35),
            radius: 0.0,
            ior: 1.45,
            rim_width: 4.0,
        };

        let mut fb_zero = Framebuffer::new(16, 16).unwrap();
        let mut fb_neg = Framebuffer::new(16, 16).unwrap();
        let mut fb_half = Framebuffer::new(16, 16).unwrap();
        let mut fb_huge = Framebuffer::new(16, 16).unwrap();
        for fb in [&mut fb_zero, &mut fb_neg, &mut fb_half, &mut fb_huge] {
            fb.clear(bg);
        }
        let backdrop = fb_zero.snapshot();
        draw_liquid_glass_full(&mut fb_zero, &backdrop, rect, base_params);
        draw_liquid_glass_full(
            &mut fb_neg,
            &backdrop,
            rect,
            LiquidGlassParams {
                radius: -12.0,
                ..base_params
            },
        );
        assert_eq!(fb_zero.to_srgb_rgba8(), fb_neg.to_srgb_rgba8());

        draw_liquid_glass_full(
            &mut fb_half,
            &backdrop,
            rect,
            LiquidGlassParams {
                radius: 6.0,
                ..base_params
            },
        );
        draw_liquid_glass_full(
            &mut fb_huge,
            &backdrop,
            rect,
            LiquidGlassParams {
                radius: 9_999.0,
                ..base_params
            },
        );
        assert_eq!(fb_half.to_srgb_rgba8(), fb_huge.to_srgb_rgba8());

        for radius in [0.0_f32, 1.0, 9_999.0] {
            for rim_width in [0.0_f32, 1.0, 20.0] {
                let mut fb_full = Framebuffer::new(16, 16).unwrap();
                let mut fb_rim = Framebuffer::new(16, 16).unwrap();
                fb_full.clear(bg);
                fb_rim.clear(bg);
                let p = LiquidGlassParams {
                    radius,
                    rim_width,
                    ..base_params
                };
                draw_liquid_glass_full(&mut fb_full, &backdrop, rect, p);
                draw_liquid_glass_hollow_rim(&mut fb_rim, &backdrop, rect, p);
                let max_diff = fb_full
                    .to_srgb_rgba8()
                    .into_iter()
                    .zip(fb_rim.to_srgb_rgba8())
                    .map(|(a, b)| a.abs_diff(b))
                    .max()
                    .unwrap_or(0);
                assert!(max_diff <= 1, "r={radius} rim={rim_width} diff={max_diff}");
            }
        }

        // Thin 1px widgets, 1x1 framebuffer, empty/short backdrops, and off-screen/empty rects.
        let mut fb1 = Framebuffer::new(1, 1).unwrap();
        fb1.clear(bg);
        draw_liquid_glass_full(&mut fb1, &[], Rect::new(0.0, 0.0, 1.0, 1.0), base_params);
        draw_liquid_glass_hollow_rim(
            &mut fb1,
            &[Color::WHITE; 3],
            Rect::new(0.0, 0.0, 1.0, 1.0),
            base_params,
        );

        let mut fb_thin = Framebuffer::new(16, 16).unwrap();
        fb_thin.clear(bg);
        let short_bd = [Color::WHITE; 3];
        for thin_rect in [
            Rect::new(2.0, 2.0, 1.0, 12.0),
            Rect::new(2.0, 2.0, 12.0, 1.0),
            Rect::new(8.0, 8.0, 1.0, 1.0),
        ] {
            draw_liquid_glass_full(&mut fb_thin, &[], thin_rect, base_params);
            draw_liquid_glass_hollow_rim(&mut fb_thin, &short_bd, thin_rect, base_params);
        }

        fb_thin.clear_dirty_tiles();
        for noop_rect in [
            Rect::new(2.0, 2.0, 0.0, 10.0),
            Rect::new(0.0, 0.0, 0.0, 0.0),
            Rect::new(-40.0, -40.0, 8.0, 8.0),
            Rect::new(64.0, 64.0, 8.0, 8.0),
        ] {
            draw_liquid_glass_full(&mut fb_thin, &backdrop, noop_rect, base_params);
            draw_liquid_glass_hollow_rim(&mut fb_thin, &backdrop, noop_rect, base_params);
        }
        assert_eq!(fb_thin.dirty_tile_count(), 0);

        let mut rr_neg = Framebuffer::new(16, 16).unwrap();
        let mut rr_zero = Framebuffer::new(16, 16).unwrap();
        let mut rr_half = Framebuffer::new(16, 16).unwrap();
        let mut rr_huge = Framebuffer::new(16, 16).unwrap();
        super::draw_rounded_rect(&mut rr_neg, rect, -5.0, Color::WHITE);
        super::draw_rounded_rect(&mut rr_zero, rect, 0.0, Color::WHITE);
        super::draw_rounded_rect(&mut rr_half, rect, 6.0, Color::WHITE);
        super::draw_rounded_rect(&mut rr_huge, rect, 9_999.0, Color::WHITE);
        assert_eq!(rr_neg.to_srgb_rgba8(), rr_zero.to_srgb_rgba8());
        assert_eq!(rr_half.to_srgb_rgba8(), rr_huge.to_srgb_rgba8());
        assert!(rr_huge.get_pixel(8, 8).r > 0.99);
    }
}