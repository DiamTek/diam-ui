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
    let qx = px.abs() - half_w + radius;
    let qy = py.abs() - half_h + radius;
    let outside = sqrt_f32(qx.max(0.0) * qx.max(0.0) + qy.max(0.0) * qy.max(0.0));
    let inside = qx.max(qy).min(0.0);
    outside + inside - radius
}

/// Interleaved Gradient Noise (IGN) ALU grain generator in `[0, 1)`.
#[must_use]
pub fn ign_noise(x: f32, y: f32) -> f32 {
    let dot = x * 0.067_110_56 + y * 0.005_837_15;
    let inner = dot - floor_f32(dot);
    let v = 52.982_918 * inner;
    v - floor_f32(v)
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
    /// Noise amplitude (`0.025` standard Acrylic grain).
    pub noise_strength: f32,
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
                radius,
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

/// Draws a 4-layer Acrylic panel (blurred backdrop + luminosity + tint + IGN noise + bevel).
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
    let w = fb.width();
    let h = fb.height();
    let (x0, y0, x1, y1) = rect_pixel_bounds(rect, w, h);

    for y in y0..y1 {
        for x in x0..x1 {
            #[allow(clippy::cast_precision_loss)]
            let fx = x as f32 + 0.5;
            #[allow(clippy::cast_precision_loss)]
            let fy = y as f32 + 0.5;
            let d = sdf_rounded_box(fx - cx, fy - cy, half_w, half_h, params.radius);
            let aa = (0.5 - d).clamp(0.0, 1.0);
            if aa <= 0.0 {
                continue;
            }
            let bg = sample_clamped(backdrop, w, h, fx, fy);
            let luma = bg.r * 0.2126 + bg.g * 0.7152 + bg.b * 0.0722;
            let lum_r = bg.r + (luma - bg.r) * 0.15;
            let lum_g = bg.g + (luma - bg.g) * 0.15;
            let lum_b = bg.b + (luma - bg.b) * 0.15;
            let ta = params.tint.a.clamp(0.0, 1.0);
            let grain = (ign_noise(fx, fy) - 0.5) * params.noise_strength;
            let bevel = (1.0 - (d + 0.5).abs()).clamp(0.0, 1.0);
            let r = (lum_r + (params.tint.r - lum_r) * ta + grain + params.border.r * bevel)
                .clamp(0.0, 1.0);
            let g = (lum_g + (params.tint.g - lum_g) * ta + grain + params.border.g * bevel)
                .clamp(0.0, 1.0);
            let b = (lum_b + (params.tint.b - lum_b) * ta + grain + params.border.b * bevel)
                .clamp(0.0, 1.0);
            fb.blend_pixel(x, y, Color::new(r * aa, g * aa, b * aa, aa));
        }
    }
}

/// Evaluates a single Liquid Glass pixel color (used by both full-card and hollow-rim paths).
#[allow(clippy::many_single_char_names, clippy::too_many_arguments)]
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
    let d = sdf_rounded_box(fx - cx, fy - cy, half_w, half_h, params.radius);
    let aa = (0.5 - d).clamp(0.0, 1.0);
    if aa <= 0.0 {
        return None;
    }
    let is_rim = d > -params.rim_width;
    let (sample_x, sample_y, fresnel) = if is_rim {
        let gx = sdf_rounded_box(fx + 0.5 - cx, fy - cy, half_w, half_h, params.radius)
            - sdf_rounded_box(fx - 0.5 - cx, fy - cy, half_w, half_h, params.radius);
        let gy = sdf_rounded_box(fx - cx, fy + 0.5 - cy, half_w, half_h, params.radius)
            - sdf_rounded_box(fx - cx, fy - 0.5 - cy, half_w, half_h, params.radius);
        let gl = sqrt_f32(gx * gx + gy * gy).max(1e-4);
        let (nx, ny) = (gx / gl, gy / gl);
        let eta = 1.0 / params.ior.max(1.0);
        let shift = (1.0 - eta) * 4.0;
        let cos_theta = ((params.rim_width + d) / params.rim_width.max(1.0)).clamp(0.0, 1.0);
        (
            fx + nx * shift,
            fy + ny * shift,
            schlick_fresnel(1.0 - cos_theta, params.ior),
        )
    } else {
        (fx, fy, 0.0)
    };
    let bg = sample_clamped(backdrop, w, h, sample_x, sample_y);
    let ta = params.tint.a.clamp(0.0, 1.0);
    let r = (bg.r + (params.tint.r - bg.r) * ta + fresnel * 0.35).clamp(0.0, 1.0);
    let g = (bg.g + (params.tint.g - bg.g) * ta + fresnel * 0.35).clamp(0.0, 1.0);
    let b = (bg.b + (params.tint.b - bg.b) * ta + fresnel * 0.35).clamp(0.0, 1.0);
    Some(Color::new(r * aa, g * aa, b * aa, aa))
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
    let (w, h) = (fb.width(), fb.height());
    let (x0, y0, x1, y1) = rect_pixel_bounds(rect, w, h);
    // Pass 1: Flat interior (skip refractive rim math).
    for y in y0..y1 {
        for x in x0..x1 {
            #[allow(clippy::cast_precision_loss)]
            let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
            let d = sdf_rounded_box(fx - cx, fy - cy, half_w, half_h, params.radius);
            if d <= -params.rim_width {
                let bg = sample_clamped(backdrop, w, h, fx, fy);
                let ta = params.tint.a.clamp(0.0, 1.0);
                let r = (bg.r + (params.tint.r - bg.r) * ta).clamp(0.0, 1.0);
                let g = (bg.g + (params.tint.g - bg.g) * ta).clamp(0.0, 1.0);
                let b = (bg.b + (params.tint.b - bg.b) * ta).clamp(0.0, 1.0);
                fb.blend_pixel(x, y, Color::new(r, g, b, 1.0));
            }
        }
    }
    // Pass 2: Hollow refractive rim.
    for y in y0..y1 {
        for x in x0..x1 {
            #[allow(clippy::cast_precision_loss)]
            let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
            let d = sdf_rounded_box(fx - cx, fy - cy, half_w, half_h, params.radius);
            if d > -params.rim_width
                && d <= 0.5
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
    let i = v as i32;
    if v < (i as f32) {
        (i - 1) as f32
    } else {
        i as f32
    }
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
        AcrylicParams, LiquidGlassParams, blit_glyph_r8, draw_acrylic_panel,
        draw_liquid_glass_full, draw_liquid_glass_hollow_rim, kawase_downsample, kawase_upsample,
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
}