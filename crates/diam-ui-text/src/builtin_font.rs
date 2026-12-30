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

//! Built-in printable ASCII (`0x20..=0x7E`) glyph atlas packed at `24×36`
//! inside `48×48` cells of a `2048×2048` `R8` texture.
//!
//! When the `std` feature is enabled on desktop platforms, the atlas is
//! populated from the native system UI TrueType font (`Segoe UI`, `SF NS`, or
//! `DejaVu Sans`). On `#![no_std]` / WASM / mobile targets or when no system
//! font is available, it falls back seamlessly to the embedded analytical SDF
//! vector sans-serif rasterizer.

#![forbid(unsafe_code)]

use alloc::vec::Vec;
use diam_ui_core::gpu_types::GlyphInstance;

/// Number of columns per row in the built-in atlas grid.
pub const ATLAS_GRID_COLS: usize = 16;
/// Cell stride in pixels inside the built-in `R8` atlas.
pub const ATLAS_CELL_SIZE: u16 = 48;
/// Logical glyph bitmap width in atlas pixels.
pub const GLYPH_W: u16 = 24;
/// Logical glyph bitmap height in atlas pixels.
pub const GLYPH_H: u16 = 36;
/// Default horizontal advance between characters at `scale = 1.0`.
pub const GLYPH_ADVANCE: f32 = 12.0;

const PI: f32 = core::f32::consts::PI;
const TAU: f32 = core::f32::consts::TAU;
const STROKE_RADIUS: f32 = 0.048;
const AA_SCALE: f32 = 22.0;

/// Normalized geometric stroke primitive in `[0.0..=1.0] × [0.0..=1.0]`
/// (top = `0.0`, cap-top ≈ `0.14`, x-height ≈ `0.36`, baseline ≈ `0.76`,
/// descender ≈ `0.94`).
#[derive(Clone, Copy)]
enum Prim {
    /// Line segment from `(x0, y0)` to `(x1, y1)`.
    Line(f32, f32, f32, f32),
    /// Circular arc centered at `(cx, cy)` with radius `r`, sweeping clockwise
    /// from `start_deg` to `end_deg` (`0°` = +X right, `90°` = +Y down).
    Arc(f32, f32, f32, f32, f32),
}

struct GlyphDef {
    advance: f32,
    prims: &'static [Prim],
}

/// Pure-`core` rounding to the nearest integer float, returning `0.0` for non-finite inputs.
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn round_f32(v: f32) -> f32 {
    if !v.is_finite() {
        return 0.0;
    }
    let clamped = v.clamp(-1.0e8, 1.0e8);
    if clamped >= 0.0 {
        ((clamped + 0.5) as i32) as f32
    } else {
        ((clamped - 0.5) as i32) as f32
    }
}

/// Pure-`core` square root using Newton-Raphson iterations.
#[inline]
fn sqrt_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let bits = x.to_bits();
    let guess = f32::from_bits(0x1FBD_1DF5_u32.saturating_add(bits >> 1));
    let mut y = guess;
    y = f32::midpoint(y, x / y);
    y = f32::midpoint(y, x / y);
    y = f32::midpoint(y, x / y);
    y
}

/// Normalizes an angle in radians to `[-PI, PI]`.
#[inline]
fn wrap_pi(mut a: f32) -> f32 {
    while a > PI {
        a -= TAU;
    }
    while a < -PI {
        a += TAU;
    }
    a
}

/// Pure-`core` sine approximation accurate to `< 2e-4` over `[-PI, PI]`.
#[inline]
fn sin_rad(rad: f32) -> f32 {
    let angle = wrap_pi(rad);
    let lin = 4.0 / PI;
    let quad = -4.0 / (PI * PI);
    let approx = lin * angle + quad * angle * angle.abs();
    0.225 * (approx * approx.abs() - approx) + approx
}

/// Pure-`core` `(sin, cos)` for an angle in degrees.
#[inline]
fn sin_cos_deg(deg: f32) -> (f32, f32) {
    let rad = deg * (PI / 180.0);
    (sin_rad(rad), sin_rad(rad + PI * 0.5))
}

/// Pure-`core` `atan2(y, x)` returning radians in `[-PI, PI]`.
#[inline]
fn atan2_f32(y: f32, x: f32) -> f32 {
    let abs_y = y.abs() + 1e-10;
    let (r, angle) = if x >= 0.0 {
        ((x - abs_y) / (x + abs_y), PI * 0.25)
    } else {
        ((x + abs_y) / (abs_y - x), PI * 0.75)
    };
    let a = angle + (0.1963 * r * r - 0.9817) * r;
    if y < 0.0 { -a } else { a }
}

/// Exact Euclidean distance from point `(px, py)` to segment `(x0, y0)-(x1, y1)`.
#[inline]
fn dist_segment(px: f32, py: f32, x0: f32, y0: f32, x1: f32, y1: f32) -> f32 {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len_sq = dx * dx + dy * dy;
    let t = if len_sq > 1e-12 {
        (((px - x0) * dx + (py - y0) * dy) / len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let qx = x0 + dx * t - px;
    let qy = y0 + dy * t - py;
    sqrt_f32(qx * qx + qy * qy)
}

/// Exact Euclidean distance from point `(px, py)` to circular arc.
#[inline]
fn dist_arc(px: f32, py: f32, cx: f32, cy: f32, r: f32, start_deg: f32, end_deg: f32) -> f32 {
    let rx = px - cx;
    let ry = py - cy;
    let d_center = sqrt_f32(rx * rx + ry * ry);
    let mut ang = atan2_f32(ry, rx) * (180.0 / PI);
    let sweep = end_deg - start_deg;
    while ang < start_deg {
        ang += 360.0;
    }
    while ang >= start_deg + 360.0 {
        ang -= 360.0;
    }
    if sweep >= 360.0 || ang <= start_deg + sweep {
        (d_center - r).abs()
    } else {
        let (s0, c0) = sin_cos_deg(start_deg);
        let (s1, c1) = sin_cos_deg(end_deg);
        let ax = cx + r * c0 - px;
        let ay = cy + r * s0 - py;
        let bx = cx + r * c1 - px;
        let by = cy + r * s1 - py;
        let d0 = sqrt_f32(ax * ax + ay * ay);
        let d1 = sqrt_f32(bx * bx + by * by);
        if d0 < d1 { d0 } else { d1 }
    }
}

/// Left-aligned fallback vector sans-serif glyphs with advances matched to
/// actual ink extents + consistent sidebearings (`advance ≈ (x_max + 0.10) * 12.0`).
#[rustfmt::skip]
const GLYPHS: [GlyphDef; 95] = [
    // 0x20 ' '
    GlyphDef { advance: 4.5, prims: &[] },
    // 0x21 '!'
    GlyphDef { advance: 4.0, prims: &[Prim::Line(0.14, 0.14, 0.14, 0.58), Prim::Line(0.14, 0.72, 0.14, 0.76)] },
    // 0x22 '"'
    GlyphDef { advance: 5.5, prims: &[Prim::Line(0.12, 0.14, 0.12, 0.32), Prim::Line(0.32, 0.14, 0.32, 0.32)] },
    // 0x23 '#'
    GlyphDef { advance: 10.0, prims: &[Prim::Line(0.24, 0.18, 0.16, 0.74), Prim::Line(0.58, 0.18, 0.50, 0.74), Prim::Line(0.08, 0.36, 0.70, 0.36), Prim::Line(0.06, 0.56, 0.68, 0.56)] },
    // 0x24 '$'
    GlyphDef { advance: 8.5, prims: &[Prim::Line(0.34, 0.08, 0.34, 0.82), Prim::Arc(0.34, 0.31, 0.16, 180.0, 350.0), Prim::Line(0.18, 0.34, 0.50, 0.56), Prim::Arc(0.34, 0.59, 0.16, 0.0, 175.0)] },
    // 0x25 '%'
    GlyphDef { advance: 10.5, prims: &[Prim::Line(0.10, 0.76, 0.70, 0.14), Prim::Arc(0.20, 0.26, 0.11, 0.0, 360.0), Prim::Arc(0.60, 0.64, 0.11, 0.0, 360.0)] },
    // 0x26 '&'
    GlyphDef { advance: 10.0, prims: &[Prim::Arc(0.34, 0.28, 0.14, 120.0, 380.0), Prim::Arc(0.30, 0.60, 0.18, 60.0, 260.0), Prim::Line(0.24, 0.40, 0.66, 0.76), Prim::Line(0.66, 0.50, 0.42, 0.76)] },
    // 0x27 '\''
    GlyphDef { advance: 3.5, prims: &[Prim::Line(0.14, 0.14, 0.12, 0.32)] },
    // 0x28 '('
    GlyphDef { advance: 4.5, prims: &[Prim::Arc(0.56, 0.48, 0.48, 130.0, 230.0)] },
    // 0x29 ')'
    GlyphDef { advance: 4.5, prims: &[Prim::Arc(-0.26, 0.48, 0.48, -50.0, 50.0)] },
    // 0x2A '*'
    GlyphDef { advance: 7.5, prims: &[Prim::Line(0.32, 0.18, 0.32, 0.48), Prim::Line(0.10, 0.26, 0.54, 0.40), Prim::Line(0.54, 0.26, 0.10, 0.40)] },
    // 0x2B '+'
    GlyphDef { advance: 8.5, prims: &[Prim::Line(0.34, 0.28, 0.34, 0.66), Prim::Line(0.08, 0.47, 0.60, 0.47)] },
    // 0x2C ','
    GlyphDef { advance: 4.0, prims: &[Prim::Line(0.16, 0.72, 0.10, 0.90)] },
    // 0x2D '-'
    GlyphDef { advance: 6.5, prims: &[Prim::Line(0.10, 0.48, 0.46, 0.48)] },
    // 0x2E '.'
    GlyphDef { advance: 4.0, prims: &[Prim::Line(0.14, 0.72, 0.14, 0.76)] },
    // 0x2F '/'
    GlyphDef { advance: 5.5, prims: &[Prim::Line(0.08, 0.80, 0.38, 0.14)] },
    // 0x30 '0'
    GlyphDef { advance: 8.0, prims: &[Prim::Arc(0.32, 0.36, 0.22, 180.0, 360.0), Prim::Arc(0.32, 0.54, 0.22, 0.0, 180.0), Prim::Line(0.10, 0.36, 0.10, 0.54), Prim::Line(0.54, 0.36, 0.54, 0.54)] },
    // 0x31 '1'
    GlyphDef { advance: 6.0, prims: &[Prim::Line(0.26, 0.14, 0.26, 0.76), Prim::Line(0.10, 0.26, 0.26, 0.14), Prim::Line(0.10, 0.76, 0.42, 0.76)] },
    // 0x32 '2'
    GlyphDef { advance: 8.0, prims: &[Prim::Arc(0.32, 0.32, 0.20, 180.0, 390.0), Prim::Line(0.49, 0.42, 0.10, 0.76), Prim::Line(0.10, 0.76, 0.56, 0.76)] },
    // 0x33 '3'
    GlyphDef { advance: 8.0, prims: &[Prim::Arc(0.32, 0.30, 0.16, 200.0, 450.0), Prim::Arc(0.32, 0.60, 0.17, -90.0, 165.0)] },
    // 0x34 '4'
    GlyphDef { advance: 8.5, prims: &[Prim::Line(0.48, 0.14, 0.48, 0.76), Prim::Line(0.48, 0.14, 0.08, 0.58), Prim::Line(0.08, 0.58, 0.60, 0.58)] },
    // 0x35 '5'
    GlyphDef { advance: 8.0, prims: &[Prim::Line(0.52, 0.14, 0.10, 0.14), Prim::Line(0.10, 0.14, 0.10, 0.44), Prim::Line(0.10, 0.44, 0.32, 0.40), Prim::Arc(0.32, 0.58, 0.19, -90.0, 155.0)] },
    // 0x36 '6'
    GlyphDef { advance: 8.0, prims: &[Prim::Arc(0.32, 0.36, 0.22, 180.0, 315.0), Prim::Line(0.10, 0.36, 0.10, 0.56), Prim::Arc(0.32, 0.56, 0.22, 0.0, 360.0)] },
    // 0x37 '7'
    GlyphDef { advance: 8.0, prims: &[Prim::Line(0.08, 0.14, 0.56, 0.14), Prim::Line(0.56, 0.14, 0.22, 0.76)] },
    // 0x38 '8'
    GlyphDef { advance: 8.0, prims: &[Prim::Arc(0.32, 0.30, 0.16, 0.0, 360.0), Prim::Arc(0.32, 0.60, 0.18, 0.0, 360.0)] },
    // 0x39 '9'
    GlyphDef { advance: 8.0, prims: &[Prim::Arc(0.32, 0.34, 0.20, 0.0, 360.0), Prim::Line(0.52, 0.34, 0.52, 0.56), Prim::Arc(0.30, 0.56, 0.22, 0.0, 135.0)] },
    // 0x3A ':'
    GlyphDef { advance: 4.0, prims: &[Prim::Line(0.14, 0.38, 0.14, 0.42), Prim::Line(0.14, 0.72, 0.14, 0.76)] },
    // 0x3B ';'
    GlyphDef { advance: 4.0, prims: &[Prim::Line(0.16, 0.38, 0.16, 0.42), Prim::Line(0.16, 0.72, 0.10, 0.90)] },
    // 0x3C '<'
    GlyphDef { advance: 8.0, prims: &[Prim::Line(0.52, 0.26, 0.10, 0.48), Prim::Line(0.10, 0.48, 0.52, 0.70)] },
    // 0x3D '='
    GlyphDef { advance: 8.0, prims: &[Prim::Line(0.10, 0.38, 0.54, 0.38), Prim::Line(0.10, 0.58, 0.54, 0.58)] },
    // 0x3E '>'
    GlyphDef { advance: 8.0, prims: &[Prim::Line(0.10, 0.26, 0.52, 0.48), Prim::Line(0.52, 0.48, 0.10, 0.70)] },
    // 0x3F '?'
    GlyphDef { advance: 7.5, prims: &[Prim::Arc(0.30, 0.30, 0.18, 180.0, 410.0), Prim::Line(0.42, 0.44, 0.30, 0.56), Prim::Line(0.30, 0.56, 0.30, 0.60), Prim::Line(0.30, 0.72, 0.30, 0.76)] },
    // 0x40 '@'
    GlyphDef { advance: 11.0, prims: &[Prim::Arc(0.42, 0.48, 0.30, 45.0, 360.0), Prim::Arc(0.42, 0.48, 0.14, 0.0, 360.0), Prim::Line(0.56, 0.36, 0.56, 0.58), Prim::Arc(0.64, 0.56, 0.08, 0.0, 180.0)] },
    // 0x41 'A'
    GlyphDef { advance: 9.5, prims: &[Prim::Line(0.38, 0.14, 0.08, 0.76), Prim::Line(0.38, 0.14, 0.68, 0.76), Prim::Line(0.18, 0.56, 0.58, 0.56)] },
    // 0x42 'B'
    GlyphDef { advance: 9.0, prims: &[Prim::Line(0.10, 0.14, 0.10, 0.76), Prim::Line(0.10, 0.14, 0.40, 0.14), Prim::Line(0.10, 0.44, 0.42, 0.44), Prim::Line(0.10, 0.76, 0.42, 0.76), Prim::Arc(0.40, 0.29, 0.15, -90.0, 90.0), Prim::Arc(0.42, 0.60, 0.16, -90.0, 90.0)] },
    // 0x43 'C'
    GlyphDef { advance: 9.0, prims: &[Prim::Arc(0.34, 0.38, 0.24, 180.0, 340.0), Prim::Arc(0.34, 0.52, 0.24, 20.0, 180.0), Prim::Line(0.10, 0.38, 0.10, 0.52)] },
    // 0x44 'D'
    GlyphDef { advance: 9.5, prims: &[Prim::Line(0.10, 0.14, 0.10, 0.76), Prim::Line(0.10, 0.14, 0.34, 0.14), Prim::Line(0.10, 0.76, 0.34, 0.76), Prim::Arc(0.34, 0.45, 0.31, -90.0, 90.0)] },
    // 0x45 'E'
    GlyphDef { advance: 8.0, prims: &[Prim::Line(0.10, 0.14, 0.10, 0.76), Prim::Line(0.10, 0.14, 0.56, 0.14), Prim::Line(0.10, 0.44, 0.48, 0.44), Prim::Line(0.10, 0.76, 0.56, 0.76)] },
    // 0x46 'F'
    GlyphDef { advance: 7.5, prims: &[Prim::Line(0.10, 0.14, 0.10, 0.76), Prim::Line(0.10, 0.14, 0.56, 0.14), Prim::Line(0.10, 0.44, 0.48, 0.44)] },
    // 0x47 'G'
    GlyphDef { advance: 9.5, prims: &[Prim::Arc(0.34, 0.38, 0.24, 180.0, 340.0), Prim::Arc(0.34, 0.52, 0.24, 0.0, 180.0), Prim::Line(0.10, 0.38, 0.10, 0.52), Prim::Line(0.36, 0.52, 0.58, 0.52)] },
    // 0x48 'H'
    GlyphDef { advance: 9.0, prims: &[Prim::Line(0.10, 0.14, 0.10, 0.76), Prim::Line(0.60, 0.14, 0.60, 0.76), Prim::Line(0.10, 0.44, 0.60, 0.44)] },
    // 0x49 'I'
    GlyphDef { advance: 4.0, prims: &[Prim::Line(0.14, 0.14, 0.14, 0.76)] },
    // 0x4A 'J'
    GlyphDef { advance: 7.0, prims: &[Prim::Line(0.46, 0.14, 0.46, 0.56), Prim::Arc(0.28, 0.56, 0.18, 0.0, 175.0)] },
    // 0x4B 'K'
    GlyphDef { advance: 9.0, prims: &[Prim::Line(0.10, 0.14, 0.10, 0.76), Prim::Line(0.60, 0.14, 0.10, 0.48), Prim::Line(0.28, 0.38, 0.62, 0.76)] },
    // 0x4C 'L'
    GlyphDef { advance: 8.0, prims: &[Prim::Line(0.10, 0.14, 0.10, 0.76), Prim::Line(0.10, 0.76, 0.56, 0.76)] },
    // 0x4D 'M'
    GlyphDef { advance: 11.5, prims: &[Prim::Line(0.10, 0.76, 0.10, 0.14), Prim::Line(0.10, 0.14, 0.44, 0.60), Prim::Line(0.44, 0.60, 0.78, 0.14), Prim::Line(0.78, 0.14, 0.78, 0.76)] },
    // 0x4E 'N'
    GlyphDef { advance: 9.0, prims: &[Prim::Line(0.10, 0.76, 0.10, 0.14), Prim::Line(0.10, 0.14, 0.62, 0.76), Prim::Line(0.62, 0.76, 0.62, 0.14)] },
    // 0x4F 'O'
    GlyphDef { advance: 9.5, prims: &[Prim::Arc(0.34, 0.38, 0.24, 180.0, 360.0), Prim::Arc(0.34, 0.52, 0.24, 0.0, 180.0), Prim::Line(0.10, 0.38, 0.10, 0.52), Prim::Line(0.58, 0.38, 0.58, 0.52)] },
    // 0x50 'P'
    GlyphDef { advance: 8.5, prims: &[Prim::Line(0.10, 0.14, 0.10, 0.76), Prim::Line(0.10, 0.14, 0.40, 0.14), Prim::Line(0.10, 0.48, 0.40, 0.48), Prim::Arc(0.40, 0.31, 0.17, -90.0, 90.0)] },
    // 0x51 'Q'
    GlyphDef { advance: 9.5, prims: &[Prim::Arc(0.34, 0.38, 0.24, 180.0, 360.0), Prim::Arc(0.34, 0.52, 0.24, 0.0, 180.0), Prim::Line(0.10, 0.38, 0.10, 0.52), Prim::Line(0.58, 0.38, 0.58, 0.52), Prim::Line(0.38, 0.62, 0.62, 0.86)] },
    // 0x52 'R'
    GlyphDef { advance: 9.0, prims: &[Prim::Line(0.10, 0.14, 0.10, 0.76), Prim::Line(0.10, 0.14, 0.40, 0.14), Prim::Line(0.10, 0.46, 0.40, 0.46), Prim::Arc(0.40, 0.30, 0.16, -90.0, 90.0), Prim::Line(0.34, 0.46, 0.60, 0.76)] },
    // 0x53 'S'
    GlyphDef { advance: 8.0, prims: &[Prim::Arc(0.32, 0.30, 0.16, 175.0, 350.0), Prim::Line(0.17, 0.34, 0.47, 0.56), Prim::Arc(0.32, 0.60, 0.17, -10.0, 175.0)] },
    // 0x54 'T'
    GlyphDef { advance: 8.5, prims: &[Prim::Line(0.06, 0.14, 0.62, 0.14), Prim::Line(0.34, 0.14, 0.34, 0.76)] },
    // 0x55 'U'
    GlyphDef { advance: 9.0, prims: &[Prim::Line(0.10, 0.14, 0.10, 0.52), Prim::Line(0.60, 0.14, 0.60, 0.52), Prim::Arc(0.35, 0.52, 0.25, 0.0, 180.0)] },
    // 0x56 'V'
    GlyphDef { advance: 9.0, prims: &[Prim::Line(0.08, 0.14, 0.36, 0.76), Prim::Line(0.64, 0.14, 0.36, 0.76)] },
    // 0x57 'W'
    GlyphDef { advance: 12.0, prims: &[Prim::Line(0.06, 0.14, 0.24, 0.76), Prim::Line(0.24, 0.76, 0.44, 0.32), Prim::Line(0.44, 0.32, 0.64, 0.76), Prim::Line(0.64, 0.76, 0.82, 0.14)] },
    // 0x58 'X'
    GlyphDef { advance: 9.0, prims: &[Prim::Line(0.10, 0.14, 0.62, 0.76), Prim::Line(0.62, 0.14, 0.10, 0.76)] },
    // 0x59 'Y'
    GlyphDef { advance: 8.5, prims: &[Prim::Line(0.08, 0.14, 0.36, 0.48), Prim::Line(0.64, 0.14, 0.36, 0.48), Prim::Line(0.36, 0.48, 0.36, 0.76)] },
    // 0x5A 'Z'
    GlyphDef { advance: 8.5, prims: &[Prim::Line(0.10, 0.14, 0.58, 0.14), Prim::Line(0.58, 0.14, 0.10, 0.76), Prim::Line(0.10, 0.76, 0.58, 0.76)] },
    // 0x5B '['
    GlyphDef { advance: 4.5, prims: &[Prim::Line(0.32, 0.12, 0.10, 0.12), Prim::Line(0.10, 0.12, 0.10, 0.84), Prim::Line(0.10, 0.84, 0.32, 0.84)] },
    // 0x5C '\\'
    GlyphDef { advance: 5.5, prims: &[Prim::Line(0.08, 0.14, 0.38, 0.80)] },
    // 0x5D ']'
    GlyphDef { advance: 4.5, prims: &[Prim::Line(0.10, 0.12, 0.32, 0.12), Prim::Line(0.32, 0.12, 0.32, 0.84), Prim::Line(0.32, 0.84, 0.10, 0.84)] },
    // 0x5E '^'
    GlyphDef { advance: 7.5, prims: &[Prim::Line(0.10, 0.34, 0.32, 0.14), Prim::Line(0.32, 0.14, 0.54, 0.34)] },
    // 0x5F '_'
    GlyphDef { advance: 8.0, prims: &[Prim::Line(0.06, 0.86, 0.60, 0.86)] },
    // 0x60 '`'
    GlyphDef { advance: 4.5, prims: &[Prim::Line(0.10, 0.14, 0.24, 0.28)] },
    // 0x61 'a'
    GlyphDef { advance: 7.5, prims: &[Prim::Arc(0.28, 0.48, 0.16, 195.0, 360.0), Prim::Line(0.44, 0.48, 0.44, 0.76), Prim::Arc(0.27, 0.63, 0.14, 15.0, 345.0), Prim::Line(0.41, 0.59, 0.44, 0.59)] },
    // 0x62 'b'
    GlyphDef { advance: 7.5, prims: &[Prim::Line(0.10, 0.14, 0.10, 0.76), Prim::Arc(0.30, 0.56, 0.20, 0.0, 360.0)] },
    // 0x63 'c'
    GlyphDef { advance: 7.0, prims: &[Prim::Arc(0.30, 0.56, 0.20, 38.0, 322.0)] },
    // 0x64 'd'
    GlyphDef { advance: 7.5, prims: &[Prim::Line(0.50, 0.14, 0.50, 0.76), Prim::Arc(0.30, 0.56, 0.20, 0.0, 360.0)] },
    // 0x65 'e'
    GlyphDef { advance: 7.5, prims: &[Prim::Arc(0.30, 0.56, 0.20, 28.0, 360.0), Prim::Line(0.10, 0.56, 0.50, 0.56)] },
    // 0x66 'f'
    GlyphDef { advance: 5.0, prims: &[Prim::Line(0.22, 0.28, 0.22, 0.76), Prim::Arc(0.36, 0.28, 0.14, 180.0, 300.0), Prim::Line(0.08, 0.38, 0.38, 0.38)] },
    // 0x67 'g' (descender)
    GlyphDef { advance: 7.5, prims: &[Prim::Arc(0.30, 0.56, 0.20, 0.0, 360.0), Prim::Line(0.50, 0.36, 0.50, 0.76), Prim::Arc(0.30, 0.76, 0.20, 0.0, 160.0)] },
    // 0x68 'h'
    GlyphDef { advance: 7.5, prims: &[Prim::Line(0.10, 0.14, 0.10, 0.76), Prim::Arc(0.29, 0.55, 0.19, 180.0, 360.0), Prim::Line(0.48, 0.55, 0.48, 0.76)] },
    // 0x69 'i'
    GlyphDef { advance: 3.8, prims: &[Prim::Line(0.14, 0.36, 0.14, 0.76), Prim::Line(0.14, 0.18, 0.14, 0.22)] },
    // 0x6A 'j' (descender)
    GlyphDef { advance: 4.5, prims: &[Prim::Line(0.26, 0.36, 0.26, 0.78), Prim::Arc(0.14, 0.78, 0.12, 0.0, 145.0), Prim::Line(0.26, 0.18, 0.26, 0.22)] },
    // 0x6B 'k'
    GlyphDef { advance: 7.2, prims: &[Prim::Line(0.10, 0.14, 0.10, 0.76), Prim::Line(0.48, 0.36, 0.10, 0.58), Prim::Line(0.24, 0.50, 0.50, 0.76)] },
    // 0x6C 'l'
    GlyphDef { advance: 3.8, prims: &[Prim::Line(0.14, 0.14, 0.14, 0.76)] },
    // 0x6D 'm'
    GlyphDef { advance: 11.2, prims: &[Prim::Line(0.10, 0.36, 0.10, 0.76), Prim::Arc(0.26, 0.52, 0.16, 180.0, 360.0), Prim::Line(0.42, 0.52, 0.42, 0.76), Prim::Arc(0.58, 0.52, 0.16, 180.0, 360.0), Prim::Line(0.74, 0.52, 0.74, 0.76)] },
    // 0x6E 'n'
    GlyphDef { advance: 7.5, prims: &[Prim::Line(0.10, 0.36, 0.10, 0.76), Prim::Arc(0.29, 0.55, 0.19, 180.0, 360.0), Prim::Line(0.48, 0.55, 0.48, 0.76)] },
    // 0x6F 'o'
    GlyphDef { advance: 7.5, prims: &[Prim::Arc(0.30, 0.56, 0.20, 0.0, 360.0)] },
    // 0x70 'p' (descender)
    GlyphDef { advance: 7.5, prims: &[Prim::Line(0.10, 0.36, 0.10, 0.94), Prim::Arc(0.30, 0.56, 0.20, 0.0, 360.0)] },
    // 0x71 'q' (descender)
    GlyphDef { advance: 7.5, prims: &[Prim::Line(0.50, 0.36, 0.50, 0.94), Prim::Arc(0.30, 0.56, 0.20, 0.0, 360.0)] },
    // 0x72 'r'
    GlyphDef { advance: 5.5, prims: &[Prim::Line(0.10, 0.36, 0.10, 0.76), Prim::Arc(0.28, 0.54, 0.18, 180.0, 315.0)] },
    // 0x73 's'
    GlyphDef { advance: 6.8, prims: &[Prim::Arc(0.28, 0.46, 0.12, 175.0, 350.0), Prim::Line(0.17, 0.50, 0.39, 0.62), Prim::Arc(0.28, 0.66, 0.12, -10.0, 175.0)] },
    // 0x74 't'
    GlyphDef { advance: 5.2, prims: &[Prim::Line(0.22, 0.20, 0.22, 0.66), Prim::Line(0.08, 0.36, 0.38, 0.36), Prim::Arc(0.32, 0.66, 0.10, 90.0, 180.0)] },
    // 0x75 'u'
    GlyphDef { advance: 7.5, prims: &[Prim::Line(0.10, 0.36, 0.10, 0.57), Prim::Arc(0.29, 0.57, 0.19, 0.0, 180.0), Prim::Line(0.48, 0.36, 0.48, 0.76)] },
    // 0x76 'v'
    GlyphDef { advance: 7.2, prims: &[Prim::Line(0.08, 0.36, 0.30, 0.76), Prim::Line(0.52, 0.36, 0.30, 0.76)] },
    // 0x77 'w'
    GlyphDef { advance: 10.5, prims: &[Prim::Line(0.06, 0.36, 0.22, 0.76), Prim::Line(0.22, 0.76, 0.40, 0.46), Prim::Line(0.40, 0.46, 0.58, 0.76), Prim::Line(0.58, 0.76, 0.74, 0.36)] },
    // 0x78 'x'
    GlyphDef { advance: 7.0, prims: &[Prim::Line(0.08, 0.36, 0.48, 0.76), Prim::Line(0.48, 0.36, 0.08, 0.76)] },
    // 0x79 'y' (descender)
    GlyphDef { advance: 7.2, prims: &[Prim::Line(0.08, 0.36, 0.30, 0.74), Prim::Line(0.52, 0.36, 0.22, 0.94)] },
    // 0x7A 'z'
    GlyphDef { advance: 7.0, prims: &[Prim::Line(0.08, 0.36, 0.48, 0.36), Prim::Line(0.48, 0.36, 0.08, 0.76), Prim::Line(0.08, 0.76, 0.48, 0.76)] },
    // 0x7B '{'
    GlyphDef { advance: 5.0, prims: &[Prim::Line(0.26, 0.14, 0.26, 0.42), Prim::Line(0.26, 0.54, 0.26, 0.82), Prim::Line(0.26, 0.42, 0.10, 0.48), Prim::Line(0.10, 0.48, 0.26, 0.54)] },
    // 0x7C '|'
    GlyphDef { advance: 4.0, prims: &[Prim::Line(0.14, 0.10, 0.14, 0.88)] },
    // 0x7D '}'
    GlyphDef { advance: 5.0, prims: &[Prim::Line(0.10, 0.14, 0.10, 0.42), Prim::Line(0.10, 0.54, 0.10, 0.82), Prim::Line(0.10, 0.42, 0.26, 0.48), Prim::Line(0.26, 0.48, 0.10, 0.54)] },
    // 0x7E '~'
    GlyphDef { advance: 8.0, prims: &[Prim::Arc(0.22, 0.52, 0.14, 190.0, 350.0), Prim::Arc(0.50, 0.44, 0.14, 10.0, 170.0)] },
];

#[cfg(feature = "std")]
struct NativeFontAtlas {
    advances: [f32; 95],
    bitmaps: alloc::boxed::Box<[[u8; 24 * 36]]>,
}

#[cfg(feature = "std")]
fn candidate_system_fonts() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &[
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
        ]
    }
    #[cfg(target_os = "macos")]
    {
        &[
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    }
    #[cfg(target_os = "linux")]
    {
        &[
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
    {
        &[]
    }
}

#[cfg(feature = "std")]
#[allow(clippy::cast_precision_loss)]
fn load_native_font_atlas() -> Option<NativeFontAtlas> {
    let bytes = cached_system_font_bytes()?;
    let face = crate::parser::FontFace::parse(bytes).ok()?;
    let px_size = 24.0_f32;
    let units_per_em = f32::from(face.units_per_em()).max(1.0);
    let adv_scale = (px_size / units_per_em) * 0.5;
    let gw = usize::from(GLYPH_W);
    let gh = usize::from(GLYPH_H);
    let baseline_y = 26_i32;

    let mut advances = [GLYPH_ADVANCE; 95];
    let mut bitmaps = alloc::vec![[0_u8; 24 * 36]; 95].into_boxed_slice();

    for idx in 0_usize..95 {
        let code = u32::try_from(idx + 0x20).ok()?;
        let ch = char::from_u32(code)?;
        let gid = face.glyph_index(ch);
        let metrics = face.glyph_metrics(gid).unwrap_or_default();
        if let Some(adv_dst) = advances.get_mut(idx) {
            *adv_dst = (f32::from(metrics.advance_width) * adv_scale).max(2.0);
        }
        if ch == ' ' {
            continue;
        }
        let Ok(rast) = crate::rasterizer::rasterize_glyph(&face, gid, px_size, 1.0) else {
            continue;
        };
        if rast.width == 0 || rast.height == 0 {
            continue;
        }
        let origin_col = rast.bearing_x.max(0);
        let origin_row = baseline_y.saturating_sub(rast.bearing_y);
        let rw = usize::try_from(rast.width).unwrap_or(0);
        let rh = usize::try_from(rast.height).unwrap_or(0);
        let Some(dst_buf) = bitmaps.get_mut(idx) else {
            continue;
        };
        for sy in 0..rh {
            let ty = origin_row + i32::try_from(sy).unwrap_or(0);
            if ty < 0 || ty >= i32::from(GLYPH_H) {
                continue;
            }
            let Ok(uy) = usize::try_from(ty) else {
                continue;
            };
            for sx in 0..rw {
                let tx = origin_col + i32::try_from(sx).unwrap_or(0);
                if tx < 0 || tx >= i32::from(GLYPH_W) {
                    continue;
                }
                let Ok(ux) = usize::try_from(tx) else {
                    continue;
                };
                if let Some(&cov) = rast.coverage.get(sy * rw + sx)
                    && let Some(cell) = dst_buf.get_mut(uy * gw + ux)
                {
                    *cell = cov;
                }
            }
        }
    }
    let _ = gh;
    Some(NativeFontAtlas { advances, bitmaps })
}

#[cfg(feature = "std")]
fn native_font_atlas() -> Option<&'static NativeFontAtlas> {
    static CACHE: std::sync::OnceLock<Option<NativeFontAtlas>> = std::sync::OnceLock::new();
    CACHE.get_or_init(load_native_font_atlas).as_ref()
}

/// Returns the glyph table index for an ASCII character, falling back to `'?'`.
#[inline]
const fn glyph_index(ch: char) -> usize {
    let code = ch as u32;
    if code >= 0x20 && code <= 0x7E {
        (code - 0x20) as usize
    } else {
        (b'?' - 0x20) as usize
    }
}

/// Returns the proportional horizontal advance for `ch` at `scale = 1.0`.
#[must_use]
pub fn char_advance(ch: char) -> f32 {
    let idx = glyph_index(ch);
    #[cfg(feature = "std")]
    if let Some(native) = native_font_atlas()
        && let Some(&adv) = native.advances.get(idx)
    {
        return adv;
    }
    GLYPHS.get(idx).map_or(GLYPH_ADVANCE, |g| g.advance)
}

/// Returns the `(atlas_x, atlas_y)` top-left cell origin for an ASCII character.
#[must_use]
pub const fn glyph_atlas_xy(ch: char) -> (u16, u16) {
    let idx = glyph_index(ch);
    #[allow(clippy::cast_possible_truncation)]
    let col = (idx % ATLAS_GRID_COLS) as u16;
    #[allow(clippy::cast_possible_truncation)]
    let row = (idx / ATLAS_GRID_COLS) as u16;
    (col * ATLAS_CELL_SIZE, row * ATLAS_CELL_SIZE)
}

/// Pure-`core` gamma contrast boost (`≈ alpha^0.78`) so thin stems remain
/// crisp and legible at small caption scales.
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn boost_alpha_gamma(cov: u8) -> u8 {
    if cov == 0 || cov == 255 {
        return cov;
    }
    let a = f32::from(cov) / 255.0;
    let s1 = sqrt_f32(a);
    let s2 = sqrt_f32(s1);
    let boosted = (a * 0.12 + (s1 * s2) * 0.88).clamp(0.0, 1.0);
    (boosted * 255.0 + 0.5) as u8
}

/// Returns the proportional horizontal advance for `ch` inside `band`.
#[must_use]
pub fn band_char_advance(band: crate::atlas::SizeBand, ch: char) -> f32 {
    let base = char_advance(ch);
    base * (band.px_size() / 12.0)
}

/// Standard Latin diagonal/overhang kerning pairs in em units for `#![no_std]`
/// targets or system fonts without a legacy Format 0 `kern` table.
#[inline]
const fn fallback_kern_em(left: char, right: char) -> f32 {
    match (left, right) {
        ('A', 'V' | 'W' | 'Y' | 'T') | ('V' | 'W' | 'Y' | 'T', 'A') => -0.10,
        ('T' | 'V' | 'W' | 'Y', 'a' | 'e' | 'o' | 'r' | 'u' | 'c' | 's') => -0.09,
        ('L', 'T' | 'V' | 'W' | 'Y') | ('F' | 'P', 'A' | 'a' | 'e' | 'o' | '.' | ',') => -0.08,
        _ => 0.0,
    }
}

/// Returns the pair kerning advance delta in pixels for `(left, right)` inside `band`.
#[must_use]
pub fn band_kern_advance(band: crate::atlas::SizeBand, left: char, right: char) -> f32 {
    #[cfg(feature = "std")]
    if let Some(kern_px) = native_kern_px(band, left, right) {
        return kern_px;
    }
    fallback_kern_em(left, right) * band.px_size()
}

#[cfg(feature = "std")]
#[allow(clippy::cast_precision_loss)]
fn native_kern_px(band: crate::atlas::SizeBand, left: char, right: char) -> Option<f32> {
    use core::sync::atomic::{AtomicU32, Ordering};
    const TABLE_LEN: usize = 95 * 95;
    static KERN_CACHE: [AtomicU32; TABLE_LEN] = [const { AtomicU32::new(u32::MAX) }; TABLE_LEN];

    let l_code = left as u32;
    let r_code = right as u32;
    if !(0x20..=0x7E).contains(&l_code) || !(0x20..=0x7E).contains(&r_code) {
        return None;
    }
    let idx = ((l_code - 0x20) as usize) * 95 + ((r_code - 0x20) as usize);
    let slot = KERN_CACHE.get(idx)?;
    let cached = slot.load(Ordering::Relaxed);
    let base_12 = if cached == u32::MAX {
        let computed = if let Some(font_bytes) = cached_system_font_bytes()
            && let Ok(face) = crate::parser::FontFace::parse(font_bytes)
        {
            let has_kern = face.kern_advance(face.glyph_index('A'), face.glyph_index('V')) != 0;
            if has_kern {
                let delta = face.kern_advance(face.glyph_index(left), face.glyph_index(right));
                let upm = f32::from(face.units_per_em()).max(1.0);
                (f32::from(delta) / upm) * 12.0
            } else {
                fallback_kern_em(left, right) * 12.0
            }
        } else {
            fallback_kern_em(left, right) * 12.0
        };
        slot.store(computed.to_bits(), Ordering::Relaxed);
        computed
    } else {
        f32::from_bits(cached)
    };
    Some(base_12 * (band.px_size() / 12.0))
}

#[cfg(feature = "std")]
fn cached_system_font_bytes() -> Option<&'static [u8]> {
    static FONT_BYTES: std::sync::OnceLock<Option<alloc::vec::Vec<u8>>> =
        std::sync::OnceLock::new();
    FONT_BYTES
        .get_or_init(|| {
            for path in candidate_system_fonts() {
                if let Ok(bytes) = std::fs::read(path) {
                    return Some(bytes);
                }
            }
            None
        })
        .as_deref()
}

/// Maximum signed distance from a stroke centerline that can produce non-zero alpha.
const MAX_INK_DIST: f32 = STROKE_RADIUS + (0.5 / AA_SCALE) + 0.002;

/// Evaluates anti-aliased `R8` coverage for a normalized fallback glyph coordinate `(nx, ny)`
/// with bounding-box and circle-annulus early rejection.
#[inline]
fn eval_glyph_sdf(glyph: &GlyphDef, nx: f32, ny: f32) -> u8 {
    let mut min_dist = MAX_INK_DIST;
    for &prim in glyph.prims {
        let d = match prim {
            Prim::Line(x0, y0, x1, y1) => {
                if nx < x0.min(x1) - min_dist
                    || nx > x0.max(x1) + min_dist
                    || ny < y0.min(y1) - min_dist
                    || ny > y0.max(y1) + min_dist
                {
                    continue;
                }
                dist_segment(nx, ny, x0, y0, x1, y1)
            }
            Prim::Arc(cx, cy, r, s, e) => {
                let rx = nx - cx;
                let ry = ny - cy;
                if rx.abs() > r + min_dist || ry.abs() > r + min_dist {
                    continue;
                }
                let d_center = sqrt_f32(rx * rx + ry * ry);
                if (d_center - r).abs() >= min_dist {
                    continue;
                }
                dist_arc(nx, ny, cx, cy, r, s, e)
            }
        };
        if d < min_dist {
            min_dist = d;
        }
    }
    if min_dist >= MAX_INK_DIST {
        return 0;
    }
    let cov = (0.5 - (min_dist - STROKE_RADIUS) * AA_SCALE).clamp(0.0, 1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    boost_alpha_gamma((cov * 255.0 + 0.5) as u8)
}

/// Rasterizes the embedded `#![no_std]` analytical SDF fallback font into all three
/// [`crate::atlas::SizeBand`] regions using baseline-aligned metrics matching the native `.ttf` path.
fn fill_three_band_fallback(atlas: &mut [u8], atlas_dim: usize) {
    use crate::atlas::{SizeBand, band_cell_rect};

    for band in [SizeBand::Caption, SizeBand::Body, SizeBand::Title] {
        let baseline_y = i32::try_from(band.baseline_row()).unwrap_or(14);
        let em_w = band.px_size();
        let em_h = em_w * 1.05;
        let inv_em_w = 1.0 / em_w;
        let inv_em_h = 1.0 / em_h;
        #[allow(clippy::cast_precision_loss)]
        let base_y_f = baseline_y as f32;

        for code in 0x20_u8..=0x7E {
            let ch = code as char;
            let (bx, by, cw, ch_px) = band_cell_rect(band, ch);
            let cell_w = cw as usize;
            let cell_h = ch_px as usize;
            let cell_origin_x = bx as usize;
            let cell_origin_y = by as usize;
            for py in 0..cell_h {
                let row_start = (cell_origin_y + py)
                    .saturating_mul(atlas_dim)
                    .saturating_add(cell_origin_x);
                if let Some(row) = atlas.get_mut(row_start..row_start.saturating_add(cell_w)) {
                    row.fill(0);
                }
            }
            let Some(glyph) = GLYPHS.get(glyph_index(ch)) else {
                continue;
            };
            if glyph.prims.is_empty() {
                continue;
            }
            let max_nx = (glyph.advance / 12.0) + 0.10;
            for py in 0..cell_h {
                #[allow(clippy::cast_precision_loss)]
                let ny = 0.82 + (((py as f32) + 0.5) - base_y_f) * inv_em_h;
                if !(0.0..=1.04).contains(&ny) {
                    continue;
                }
                let row_start = (cell_origin_y + py)
                    .saturating_mul(atlas_dim)
                    .saturating_add(cell_origin_x);
                for px in 0..cell_w {
                    #[allow(clippy::cast_precision_loss)]
                    let nx = (((px as f32) + 0.5) - 1.0) * inv_em_w;
                    if !(-0.04..=max_nx).contains(&nx) {
                        continue;
                    }
                    let alpha = eval_glyph_sdf(glyph, nx, ny);
                    if alpha > 0
                        && let Some(cell) = atlas.get_mut(row_start.saturating_add(px))
                    {
                        *cell = alpha;
                    }
                }
            }
        }
    }
}

/// Populates all three dedicated [`crate::atlas::SizeBand`] regions (`Caption`,
/// `Body`, `Title`) of a `2048×2048` `R8` atlas using `band_cell_rect`.
#[allow(clippy::too_many_lines)]
fn fill_three_band_regions(atlas: &mut [u8], atlas_dim: usize) {
    #[cfg(feature = "std")]
    if let Some(bytes) = cached_system_font_bytes()
        && let Ok(face) = crate::parser::FontFace::parse(bytes)
    {
        use crate::atlas::{SizeBand, band_cell_rect};
        let bands = [SizeBand::Caption, SizeBand::Body, SizeBand::Title];
        for band in bands {
            let baseline_y = i32::try_from(band.baseline_row()).unwrap_or(14);
            let px_size = band.px_size();
            for (idx, code) in (0x20_u8..=0x7E).enumerate() {
                let ch = code as char;
                if ch == ' ' {
                    continue;
                }
                let _ = idx;
                let (bx, by, cw, ch_px) = band_cell_rect(band, ch);
                let gid = face.glyph_index(ch);
                let Ok(rast) = crate::rasterizer::rasterize_glyph(&face, gid, px_size, 1.0) else {
                    continue;
                };
                if rast.width == 0 || rast.height == 0 {
                    continue;
                }
                let origin_col = rast.bearing_x.max(0);
                let origin_row = baseline_y.saturating_sub(rast.bearing_y);
                let rw = usize::try_from(rast.width).unwrap_or(0);
                let rh = usize::try_from(rast.height).unwrap_or(0);
                let max_cols = i32::try_from(cw).unwrap_or(0);
                let max_rows = i32::try_from(ch_px).unwrap_or(0);
                for sy in 0..rh {
                    let ty = origin_row + i32::try_from(sy).unwrap_or(0);
                    if ty < 0 || ty >= max_rows {
                        continue;
                    }
                    let Ok(uy) = usize::try_from(ty) else {
                        continue;
                    };
                    for sx in 0..rw {
                        let tx = origin_col + i32::try_from(sx).unwrap_or(0);
                        if tx < 0 || tx >= max_cols {
                            continue;
                        }
                        let Ok(ux) = usize::try_from(tx) else {
                            continue;
                        };
                        if let Some(&cov) = rast.coverage.get(sy * rw + sx) {
                            let off = (by as usize + uy)
                                .saturating_mul(atlas_dim)
                                .saturating_add(bx as usize + ux);
                            if let Some(cell) = atlas.get_mut(off) {
                                *cell = boost_alpha_gamma(cov);
                            }
                        }
                    }
                }
            }
        }
        // Populate Microsoft Windows 11 Segoe Fluent Icons caption glyphs
        // (`E921` Minimize, `E922` Maximize, `E923` Restore, `E8BB` Close) at `y = 200..224`,
        // falling back to analytical vector icons on Linux/macOS/mobile/WASM.
        let mut icons_loaded = false;
        for icon_path in [
            "C:\\Windows\\Fonts\\SegoeIcons.ttf",
            "C:\\Windows\\Fonts\\segmdl2.ttf",
        ] {
            if let Ok(icon_bytes) = std::fs::read(icon_path)
                && let Ok(icon_face) = crate::parser::FontFace::parse(&icon_bytes)
            {
                let icons = ['\u{E921}', '\u{E922}', '\u{E923}', '\u{E8BB}'];
                for (i, ch) in icons.into_iter().enumerate() {
                    let gid = icon_face.glyph_index(ch);
                    let Ok(rast) = crate::rasterizer::rasterize_glyph(&icon_face, gid, 13.0, 1.0)
                    else {
                        continue;
                    };
                    let rw = usize::try_from(rast.width).unwrap_or(0);
                    let rh = usize::try_from(rast.height).unwrap_or(0);
                    if rw == 0 || rh == 0 {
                        continue;
                    }
                    let cell_x = i * 24;
                    let cell_y = 200_usize;
                    let pad_x = 24_usize.saturating_sub(rw) / 2;
                    let pad_y = 24_usize.saturating_sub(rh) / 2;
                    for sy in 0..rh.min(24) {
                        for sx in 0..rw.min(24) {
                            if let Some(&cov) = rast.coverage.get(sy * rw + sx) {
                                let off = (cell_y + pad_y + sy)
                                    .saturating_mul(atlas_dim)
                                    .saturating_add(cell_x + pad_x + sx);
                                if let Some(cell) = atlas.get_mut(off) {
                                    *cell = boost_alpha_gamma(cov);
                                }
                            }
                        }
                    }
                }
                icons_loaded = true;
                break;
            }
        }
        if !icons_loaded {
            fill_caption_icons_fallback(atlas, atlas_dim);
        }
        return;
    }

    fill_three_band_fallback(atlas, atlas_dim);
    fill_caption_icons_fallback(atlas, atlas_dim);
}

/// Cross-platform analytical SDF fallback for the 4 caption icons (`y = 200..224`)
/// on Linux, macOS, Android, WASM, and `#![no_std]` targets.
fn fill_caption_icons_fallback(atlas: &mut [u8], atlas_dim: usize) {
    let icon_defs: [GlyphDef; 4] = [
        // 0: Minimize
        GlyphDef {
            advance: 12.0,
            prims: &[Prim::Line(0.20, 0.50, 0.80, 0.50)],
        },
        // 1: Maximize
        GlyphDef {
            advance: 12.0,
            prims: &[
                Prim::Line(0.22, 0.22, 0.78, 0.22),
                Prim::Line(0.78, 0.22, 0.78, 0.78),
                Prim::Line(0.78, 0.78, 0.22, 0.78),
                Prim::Line(0.22, 0.78, 0.22, 0.22),
            ],
        },
        // 2: Restore
        GlyphDef {
            advance: 12.0,
            prims: &[
                Prim::Line(0.20, 0.34, 0.66, 0.34),
                Prim::Line(0.66, 0.34, 0.66, 0.80),
                Prim::Line(0.66, 0.80, 0.20, 0.80),
                Prim::Line(0.20, 0.80, 0.20, 0.34),
                Prim::Line(0.34, 0.20, 0.80, 0.20),
                Prim::Line(0.80, 0.20, 0.80, 0.66),
            ],
        },
        // 3: Close
        GlyphDef {
            advance: 12.0,
            prims: &[
                Prim::Line(0.22, 0.22, 0.78, 0.78),
                Prim::Line(0.78, 0.22, 0.22, 0.78),
            ],
        },
    ];
    for (i, def) in icon_defs.iter().enumerate() {
        let cell_x = i * 24;
        let cell_y = 200_usize;
        for py in 0..24_usize {
            #[allow(clippy::cast_precision_loss)]
            let ny = (py as f32 + 0.5) / 24.0;
            for px in 0..24_usize {
                #[allow(clippy::cast_precision_loss)]
                let nx = (px as f32 + 0.5) / 24.0;
                let alpha = eval_glyph_sdf(def, nx, ny);
                if alpha > 0
                    && let Some(cell) = atlas.get_mut((cell_y + py) * atlas_dim + cell_x + px)
                {
                    *cell = alpha;
                }
            }
        }
    }
}

/// Fills an `atlas_dim × atlas_dim` `R8` coverage buffer with all 95 printable
/// ASCII glyphs at `24×36` inside `48×48` cells and populates all three
/// [`crate::atlas::SizeBand`] regions (`Caption`, `Body`, `Title`).
pub fn fill_builtin_atlas_r8(atlas: &mut [u8], atlas_dim: usize) {
    let cell_dim = usize::from(ATLAS_CELL_SIZE);
    let gw = usize::from(GLYPH_W);
    let gh = usize::from(GLYPH_H);

    // Populate dedicated 3-band regions when buffer is large enough (`2048×2048`).
    if atlas_dim >= 2048 && atlas.len() >= atlas_dim.saturating_mul(atlas_dim) {
        fill_three_band_regions(atlas, atlas_dim);
        return;
    }

    #[cfg(feature = "std")]
    if let Some(native) = native_font_atlas() {
        for (idx, bmp) in native.bitmaps.iter().enumerate() {
            let base_x = (idx % ATLAS_GRID_COLS) * cell_dim;
            let base_y = (idx / ATLAS_GRID_COLS) * cell_dim;
            for py in 0..gh {
                for px in 0..gw {
                    if let Some(&cov) = bmp.get(py * gw + px) {
                        let off = (base_y + py)
                            .saturating_mul(atlas_dim)
                            .saturating_add(base_x + px);
                        if let Some(cell) = atlas.get_mut(off) {
                            *cell = boost_alpha_gamma(cov);
                        }
                    }
                }
            }
        }
        return;
    }

    #[allow(clippy::cast_precision_loss)]
    let inv_w = 1.0 / (gw as f32);
    #[allow(clippy::cast_precision_loss)]
    let inv_h = 1.0 / (gh as f32);

    for (idx, glyph) in GLYPHS.iter().enumerate() {
        if glyph.prims.is_empty() {
            continue;
        }
        let base_x = (idx % ATLAS_GRID_COLS) * cell_dim;
        let base_y = (idx / ATLAS_GRID_COLS) * cell_dim;
        for py in 0..gh {
            #[allow(clippy::cast_precision_loss)]
            let ny = ((py as f32) + 0.5) * inv_h;
            for px in 0..gw {
                #[allow(clippy::cast_precision_loss)]
                let nx = ((px as f32) + 0.5) * inv_w;
                let alpha = eval_glyph_sdf(glyph, nx, ny);
                let off = (base_y + py)
                    .saturating_mul(atlas_dim)
                    .saturating_add(base_x + px);
                if let Some(cell) = atlas.get_mut(off) {
                    *cell = alpha;
                }
            }
        }
    }
}

/// Emits a single centered `24×24` Windows 11 Segoe Fluent Icons caption glyph
/// (`0` = Minimize, `1` = Maximize, `2` = Restore, `3` = Close) from the built-in atlas.
pub fn emit_caption_icon_glyph(
    icon: u8,
    center_x: f32,
    center_y: f32,
    color_rgba8: u32,
    out: &mut Vec<GlyphInstance>,
) {
    if icon > 3 || !center_x.is_finite() || !center_y.is_finite() {
        return;
    }
    let cell_x = u16::from(icon) * 24;
    let cell_y = 200_u16;
    out.push(GlyphInstance {
        pos_xy: [round_f32(center_x - 12.0), round_f32(center_y - 11.0)],
        size_wh_packed: GlyphInstance::pack_u16_pair(24, 28),
        atlas_xy_packed: GlyphInstance::pack_u16_pair(cell_x, cell_y),
        color_rgba8,
        clip_and_depth: GlyphInstance::pack_band_tag(GlyphInstance::BAND_TAG_CAPTION),
    });
}

#[inline]
const fn band_tag_for(band: crate::atlas::SizeBand) -> u32 {
    match band {
        crate::atlas::SizeBand::Caption => GlyphInstance::BAND_TAG_CAPTION,
        crate::atlas::SizeBand::Body => GlyphInstance::BAND_TAG_BODY,
        crate::atlas::SizeBand::Title => GlyphInstance::BAND_TAG_TITLE,
    }
}

/// Returns `1.0` for standard UI scales so glyphs sample their native `12 px`,
/// `15 px`, or `22 px` atlas cell 1:1 without bilinear downsampling blur.
#[inline]
fn band_scale_ratio(scale: f32) -> f32 {
    if scale < 0.65 {
        (scale / 0.80).max(0.25)
    } else if scale > 1.65 {
        scale / (22.0 / 15.0)
    } else {
        1.0
    }
}

/// Returns the top-left `y` coordinate that optically centers single-line text at `scale`
/// inside a vertical container spanning `[container_y, container_y + container_h]`.
#[must_use]
pub fn center_text_y(container_y: f32, container_h: f32, scale: f32) -> f32 {
    if !container_y.is_finite() || !container_h.is_finite() || !scale.is_finite() {
        return 0.0;
    }
    let band = crate::atlas::SizeBand::from_scale(scale);
    let ratio = band_scale_ratio(scale);
    round_f32(container_y + container_h * 0.5 - band.cap_center_offset() * ratio)
}

/// Measures the proportional horizontal advance width of `text` in pixels at `scale`,
/// selecting the matching [`crate::atlas::SizeBand`] and applying pair kerning.
/// For multi-line strings separated by `'\n'`, returns the widest line.
#[must_use]
pub fn measure_text_width(text: &str, scale: f32) -> f32 {
    if text.is_empty() || !scale.is_finite() {
        return 0.0;
    }
    let band = crate::atlas::SizeBand::from_scale(scale);
    let ratio = band_scale_ratio(scale);
    let mut max_w = 0.0_f32;
    let mut pen_x = 0.0_f32;
    let mut prev_ch: Option<char> = None;
    for ch in text.chars() {
        if ch == '\n' {
            max_w = max_w.max(pen_x);
            pen_x = 0.0;
            prev_ch = None;
            continue;
        }
        if ch == '\r' {
            continue;
        }
        if ch == '\t' {
            pen_x += (band_char_advance(band, ' ') * 2.0 * ratio).max(1.0);
            prev_ch = None;
            continue;
        }
        if ch.is_control() {
            continue;
        }
        if let Some(prev) = prev_ch {
            pen_x += band_kern_advance(band, prev, ch) * ratio;
        }
        pen_x += (band_char_advance(band, ch) * ratio).max(1.0);
        prev_ch = Some(ch);
    }
    max_w.max(pen_x).max(0.0)
}

/// Emits 24-byte pixel-snapped [`GlyphInstance`] quads for `text` starting at `(x, y)`,
/// selecting the matching [`crate::atlas::SizeBand`] cell 1:1 and applying pair kerning.
/// Handles multi-line `'\n'`/`"\r\n"`, tabs `'\t'`, spaces, non-ASCII fallback (`'?'`),
/// negative coordinates, and non-finite inputs safely.
pub fn emit_text_glyphs(
    text: &str,
    x: f32,
    y: f32,
    scale: f32,
    color_rgba8: u32,
    out: &mut Vec<GlyphInstance>,
) {
    if text.is_empty() || !x.is_finite() || !y.is_finite() || !scale.is_finite() {
        return;
    }
    let band = crate::atlas::SizeBand::from_scale(scale);
    let ratio = band_scale_ratio(scale);
    let tag = GlyphInstance::pack_band_tag(band_tag_for(band));
    let start_x = round_f32(x);
    let mut pen_x = start_x;
    let mut line_y = round_f32(y);
    let line_step = round_f32(band.line_height() * ratio).max(1.0);
    let mut prev_ch: Option<char> = None;
    for ch in text.chars() {
        if ch == '\n' {
            pen_x = start_x;
            line_y += line_step;
            prev_ch = None;
            continue;
        }
        if ch == '\r' {
            continue;
        }
        if ch == '\t' {
            pen_x += (band_char_advance(band, ' ') * 2.0 * ratio).max(1.0);
            prev_ch = None;
            continue;
        }
        if ch.is_control() {
            continue;
        }
        if let Some(prev) = prev_ch {
            pen_x += band_kern_advance(band, prev, ch) * ratio;
        }
        if ch != ' ' {
            let (cell_x, cell_y, cell_w, cell_h) = crate::atlas::band_cell_rect(band, ch);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let (quad_w, quad_h) = if (ratio - 1.0).abs() <= f32::EPSILON {
                (cell_w as u16, cell_h as u16)
            } else {
                #[allow(clippy::cast_precision_loss)]
                let qw = round_f32((cell_w as f32) * ratio).clamp(1.0, f32::from(u16::MAX)) as u16;
                #[allow(clippy::cast_precision_loss)]
                let qh = round_f32((cell_h as f32) * ratio).clamp(1.0, f32::from(u16::MAX)) as u16;
                (qw, qh)
            };
            #[allow(clippy::cast_possible_truncation)]
            out.push(GlyphInstance {
                pos_xy: [round_f32(pen_x), line_y],
                size_wh_packed: GlyphInstance::pack_u16_pair(quad_w, quad_h),
                atlas_xy_packed: GlyphInstance::pack_u16_pair(cell_x as u16, cell_y as u16),
                color_rgba8,
                clip_and_depth: tag,
            });
        }
        pen_x += (band_char_advance(band, ch) * ratio).max(1.0);
        prev_ch = Some(ch);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::{
        ATLAS_CELL_SIZE, emit_text_glyphs, fill_builtin_atlas_r8, glyph_atlas_xy,
        measure_text_width,
    };
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn builtin_atlas_populates_nonzero_coverage_and_emits_glyphs() {
        if !cfg!(miri) {
            let dim = 2048_usize;
            let mut atlas = vec![0_u8; dim * dim];
            fill_builtin_atlas_r8(&mut atlas, dim);
            assert!(atlas.contains(&255));
        }
        let (ax, ay) = glyph_atlas_xy('A');
        assert_eq!(ax % ATLAS_CELL_SIZE, 0);
        assert_eq!(ay % ATLAS_CELL_SIZE, 0);
        assert!(measure_text_width("iii", 1.0) < measure_text_width("MMM", 1.0));

        let mut glyphs = Vec::new();
        emit_text_glyphs("Hello UI", 10.0, 20.0, 1.0, 0xFFFF_FFFF, &mut glyphs);
        assert_eq!(glyphs.len(), 7);
    }

    #[test]
    fn fill_builtin_atlas_populates_all_three_size_bands() {
        use crate::atlas::{SizeBand, band_cell_rect};
        if cfg!(miri) {
            return;
        }
        let dim = 2048_usize;
        let mut atlas = vec![0_u8; dim * dim];
        fill_builtin_atlas_r8(&mut atlas, dim);
        for band in [SizeBand::Caption, SizeBand::Body, SizeBand::Title] {
            for ch in ['A', 'B', 'D', 'F'] {
                let (bx, by, cw, ch_px) = band_cell_rect(band, ch);
                let mut nonzero = 0_usize;
                for py in 0..(ch_px as usize) {
                    for px in 0..(cw as usize) {
                        let off = (by as usize + py) * dim + (bx as usize + px);
                        if atlas.get(off).copied().unwrap_or(0) > 0 {
                            nonzero += 1;
                        }
                    }
                }
                assert!(nonzero > 0, "band {band:?} had no coverage for '{ch}'");
            }
        }
    }

    #[test]
    fn emit_text_glyphs_selects_distinct_size_bands_and_matches_uv_cells() {
        use crate::atlas::{BUILTIN_ATLAS_DIM, SizeBand, band_cell_rect};
        #[allow(clippy::cast_precision_loss)]
        let dim = BUILTIN_ATLAS_DIM as f32;
        let cases = [
            (0.8_f32, SizeBand::Caption, [24.0_f32, 28.0]),
            (1.0_f32, SizeBand::Body, [32.0_f32, 36.0]),
            (1.35_f32, SizeBand::Title, [44.0_f32, 48.0]),
        ];
        let mut prev_y_range = (u32::MAX, u32::MAX);
        for (scale, band, expected_size) in cases {
            let mut glyphs = Vec::new();
            emit_text_glyphs("A", 12.0, 24.0, scale, 0xFFFF_FFFF, &mut glyphs);
            assert_eq!(glyphs.len(), 1);
            let g = glyphs.first().copied().unwrap();
            assert_eq!(g.size_xy(), expected_size);
            let (cx, cy, cw, ch) = band_cell_rect(band, 'A');
            assert_eq!(
                g.atlas_xy(),
                (u16::try_from(cx).unwrap(), u16::try_from(cy).unwrap())
            );
            #[allow(clippy::cast_precision_loss)]
            let (fx, fy, fw, fh) = (cx as f32, cy as f32, (cx + cw) as f32, (cy + ch) as f32);
            assert_eq!(g.uv_min(dim), [fx / dim, fy / dim]);
            assert_eq!(g.uv_max(dim), [fw / dim, fh / dim]);
            assert_ne!(band.band_y_range(), prev_y_range);
            prev_y_range = band.band_y_range();
        }
    }

    #[test]
    fn emit_text_glyphs_applies_pair_kerning_and_matches_measure_text_width() {
        use super::{band_kern_advance, round_f32};
        use crate::atlas::SizeBand;
        for (scale, band) in [
            (0.8_f32, SizeBand::Caption),
            (1.0_f32, SizeBand::Body),
            (1.35_f32, SizeBand::Title),
        ] {
            assert!(
                band_kern_advance(band, 'A', 'V') < 0.0,
                "expected negative AV kerning in {band:?}"
            );
            assert!(
                measure_text_width("AV", scale) < measure_text_width("AA", scale),
                "expected AV narrower than AA at scale {scale}"
            );
            let mut av = Vec::new();
            let mut aa = Vec::new();
            emit_text_glyphs("AV", 10.0, 20.0, scale, 0xFFFF_FFFF, &mut av);
            emit_text_glyphs("AA", 10.0, 20.0, scale, 0xFFFF_FFFF, &mut aa);
            assert_eq!(av.len(), 2);
            assert_eq!(aa.len(), 2);
            let kerned_v = av.get(1).copied().unwrap();
            let plain_a = aa.get(1).copied().unwrap();
            assert!(
                kerned_v.pos_xy[0] < plain_a.pos_xy[0],
                "expected AV second glyph left of AA at scale {scale}"
            );

            let mut hello = Vec::new();
            emit_text_glyphs("Hello UI", 10.0, 20.0, scale, 0xFFFF_FFFF, &mut hello);
            assert_eq!(hello.len(), 7);
            let expected_u_x = round_f32(10.0 + measure_text_width("Hello ", scale));
            assert_eq!(hello.get(5).copied().unwrap().pos_xy[0], expected_u_x);
        }
    }

    #[test]
    fn ascender_and_descender_bounds_have_zero_cell_clipping() {
        use crate::atlas::{SizeBand, band_cell_rect};
        let dim = 2048_usize;
        let mut atlas = vec![0_u8; dim * dim];
        fill_builtin_atlas_r8(&mut atlas, dim);

        let verify_atlas = |buf: &[u8], label: &str| {
            assert!(buf.contains(&255), "{label} atlas missing full coverage");
            for band in [SizeBand::Caption, SizeBand::Body, SizeBand::Title] {
                for ch in ['A', 'B', 'D', 'F'] {
                    let (bx, by, cw, ch_px) = band_cell_rect(band, ch);
                    let mut nonzero = 0_usize;
                    for py in 0..(ch_px as usize) {
                        for px in 0..(cw as usize) {
                            let off = (by as usize + py) * dim + (bx as usize + px);
                            if buf.get(off).copied().unwrap_or(0) > 0 {
                                nonzero += 1;
                            }
                        }
                    }
                    assert!(
                        nonzero > 0,
                        "{label} band {band:?} had no coverage for '{ch}'"
                    );
                }
                let baseline = band.baseline_row() as usize;
                for ch in ['H', 'p', 'g', 'y', 'Q'] {
                    let (bx, by, cw, ch_px) = band_cell_rect(band, ch);
                    let mut above = 0_usize;
                    let mut below = 0_usize;
                    for py in 0..(ch_px as usize) {
                        for px in 0..(cw as usize) {
                            let cov = buf
                                .get((by as usize + py) * dim + (bx as usize + px))
                                .copied()
                                .unwrap_or(0);
                            if cov > 0 {
                                assert_ne!(py, 0, "{label} {band:?} '{ch}' clipped top row");
                                assert_ne!(
                                    py,
                                    (ch_px as usize) - 1,
                                    "{label} {band:?} '{ch}' clipped bottom row"
                                );
                                assert_ne!(
                                    px,
                                    (cw as usize) - 1,
                                    "{label} {band:?} '{ch}' clipped right column"
                                );
                                if py < baseline {
                                    above += 1;
                                } else {
                                    below += 1;
                                }
                            }
                        }
                    }
                    assert!(above > 0, "{label} {band:?} '{ch}' missing ascender ink");
                    if ch == 'H' {
                        assert_eq!(below, 0, "{label} {band:?} 'H' dipped below baseline");
                    } else {
                        assert!(below > 0, "{label} {band:?} '{ch}' missing descender ink");
                    }
                }
            }
        };

        verify_atlas(&atlas, "active");

        #[cfg(feature = "std")]
        {
            super::fill_three_band_fallback(&mut atlas, dim);
            verify_atlas(&atlas, "fallback");
        }
    }

    #[test]
    fn empty_whitespace_multiline_non_ascii_and_negative_coords() {
        let mut out = Vec::new();
        emit_text_glyphs("", 10.0, 20.0, 1.0, 0xFFFF_FFFF, &mut out);
        assert_eq!(out.len(), 0);
        assert_eq!(measure_text_width("", 1.0), 0.0);

        emit_text_glyphs("   ", 10.0, 20.0, 1.0, 0xFFFF_FFFF, &mut out);
        assert_eq!(out.len(), 0);
        assert!(measure_text_width("   ", 1.0) > 0.0);

        emit_text_glyphs(" \t ", 10.0, 20.0, 1.0, 0xFFFF_FFFF, &mut out);
        assert_eq!(out.len(), 0);
        assert!(measure_text_width(" \t ", 1.0) > measure_text_width("  ", 1.0));

        emit_text_glyphs("Hi\nUI", 10.0, 20.0, 1.0, 0xFFFF_FFFF, &mut out);
        assert_eq!(out.len(), 4);
        assert_eq!(out.get(2).copied().unwrap().pos_xy[0], 10.0);
        assert!(out.get(2).copied().unwrap().pos_xy[1] > out.first().copied().unwrap().pos_xy[1]);

        let mut crlf = Vec::new();
        emit_text_glyphs("Hi\r\nUI", 10.0, 20.0, 1.0, 0xFFFF_FFFF, &mut crlf);
        assert_eq!(out, crlf);
        assert_eq!(
            measure_text_width("Hi\r\nUI", 1.0),
            measure_text_width("Hi\nUI", 1.0)
        );

        let mut unicode = Vec::new();
        emit_text_glyphs("Café Ω 🚀", 0.0, 0.0, 1.0, 0xFFFF_FFFF, &mut unicode);
        assert_eq!(unicode.len(), 6);
        assert!(measure_text_width("Café Ω 🚀", 1.0) > 0.0);

        let mut neg = Vec::new();
        emit_text_glyphs("AB", -42.4, -18.7, 1.0, 0xFFFF_FFFF, &mut neg);
        assert_eq!(neg.len(), 2);
        assert_eq!(neg.first().copied().unwrap().pos_xy, [-42.0, -19.0]);

        let mut nan = Vec::new();
        emit_text_glyphs("AB", f32::NAN, 10.0, 1.0, 0xFFFF_FFFF, &mut nan);
        assert_eq!(nan.len(), 0);
        assert_eq!(measure_text_width("AB", f32::NAN), 0.0);
    }

    #[test]
    fn pair_kerning_symmetry_asymmetry_and_size_band_thresholds() {
        use super::band_kern_advance;
        use crate::atlas::SizeBand;
        assert_eq!(SizeBand::from_scale(0.8), SizeBand::Caption);
        assert_eq!(SizeBand::from_scale(0.9), SizeBand::Caption);
        assert_eq!(SizeBand::from_scale(0.9001), SizeBand::Body);
        assert_eq!(SizeBand::from_scale(1.0), SizeBand::Body);
        assert_eq!(SizeBand::from_scale(1.15), SizeBand::Body);
        assert_eq!(SizeBand::from_scale(1.1501), SizeBand::Title);
        assert_eq!(SizeBand::from_scale(1.35), SizeBand::Title);

        for band in [SizeBand::Caption, SizeBand::Body, SizeBand::Title] {
            let av = band_kern_advance(band, 'A', 'V');
            let va = band_kern_advance(band, 'V', 'A');
            assert!(av < 0.0 && va < 0.0);
            assert!((av - va).abs() < 1e-3);

            assert!(band_kern_advance(band, 'L', 'T') < 0.0);
            assert_eq!(band_kern_advance(band, 'T', 'L'), 0.0);
            assert!(band_kern_advance(band, 'T', 'o') < 0.0);
            assert_eq!(band_kern_advance(band, 'o', 'T'), 0.0);
            assert!(band_kern_advance(band, 'P', '.') < 0.0);
            assert_eq!(band_kern_advance(band, '.', 'P'), 0.0);
        }
    }
}