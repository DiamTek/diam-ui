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

//! Analytical scanline coverage rasterizer producing anti-aliased `R8` glyph bitmaps.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use diam_ui_core::error::DiamUiError;

use crate::parser::{FontFace, GlyphOutline};

/// Anti-aliased single-channel `R8` coverage bitmap for one rasterized glyph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RasterizedGlyph {
    /// Width of the bitmap in physical pixels.
    pub width: u32,
    /// Height of the bitmap in physical pixels.
    pub height: u32,
    /// Horizontal offset from the pen origin to the bitmap left edge in pixels.
    pub bearing_x: i32,
    /// Vertical offset from the baseline to the bitmap top edge in pixels.
    pub bearing_y: i32,
    /// Coverage samples in `[0, 255]`, row-major top-to-bottom.
    pub coverage: Vec<u8>,
}

#[derive(Clone, Copy)]
struct Edge {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
}

fn flatten_outline(outline: &GlyphOutline, scale: f32) -> Vec<Edge> {
    let mut edges = Vec::new();
    let mut start = 0_usize;
    for &end in &outline.contour_ends {
        if end < start || end >= outline.points.len() {
            break;
        }
        let Some(slice) = outline.points.get(start..=end) else {
            break;
        };
        let n = slice.len();
        if n >= 2 {
            for i in 0..n {
                let Some(p0) = slice.get(i) else { continue };
                let Some(p1) = slice.get((i + 1) % n) else {
                    continue;
                };
                if p0.on_curve && p1.on_curve {
                    edges.push(Edge {
                        x0: f32::from(p0.x) * scale,
                        y0: f32::from(p0.y) * scale,
                        x1: f32::from(p1.x) * scale,
                        y1: f32::from(p1.y) * scale,
                    });
                } else if !p1.on_curve {
                    let Some(p2) = slice.get((i + 2) % n) else {
                        continue;
                    };
                    let x0 = f32::from(p0.x) * scale;
                    let y0 = f32::from(p0.y) * scale;
                    let cx = f32::from(p1.x) * scale;
                    let cy = f32::from(p1.y) * scale;
                    let x2 = f32::from(p2.x) * scale;
                    let y2 = f32::from(p2.y) * scale;
                    let steps = 8_u32;
                    let mut prev_x = x0;
                    let mut prev_y = y0;
                    for s in 1..=steps {
                        #[allow(clippy::cast_precision_loss)]
                        let t = (s as f32) / (steps as f32);
                        let inv = 1.0 - t;
                        let nx = inv * inv * x0 + 2.0 * inv * t * cx + t * t * x2;
                        let ny = inv * inv * y0 + 2.0 * inv * t * cy + t * t * y2;
                        edges.push(Edge {
                            x0: prev_x,
                            y0: prev_y,
                            x1: nx,
                            y1: ny,
                        });
                        prev_x = nx;
                        prev_y = ny;
                    }
                }
            }
        }
        start = end.saturating_add(1);
    }
    edges
}

/// Rasterizes a glyph into an anti-aliased `R8` coverage bitmap at `px_size * dpi_scale`.
///
/// Falls back to `.notdef` (glyph `0`) if the requested glyph outline is empty and `glyph_id != 0`.
///
/// # Errors
///
/// Returns [`DiamUiError::InvalidFont`] if outline decoding fails or
/// [`DiamUiError::CapacityExceeded`] if the glyph exceeds contour or bitmap bounds.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn rasterize_glyph(
    face: &FontFace<'_>,
    glyph_id: u16,
    px_size: f32,
    dpi_scale: f32,
) -> Result<RasterizedGlyph, DiamUiError> {
    let mut outline = face.glyph_outline(glyph_id)?;
    if outline.points.is_empty() && glyph_id != 0 {
        outline = face.glyph_outline(0)?;
    }
    if outline.points.is_empty() {
        return Ok(RasterizedGlyph {
            width: 0,
            height: 0,
            bearing_x: 0,
            bearing_y: 0,
            coverage: Vec::new(),
        });
    }

    let scale = (px_size.max(1.0) * dpi_scale.max(0.5)) / f32::from(face.units_per_em());
    let edges = flatten_outline(&outline, scale);
    let min_x = floor_i32(f32::from(outline.bounds[0]) * scale);
    let max_x = ceil_i32(f32::from(outline.bounds[2]) * scale);
    let min_y = floor_i32(f32::from(outline.bounds[1]) * scale);
    let max_y = ceil_i32(f32::from(outline.bounds[3]) * scale);

    let width = (max_x - min_x).max(1) as u32;
    let height = (max_y - min_y).max(1) as u32;
    let total_px = (width as usize)
        .checked_mul(height as usize)
        .ok_or(DiamUiError::CapacityExceeded)?;
    if total_px > 1024 * 1024 {
        return Err(DiamUiError::CapacityExceeded);
    }

    let mut coverage = vec![0_u8; total_px];
    let sub_samples = 4_u32;
    let mut intersections = Vec::new();

    for py in 0..height {
        let mut row_accum = vec![0_u32; width as usize];
        for sy in 0..sub_samples {
            let y = (max_y as f32) - (py as f32) - ((sy as f32) + 0.5) / (sub_samples as f32);
            intersections.clear();
            for e in &edges {
                let (ey0, ey1, ex0, ex1) = if e.y0 <= e.y1 {
                    (e.y0, e.y1, e.x0, e.x1)
                } else {
                    (e.y1, e.y0, e.x1, e.x0)
                };
                if y >= ey0 && y < ey1 {
                    let t = (y - ey0) / (ey1 - ey0);
                    intersections.push(ex0 + t * (ex1 - ex0));
                }
            }
            intersections.sort_by(f32::total_cmp);
            let (pairs, _) = intersections.as_chunks::<2>();
            for &[x_left, x_right] in pairs {
                let start_px = (x_left - (min_x as f32)).max(0.0);
                let end_px = (x_right - (min_x as f32)).min(width as f32);
                if end_px <= start_px {
                    continue;
                }
                let px_start = (start_px as usize).min(width as usize);
                let px_end = (ceil_i32(end_px).max(0) as usize).min(width as usize);
                for px in px_start..px_end {
                    let cov = (end_px.min((px + 1) as f32) - start_px.max(px as f32)).max(0.0);
                    let scaled = (cov * 255.0 + 0.5) as u32;
                    if let Some(cell) = row_accum.get_mut(px) {
                        *cell = cell.saturating_add(scaled);
                    }
                }
            }
        }
        let row_base = (py as usize).saturating_mul(width as usize);
        for (px, &acc) in row_accum.iter().enumerate() {
            if let Some(dst) = coverage.get_mut(row_base + px) {
                *dst = (acc / sub_samples).min(255) as u8;
            }
        }
    }

    Ok(RasterizedGlyph {
        width,
        height,
        bearing_x: min_x,
        bearing_y: max_y,
        coverage,
    })
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn floor_i32(v: f32) -> i32 {
    let i = v as i32;
    if v < (i as f32) { i - 1 } else { i }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn ceil_i32(v: f32) -> i32 {
    let i = v as i32;
    if v > (i as f32) { i + 1 } else { i }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::rasterize_glyph;
    use crate::parser::FontFace;
    use crate::parser::test_fixture::build_minimal_ttf;

    #[test]
    fn rasterizes_glyph_with_nonzero_coverage() {
        let data = build_minimal_ttf();
        let face = FontFace::parse(&data).unwrap();
        let g = rasterize_glyph(&face, 1, 16.0, 1.0).unwrap();
        assert!(g.width > 0 && g.height > 0);
        assert_eq!(g.coverage.len(), (g.width * g.height) as usize);
        assert!(g.coverage.iter().any(|&b| b > 200));
    }
}