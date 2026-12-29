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

fn push_quad_bezier(edges: &mut Vec<Edge>, p0: (f32, f32), c: (f32, f32), p2: (f32, f32)) {
    let steps = 8_u32;
    let mut prev = p0;
    for s in 1..=steps {
        #[allow(clippy::cast_precision_loss)]
        let t = (s as f32) / (steps as f32);
        let inv = 1.0 - t;
        let nx = inv * inv * p0.0 + 2.0 * inv * t * c.0 + t * t * p2.0;
        let ny = inv * inv * p0.1 + 2.0 * inv * t * c.1 + t * t * p2.1;
        edges.push(Edge {
            x0: prev.0,
            y0: prev.1,
            x1: nx,
            y1: ny,
        });
        prev = (nx, ny);
    }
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
            let scaled = |idx: usize| -> (f32, f32) {
                slice.get(idx).map_or((0.0, 0.0), |p| {
                    (f32::from(p.x) * scale, f32::from(p.y) * scale)
                })
            };
            // Determine starting on-curve point (implied midpoint if all points are off-curve).
            let first_on = slice.iter().position(|p| p.on_curve);
            let (start_pt, start_idx) = if let Some(idx) = first_on {
                (scaled(idx), (idx + 1) % n)
            } else {
                let p_first = scaled(0);
                let p_last = scaled(n - 1);
                (
                    (
                        f32::midpoint(p_last.0, p_first.0),
                        f32::midpoint(p_last.1, p_first.1),
                    ),
                    0,
                )
            };

            let mut cur = start_pt;
            let mut ctrl: Option<(f32, f32)> = None;
            for step in 0..n {
                let idx = (start_idx + step) % n;
                let Some(pt) = slice.get(idx) else { continue };
                let p = (f32::from(pt.x) * scale, f32::from(pt.y) * scale);
                if pt.on_curve {
                    if let Some(c) = ctrl.take() {
                        push_quad_bezier(&mut edges, cur, c, p);
                    } else {
                        edges.push(Edge {
                            x0: cur.0,
                            y0: cur.1,
                            x1: p.0,
                            y1: p.1,
                        });
                    }
                    cur = p;
                } else if let Some(prev_c) = ctrl {
                    let mid = (f32::midpoint(prev_c.0, p.0), f32::midpoint(prev_c.1, p.1));
                    push_quad_bezier(&mut edges, cur, prev_c, mid);
                    cur = mid;
                    ctrl = Some(p);
                } else {
                    ctrl = Some(p);
                }
            }
            if let Some(c) = ctrl {
                push_quad_bezier(&mut edges, cur, c, start_pt);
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
    let sub_samples = 4_usize;
    let sub_offsets: [f32; 4] = [0.125, 0.375, 0.625, 0.875];
    let boost_small = px_size <= 14.0;
    let mut crossings: Vec<(f32, i32)> = Vec::new();
    let mut hit_counts = vec![0_u8; width as usize];

    for py in 0..height {
        hit_counts.fill(0);
        for &sy_off in &sub_offsets {
            let y = (max_y as f32) - (py as f32) - sy_off;
            crossings.clear();
            for e in &edges {
                let (ey0, ey1, ex0, ex1, dir) = if e.y0 <= e.y1 {
                    (e.y0, e.y1, e.x0, e.x1, 1_i32)
                } else {
                    (e.y1, e.y0, e.x1, e.x0, -1_i32)
                };
                if y >= ey0 && y < ey1 {
                    let t = (y - ey0) / (ey1 - ey0);
                    crossings.push((ex0 + t * (ex1 - ex0), dir));
                }
            }
            if crossings.is_empty() {
                continue;
            }
            crossings.sort_by(|a, b| a.0.total_cmp(&b.0));

            let mut winding = 0_i32;
            let mut c_idx = 0_usize;
            for px in 0..(width as usize) {
                let base_x = (min_x as f32) + (px as f32);
                let mut hits = 0_u8;
                for &sx_off in &sub_offsets {
                    let sx = base_x + sx_off;
                    while let Some(&(cx, dir)) = crossings.get(c_idx)
                        && cx <= sx
                    {
                        winding = winding.saturating_add(dir);
                        c_idx += 1;
                    }
                    if winding != 0 {
                        hits += 1;
                    }
                }
                if hits > 0
                    && let Some(cell) = hit_counts.get_mut(px)
                {
                    *cell = cell.saturating_add(hits);
                }
            }
        }
        let inv_total = 1.0 / ((sub_samples * sub_samples) as f32);
        let row_base = (py as usize).saturating_mul(width as usize);
        for (px, &hits) in hit_counts.iter().enumerate() {
            let mut cov = f32::from(hits) * inv_total;
            if boost_small {
                cov = (cov + 0.12 * cov * (1.0 - cov)).clamp(0.0, 1.0);
            }
            if let Some(dst) = coverage.get_mut(row_base + px) {
                *dst = (cov * 255.0 + 0.5) as u8;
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