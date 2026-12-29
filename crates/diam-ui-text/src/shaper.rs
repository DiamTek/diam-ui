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

//! UTF-8 text shaping, kerning, line wrapping, run caching, and 24-byte `GlyphInstance` emission.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use diam_ui_core::error::DiamUiError;
use diam_ui_core::gpu_types::GlyphInstance;

use crate::atlas::{GlyphAtlas, GlyphKey};
use crate::parser::FontFace;
use crate::rasterizer::rasterize_glyph;

/// Horizontal paragraph alignment for shaped text runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextAlign {
    /// Align glyphs to the leading edge.
    #[default]
    Start,
    /// Center each line horizontally within `max_width`.
    Center,
    /// Align glyphs to the trailing edge within `max_width`.
    End,
}

/// Single positioned glyph produced by shaping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlacedGlyph {
    /// Font glyph ID.
    pub glyph_id: u16,
    /// Physical-pixel X origin relative to run origin.
    pub x: f32,
    /// Physical-pixel Y baseline offset relative to run origin.
    pub y: f32,
    /// Advance width in physical pixels.
    pub advance: f32,
}

/// Cached shaped run of glyphs for a UTF-8 string.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GlyphRun {
    /// Total measured width of the run in physical pixels.
    pub width: f32,
    /// Total measured height of the run in physical pixels.
    pub height: f32,
    /// Positioned glyphs in visual order.
    pub glyphs: Vec<PlacedGlyph>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct RunCacheKey {
    text_hash: u64,
    font_id: u32,
    px_size_bits: u32,
    dpi_bucket: u16,
    max_width_bits: Option<u32>,
}

/// Cache of shaped [`GlyphRun`]s keyed by `(text_hash, font_id, px_size_bits, dpi_bucket)`.
#[derive(Clone, Debug, Default)]
pub struct ShaperCache {
    runs: BTreeMap<RunCacheKey, GlyphRun>,
}

impl ShaperCache {
    /// Creates an empty run cache.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            runs: BTreeMap::new(),
        }
    }

    /// Returns the number of cached shaped runs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.runs.len()
    }

    /// Returns `true` if no runs are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    /// Shapes `text` into a [`GlyphRun`] using kerning and optional line wrapping, caching the result.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::InvalidFont`] if reading glyph metrics fails.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn shape(
        &mut self,
        font_id: u32,
        face: &FontFace<'_>,
        text: &str,
        px_size: f32,
        dpi_scale: f32,
        max_width: Option<f32>,
    ) -> Result<&GlyphRun, DiamUiError> {
        let px_size_bits = px_size.to_bits();
        let dpi_bucket = (dpi_scale.max(0.5) * 100.0) as u16;
        let key = RunCacheKey {
            text_hash: fnv1a_64(text.as_bytes()),
            font_id,
            px_size_bits,
            dpi_bucket,
            max_width_bits: max_width.map(f32::to_bits),
        };
        let entry = match self.runs.entry(key) {
            alloc::collections::btree_map::Entry::Occupied(o) => o.into_mut(),
            alloc::collections::btree_map::Entry::Vacant(v) => {
                v.insert(shape_uncached(face, text, px_size, dpi_scale, max_width)?)
            }
        };
        Ok(entry)
    }

    /// Emits 24-byte GPU [`GlyphInstance`] records for a shaped run, rasterizing and packing
    /// missing glyphs into `atlas` on demand.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError`] if glyph rasterization or atlas insertion fails.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::too_many_arguments
    )]
    pub fn emit_instances(
        font_id: u32,
        face: &FontFace<'_>,
        atlas: &mut GlyphAtlas,
        run: &GlyphRun,
        origin_xy: [f32; 2],
        px_size: f32,
        dpi_scale: f32,
        color_rgba8: u32,
        clip_and_depth: u32,
        out: &mut Vec<GlyphInstance>,
    ) -> Result<(), DiamUiError> {
        let px_size_bits = px_size.to_bits();
        let dpi_bucket = (dpi_scale.max(0.5) * 100.0) as u16;
        for pg in &run.glyphs {
            let key = GlyphKey {
                font_id,
                glyph_id: pg.glyph_id,
                px_size_bits,
                dpi_bucket,
            };
            let entry = if let Some(e) = atlas.get(key) {
                e
            } else {
                let raster = rasterize_glyph(face, pg.glyph_id, px_size, dpi_scale)?;
                atlas.insert(key, &raster)?
            };
            if entry.rect.width == 0 || entry.rect.height == 0 {
                continue;
            }
            #[allow(clippy::cast_precision_loss)]
            let gx = origin_xy[0] + pg.x + (entry.bearing_x as f32);
            #[allow(clippy::cast_precision_loss)]
            let gy = origin_xy[1] + pg.y - (entry.bearing_y as f32);
            out.push(GlyphInstance {
                pos_xy: [gx, gy],
                size_wh_packed: GlyphInstance::pack_u16_pair(entry.rect.width, entry.rect.height),
                atlas_xy_packed: GlyphInstance::pack_u16_pair(entry.rect.x, entry.rect.y),
                color_rgba8,
                clip_and_depth: clip_and_depth & 0x3FFF_FFFF,
            });
        }
        Ok(())
    }
}

fn shape_uncached(
    face: &FontFace<'_>,
    text: &str,
    px_size: f32,
    dpi_scale: f32,
    max_width: Option<f32>,
) -> Result<GlyphRun, DiamUiError> {
    let scale = (px_size.max(1.0) * dpi_scale.max(0.5)) / f32::from(face.units_per_em());
    let line_height =
        f32::from(face.ascender() - face.descender() + face.line_gap()).max(1.0) * scale;
    let baseline = f32::from(face.ascender()) * scale;

    let mut glyphs = Vec::new();
    let mut pen_x = 0.0_f32;
    let mut pen_y = baseline;
    let mut max_line_w = 0.0_f32;
    let mut prev_gid: Option<u16> = None;

    for ch in text.chars() {
        if ch == '\n' {
            if pen_x > max_line_w {
                max_line_w = pen_x;
            }
            pen_x = 0.0;
            pen_y += line_height;
            prev_gid = None;
            continue;
        }
        let gid = face.glyph_index(ch);
        let metrics = face.glyph_metrics(gid)?;
        let kern = prev_gid.map_or(0.0, |p| f32::from(face.kerning(p, gid)) * scale);
        let advance = f32::from(metrics.advance_width) * scale;
        if let Some(limit) = max_width
            && pen_x > 0.0
            && pen_x + kern + advance > limit
        {
            if pen_x > max_line_w {
                max_line_w = pen_x;
            }
            pen_x = 0.0;
            pen_y += line_height;
        } else {
            pen_x += kern;
        }
        glyphs.push(PlacedGlyph {
            glyph_id: gid,
            x: pen_x,
            y: pen_y,
            advance,
        });
        pen_x += advance;
        prev_gid = Some(gid);
    }

    if pen_x > max_line_w {
        max_line_w = pen_x;
    }

    Ok(GlyphRun {
        width: max_line_w,
        height: if text.is_empty() {
            0.0
        } else {
            pen_y - baseline + line_height
        },
        glyphs,
    })
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3_u64);
    }
    hash
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::ShaperCache;
    use crate::atlas::GlyphAtlas;
    use crate::parser::FontFace;
    use crate::parser::test_fixture::build_minimal_ttf;
    use alloc::vec::Vec;

    #[test]
    fn shapes_utf8_with_kerning_and_emits_glyph_instances() {
        let data = build_minimal_ttf();
        let face = FontFace::parse(&data).unwrap();
        let mut cache = ShaperCache::new();
        let mut atlas = GlyphAtlas::new();

        let run = cache
            .shape(1, &face, "AVé", 16.0, 1.0, None)
            .unwrap()
            .clone();
        assert_eq!(run.glyphs.len(), 3);
        // 'A' (600) + kern(-80) + 'V' (600) + 'é' (530) = 1650 units * 16/1000 = 26.4 px
        assert!((run.width - 26.4).abs() < 1e-3);

        let mut instances = Vec::new();
        ShaperCache::emit_instances(
            1,
            &face,
            &mut atlas,
            &run,
            [10.0, 20.0],
            16.0,
            1.0,
            0xFFFF_FFFF,
            0,
            &mut instances,
        )
        .unwrap();
        assert_eq!(instances.len(), 3);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn shaper_empty_string_max_width_cache_key_and_dynamic_band_mask() {
        let data = build_minimal_ttf();
        let face = FontFace::parse(&data).unwrap();
        let mut cache = ShaperCache::new();
        let mut atlas = GlyphAtlas::new();

        let empty = cache.shape(1, &face, "", 16.0, 1.0, None).unwrap().clone();
        assert_eq!(empty.glyphs.len(), 0);
        assert_eq!(empty.width, 0.0);
        assert_eq!(empty.height, 0.0);

        let unwrapped = cache
            .shape(1, &face, "AV", 16.0, 1.0, None)
            .unwrap()
            .clone();
        let _wrapped = cache
            .shape(1, &face, "AV", 16.0, 1.0, Some(8.0))
            .unwrap()
            .clone();
        assert_eq!(cache.len(), 3);

        let mut instances = Vec::new();
        ShaperCache::emit_instances(
            1,
            &face,
            &mut atlas,
            &unwrapped,
            [0.0, 0.0],
            16.0,
            1.0,
            0xFFFF_FFFF,
            0xFFFF_FFFF,
            &mut instances,
        )
        .unwrap();
        for g in instances {
            assert_eq!(
                g.band_tag(),
                diam_ui_core::gpu_types::GlyphInstance::BAND_TAG_DYNAMIC
            );
            assert_eq!(g.clip_index(), u16::MAX);
            assert_eq!(g.depth(), diam_ui_core::gpu_types::GlyphInstance::MAX_DEPTH);
        }
    }
}