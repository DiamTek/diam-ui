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

//! LRU guillotine `R8` texture atlas with dynamic doubling up to `4096×4096` (`16 MiB`).

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use diam_ui_core::error::DiamUiError;

use crate::rasterizer::RasterizedGlyph;

/// Initial atlas dimension in pixels (`1024×1024` = `1 MiB`).
pub const ATLAS_INITIAL_SIZE: u16 = 1024;

/// Hard maximum atlas dimension in pixels (`4096×4096` = `16 MiB`).
pub const ATLAS_MAX_SIZE: u16 = 4096;

/// Built-in 3-band `R8` atlas width and height in pixels (`2048×2048`).
pub const BUILTIN_ATLAS_DIM: u32 = 2048;

/// Number of unreferenced frames before a glyph entry is eligible for LRU eviction.
pub const ATLAS_EVICT_FRAMES: u64 = 120;

/// Native pixel-size bands partitioning the `2048×2048` built-in `R8` glyph atlas
/// so each UI text tier samples 1:1 texel-to-pixel coverage without blur.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SizeBand {
    /// Caption band (`12.0 px`, cell `24×28`, atlas region `y = 0..512`).
    Caption,
    /// Body band (`15.0 px`, cell `32×36`, atlas region `y = 512..1152`).
    Body,
    /// Title band (`22.0 px`, cell `44×48`, atlas region `y = 1152..2048`).
    Title,
}

impl SizeBand {
    /// Nominal rasterized pixel size for this band.
    #[must_use]
    pub const fn px_size(self) -> f32 {
        match self {
            Self::Caption => 12.0,
            Self::Body => 15.0,
            Self::Title => 22.0,
        }
    }

    /// Baseline row offset in pixels from the top of the atlas cell.
    #[must_use]
    pub const fn baseline_row(self) -> u32 {
        match self {
            Self::Caption => 14,
            Self::Body => 17,
            Self::Title => 25,
        }
    }

    /// Nominal uppercase cap height in pixels for this band.
    #[must_use]
    pub const fn cap_height(self) -> f32 {
        match self {
            Self::Caption => 9.0,
            Self::Body => 11.0,
            Self::Title => 16.0,
        }
    }

    /// Optical vertical center offset of uppercase glyphs from the top of the atlas cell.
    #[must_use]
    pub const fn cap_center_offset(self) -> f32 {
        match self {
            Self::Caption => 9.5,
            Self::Body => 11.5,
            Self::Title => 17.0,
        }
    }

    /// Recommended multi-line vertical step in pixels for this band.
    #[must_use]
    pub const fn line_height(self) -> f32 {
        match self {
            Self::Caption => 16.0,
            Self::Body => 20.0,
            Self::Title => 28.0,
        }
    }

    /// Cell `(width, height)` in atlas pixels for this band.
    #[must_use]
    pub const fn cell_size(self) -> (u32, u32) {
        match self {
            Self::Caption => (24, 28),
            Self::Body => (32, 36),
            Self::Title => (44, 48),
        }
    }

    /// Dedicated vertical atlas range `(y_start, y_end)` in pixels.
    #[must_use]
    pub const fn band_y_range(self) -> (u32, u32) {
        match self {
            Self::Caption => (0, 512),
            Self::Body => (512, 1152),
            Self::Title => (1152, 2048),
        }
    }

    /// Selects the closest native pixel-size band for a UI text `scale` factor.
    #[must_use]
    pub const fn from_scale(scale: f32) -> Self {
        if !scale.is_finite() {
            Self::Body
        } else if scale <= 0.90 {
            Self::Caption
        } else if scale <= 1.15 {
            Self::Body
        } else {
            Self::Title
        }
    }
}

/// Returns `(x, y, w, h)` for printable ASCII character `ch` inside `band`'s
/// dedicated region of the `2048×2048` `R8` atlas (falling back to `'?'`).
#[must_use]
pub const fn band_cell_rect(band: SizeBand, ch: char) -> (u32, u32, u32, u32) {
    let code = ch as u32;
    let idx = if code >= 0x20 && code <= 0x7E {
        code - 0x20
    } else {
        (b'?' - 0x20) as u32
    };
    let (cw, ch_px) = band.cell_size();
    let (y_start, _) = band.band_y_range();
    let cols = 16_u32;
    let col = idx % cols;
    let row = idx / cols;
    (col * cw, y_start + row * ch_px, cw, ch_px)
}

/// Unique key identifying a rasterized glyph in the atlas.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GlyphKey {
    /// Logical font identifier.
    pub font_id: u32,
    /// Glyph index within the font.
    pub glyph_id: u16,
    /// `f32::to_bits()` of the pixel size.
    pub px_size_bits: u32,
    /// Quantized DPI scale bucket (e.g. `100` for `1.0x`, `150` for `1.5x`).
    pub dpi_bucket: u16,
}

/// Rectangular sub-region inside the `R8` glyph atlas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtlasRect {
    /// Left X pixel coordinate.
    pub x: u16,
    /// Top Y pixel coordinate.
    pub y: u16,
    /// Width in pixels.
    pub width: u16,
    /// Height in pixels.
    pub height: u16,
}

/// Cached entry metadata returned from [`GlyphAtlas`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtlasEntry {
    /// Packed position and size inside the atlas.
    pub rect: AtlasRect,
    /// Horizontal bearing in pixels.
    pub bearing_x: i32,
    /// Vertical bearing in pixels.
    pub bearing_y: i32,
    /// Last frame number during which this glyph was referenced.
    pub last_used_frame: u64,
}

/// Guillotine bin-packed `R8` texture atlas with LRU eviction.
#[derive(Clone, Debug)]
pub struct GlyphAtlas {
    size: u16,
    pixels: Vec<u8>,
    entries: BTreeMap<GlyphKey, AtlasEntry>,
    free_rects: Vec<AtlasRect>,
    dirty_rects: Vec<AtlasRect>,
    frame: u64,
}

impl Default for GlyphAtlas {
    fn default() -> Self {
        Self::new()
    }
}

impl GlyphAtlas {
    /// Creates a new `1024×1024` (`1 MiB`) `R8` glyph atlas.
    #[must_use]
    pub fn new() -> Self {
        let size = ATLAS_INITIAL_SIZE;
        let len = usize::from(size) * usize::from(size);
        Self {
            size,
            pixels: vec![0_u8; len],
            entries: BTreeMap::new(),
            free_rects: vec![AtlasRect {
                x: 0,
                y: 0,
                width: size,
                height: size,
            }],
            dirty_rects: Vec::new(),
            frame: 0,
        }
    }

    /// Returns the current atlas width/height in pixels.
    #[must_use]
    pub const fn size(&self) -> u16 {
        self.size
    }

    /// Returns the raw `R8` coverage pixel buffer.
    #[must_use]
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    /// Advances the internal frame counter used for LRU eviction.
    pub const fn advance_frame(&mut self) {
        self.frame = self.frame.saturating_add(1);
    }

    /// Returns and clears dirty rectangles accumulated since the last upload.
    pub fn drain_dirty_rects(&mut self) -> Vec<AtlasRect> {
        core::mem::take(&mut self.dirty_rects)
    }

    /// Returns an existing glyph entry and marks it used in the current frame.
    pub fn get(&mut self, key: GlyphKey) -> Option<AtlasEntry> {
        let entry = self.entries.get_mut(&key)?;
        entry.last_used_frame = self.frame;
        Some(*entry)
    }

    /// Inserts a rasterized glyph into the atlas, evicting stale entries or growing if needed.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::CapacityExceeded`] if the glyph cannot fit even at [`ATLAS_MAX_SIZE`].
    pub fn insert(
        &mut self,
        key: GlyphKey,
        glyph: &RasterizedGlyph,
    ) -> Result<AtlasEntry, DiamUiError> {
        if let Some(existing) = self.get(key) {
            return Ok(existing);
        }
        let w = u16::try_from(glyph.width).map_err(|_| DiamUiError::CapacityExceeded)?;
        let h = u16::try_from(glyph.height).map_err(|_| DiamUiError::CapacityExceeded)?;
        if w == 0 || h == 0 {
            let entry = AtlasEntry {
                rect: AtlasRect {
                    x: 0,
                    y: 0,
                    width: 0,
                    height: 0,
                },
                bearing_x: glyph.bearing_x,
                bearing_y: glyph.bearing_y,
                last_used_frame: self.frame,
            };
            self.entries.insert(key, entry);
            return Ok(entry);
        }

        let rect = if let Some(r) = self.allocate_rect(w, h) {
            r
        } else {
            self.evict_stale();
            if let Some(r) = self.allocate_rect(w, h) {
                r
            } else {
                self.grow()?;
                self.allocate_rect(w, h)
                    .ok_or(DiamUiError::CapacityExceeded)?
            }
        };

        self.blit_coverage(rect, &glyph.coverage);
        self.dirty_rects.push(rect);
        let entry = AtlasEntry {
            rect,
            bearing_x: glyph.bearing_x,
            bearing_y: glyph.bearing_y,
            last_used_frame: self.frame,
        };
        self.entries.insert(key, entry);
        Ok(entry)
    }

    /// Evicts all glyph entries unreferenced for at least [`ATLAS_EVICT_FRAMES`] frames.
    pub fn evict_stale(&mut self) -> usize {
        let cutoff = self.frame.saturating_sub(ATLAS_EVICT_FRAMES);
        let mut stale = Vec::new();
        for (&k, v) in &self.entries {
            if v.last_used_frame <= cutoff {
                stale.push((k, v.rect));
            }
        }
        let count = stale.len();
        for (k, rect) in stale {
            self.entries.remove(&k);
            if rect.width > 0 && rect.height > 0 {
                self.free_rects.push(rect);
            }
        }
        count
    }

    fn allocate_rect(&mut self, w: u16, h: u16) -> Option<AtlasRect> {
        let pad_w = w.checked_add(1)?;
        let pad_h = h.checked_add(1)?;
        let mut best_idx = None;
        let mut best_waste = u32::MAX;
        for (i, r) in self.free_rects.iter().enumerate() {
            if r.width >= pad_w && r.height >= pad_h {
                let waste =
                    u32::from(r.width) * u32::from(r.height) - u32::from(pad_w) * u32::from(pad_h);
                if waste < best_waste {
                    best_waste = waste;
                    best_idx = Some(i);
                }
            }
        }
        let idx = best_idx?;
        let chosen = self.free_rects.swap_remove(idx);
        let placed = AtlasRect {
            x: chosen.x,
            y: chosen.y,
            width: w,
            height: h,
        };
        let right_w = chosen.width.saturating_sub(pad_w);
        let bottom_h = chosen.height.saturating_sub(pad_h);
        if right_w > 0 {
            self.free_rects.push(AtlasRect {
                x: chosen.x.saturating_add(pad_w),
                y: chosen.y,
                width: right_w,
                height: pad_h,
            });
        }
        if bottom_h > 0 {
            self.free_rects.push(AtlasRect {
                x: chosen.x,
                y: chosen.y.saturating_add(pad_h),
                width: chosen.width,
                height: bottom_h,
            });
        }
        Some(placed)
    }

    fn grow(&mut self) -> Result<(), DiamUiError> {
        let new_size = self
            .size
            .checked_mul(2)
            .ok_or(DiamUiError::CapacityExceeded)?;
        if new_size > ATLAS_MAX_SIZE {
            return Err(DiamUiError::CapacityExceeded);
        }
        let old_size = self.size;
        let new_len = usize::from(new_size) * usize::from(new_size);
        let mut new_pixels = vec![0_u8; new_len];
        for row in 0..usize::from(old_size) {
            let src_start = row * usize::from(old_size);
            let src_end = src_start + usize::from(old_size);
            let dst_start = row * usize::from(new_size);
            let dst_end = dst_start + usize::from(old_size);
            if let (Some(src), Some(dst)) = (
                self.pixels.get(src_start..src_end),
                new_pixels.get_mut(dst_start..dst_end),
            ) {
                dst.copy_from_slice(src);
            }
        }
        self.pixels = new_pixels;
        self.size = new_size;
        self.free_rects.push(AtlasRect {
            x: old_size,
            y: 0,
            width: old_size,
            height: old_size,
        });
        self.free_rects.push(AtlasRect {
            x: 0,
            y: old_size,
            width: new_size,
            height: old_size,
        });
        self.dirty_rects.push(AtlasRect {
            x: 0,
            y: 0,
            width: old_size,
            height: old_size,
        });
        Ok(())
    }

    fn blit_coverage(&mut self, rect: AtlasRect, coverage: &[u8]) {
        let stride = usize::from(self.size);
        let w = usize::from(rect.width);
        let h = usize::from(rect.height);
        for row in 0..h {
            let src_start = row * w;
            let src_end = src_start + w;
            let dst_start = (usize::from(rect.y) + row) * stride + usize::from(rect.x);
            let dst_end = dst_start + w;
            if let (Some(src), Some(dst)) = (
                coverage.get(src_start..src_end),
                self.pixels.get_mut(dst_start..dst_end),
            ) {
                dst.copy_from_slice(src);
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::{ATLAS_EVICT_FRAMES, ATLAS_INITIAL_SIZE, GlyphAtlas, GlyphKey};
    use crate::rasterizer::RasterizedGlyph;
    use alloc::vec;

    #[test]
    fn atlas_packs_tracks_dirty_and_evicts_stale_glyphs() {
        let mut atlas = GlyphAtlas::new();
        assert_eq!(atlas.size(), ATLAS_INITIAL_SIZE);
        let key = GlyphKey {
            font_id: 1,
            glyph_id: 42,
            px_size_bits: 16.0_f32.to_bits(),
            dpi_bucket: 100,
        };
        let glyph = RasterizedGlyph {
            width: 8,
            height: 10,
            bearing_x: 1,
            bearing_y: 9,
            coverage: vec![200_u8; 80],
        };
        let entry = atlas.insert(key, &glyph).unwrap();
        assert_eq!(entry.rect.width, 8);
        assert_eq!(entry.rect.height, 10);
        assert_eq!(atlas.drain_dirty_rects().len(), 1);

        for _ in 0..ATLAS_EVICT_FRAMES {
            atlas.advance_frame();
        }
        assert_eq!(atlas.evict_stale(), 1);
        assert!(atlas.get(key).is_none());
    }

    #[test]
    fn size_bands_are_non_overlapping_within_2048_atlas() {
        use super::{BUILTIN_ATLAS_DIM, SizeBand, band_cell_rect};
        assert_eq!(SizeBand::from_scale(0.85), SizeBand::Caption);
        assert_eq!(SizeBand::from_scale(1.0), SizeBand::Body);
        assert_eq!(SizeBand::from_scale(1.35), SizeBand::Title);
        for band in [SizeBand::Caption, SizeBand::Body, SizeBand::Title] {
            let (y0, y1) = band.band_y_range();
            assert!(y0 < y1 && y1 <= BUILTIN_ATLAS_DIM);
            for code in 0x20_u8..=0x7E {
                let (x, y, w, h) = band_cell_rect(band, code as char);
                assert!(x + w <= BUILTIN_ATLAS_DIM);
                assert!(y >= y0 && y + h <= y1);
            }
        }
    }
}