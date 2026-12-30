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

//! Zero-copy OpenType/TrueType parsing, analytical `R8` glyph rasterization,
//! LRU guillotine texture atlas packing, and UTF-8 `GlyphRun` shaping.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod atlas;
pub mod builtin_font;
pub mod parser;
pub mod rasterizer;
pub mod shaper;

pub use atlas::{
    ATLAS_EVICT_FRAMES, ATLAS_INITIAL_SIZE, ATLAS_MAX_SIZE, AtlasRect, BUILTIN_ATLAS_DIM,
    GlyphAtlas, GlyphKey, SizeBand, band_cell_rect,
};
pub use builtin_font::{
    ATLAS_CELL_SIZE, ATLAS_GRID_COLS, GLYPH_ADVANCE, GLYPH_H, GLYPH_W, band_char_advance,
    band_kern_advance, center_text_y, emit_caption_icon_glyph, emit_text_glyphs,
    fill_builtin_atlas_r8, glyph_atlas_xy, measure_text_width,
};
pub use parser::{
    FontFace, GlyphMetrics, GlyphOutline, MAX_COMPOUND_DEPTH, MAX_CONTOUR_POINTS, OutlinePoint,
};
pub use rasterizer::{RasterizedGlyph, rasterize_glyph};
pub use shaper::{GlyphRun, PlacedGlyph, ShaperCache, TextAlign};