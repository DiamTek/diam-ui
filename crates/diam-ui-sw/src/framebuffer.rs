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

//! Premultiplied linear-light framebuffer with scissor clip-rect enforcement and
//! `32×32` spatial dirty-tile damage tracking.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use diam_ui_core::error::DiamUiError;
use diam_ui_core::geometry::{Color, Rect};

/// Tile edge length in pixels for dirty-tile damage tracking.
pub const TILE_SIZE: u32 = 32;

/// Software RGBA framebuffer storing premultiplied linear `f32` pixels.
#[derive(Clone, Debug)]
pub struct Framebuffer {
    width: u32,
    height: u32,
    pixels: Vec<Color>,
    clip_rect: Rect,
    tiles_x: u32,
    tiles_y: u32,
    dirty_tiles: Vec<bool>,
}

impl Framebuffer {
    /// Creates a new cleared framebuffer with the given dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::CapacityExceeded`] if pixel count overflows.
    pub fn new(width: u32, height: u32) -> Result<Self, DiamUiError> {
        let count = (width as usize)
            .checked_mul(height as usize)
            .ok_or(DiamUiError::CapacityExceeded)?;
        let tiles_x = width.div_ceil(TILE_SIZE);
        let tiles_y = height.div_ceil(TILE_SIZE);
        let tile_count = (tiles_x as usize)
            .checked_mul(tiles_y as usize)
            .ok_or(DiamUiError::CapacityExceeded)?;
        #[allow(clippy::cast_precision_loss)]
        let clip_rect = Rect::new(0.0, 0.0, width as f32, height as f32);
        Ok(Self {
            width,
            height,
            pixels: vec![Color::TRANSPARENT; count],
            clip_rect,
            tiles_x,
            tiles_y,
            dirty_tiles: vec![false; tile_count],
        })
    }

    /// Returns the framebuffer width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Returns the framebuffer height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Returns the number of dirty-tile columns.
    #[must_use]
    pub const fn tiles_x(&self) -> u32 {
        self.tiles_x
    }

    /// Returns the number of dirty-tile rows.
    #[must_use]
    pub const fn tiles_y(&self) -> u32 {
        self.tiles_y
    }

    /// Sets the active scissor clip rectangle, intersected with the framebuffer bounds.
    pub fn set_clip_rect(&mut self, rect: Rect) {
        #[allow(clippy::cast_precision_loss)]
        let full = Rect::new(0.0, 0.0, self.width as f32, self.height as f32);
        self.clip_rect = full.intersection(rect).unwrap_or(Rect::ZERO);
    }

    /// Clears the entire framebuffer to `color` and marks all tiles dirty.
    pub fn clear(&mut self, color: Color) {
        self.pixels.fill(color);
        self.dirty_tiles.fill(true);
    }

    /// Clears all dirty-tile damage flags.
    pub fn clear_dirty_tiles(&mut self) {
        self.dirty_tiles.fill(false);
    }

    /// Returns the count of currently dirty `32×32` tiles.
    #[must_use]
    pub fn dirty_tile_count(&self) -> usize {
        self.dirty_tiles.iter().filter(|&&d| d).count()
    }

    /// Reads a linear pixel at `(x, y)` or returns `Color::TRANSPARENT` if out of bounds.
    #[must_use]
    pub fn get_pixel(&self, x: u32, y: u32) -> Color {
        if x >= self.width || y >= self.height {
            return Color::TRANSPARENT;
        }
        let idx = (y as usize)
            .saturating_mul(self.width as usize)
            .saturating_add(x as usize);
        self.pixels.get(idx).copied().unwrap_or(Color::TRANSPARENT)
    }

    /// Composites a premultiplied linear `src` color over `(x, y)` using source-over blending,
    /// respecting the scissor clip rectangle and marking the owning `32×32` tile dirty.
    pub fn blend_pixel(&mut self, x: u32, y: u32, src: Color) {
        if x >= self.width || y >= self.height {
            return;
        }
        #[allow(clippy::cast_precision_loss)]
        let fx = x as f32 + 0.5;
        #[allow(clippy::cast_precision_loss)]
        let fy = y as f32 + 0.5;
        if fx < self.clip_rect.x
            || fy < self.clip_rect.y
            || fx >= self.clip_rect.right()
            || fy >= self.clip_rect.bottom()
        {
            return;
        }
        let idx = (y as usize)
            .saturating_mul(self.width as usize)
            .saturating_add(x as usize);
        if let Some(dst) = self.pixels.get_mut(idx) {
            let inv_a = 1.0 - src.a.clamp(0.0, 1.0);
            *dst = Color::new(
                src.r + dst.r * inv_a,
                src.g + dst.g * inv_a,
                src.b + dst.b * inv_a,
                src.a + dst.a * inv_a,
            );
            let tx = x / TILE_SIZE;
            let ty = y / TILE_SIZE;
            let tile_idx = (ty as usize)
                .saturating_mul(self.tiles_x as usize)
                .saturating_add(tx as usize);
            if let Some(flag) = self.dirty_tiles.get_mut(tile_idx) {
                *flag = true;
            }
        }
    }

    /// Converts the framebuffer to tightly packed sRGB `RGBA8` bytes (4 bytes per pixel).
    #[must_use]
    pub fn to_srgb_rgba8(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.pixels.len().saturating_mul(4));
        for px in &self.pixels {
            out.push(channel_to_u8(crate::raster::linear_to_srgb(px.r)));
            out.push(channel_to_u8(crate::raster::linear_to_srgb(px.g)));
            out.push(channel_to_u8(crate::raster::linear_to_srgb(px.b)));
            out.push(channel_to_u8(px.a));
        }
        out
    }

    /// Returns a cloned snapshot of all linear pixels for sampling as a backdrop buffer.
    #[must_use]
    pub fn snapshot(&self) -> Vec<Color> {
        self.pixels.clone()
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn channel_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}