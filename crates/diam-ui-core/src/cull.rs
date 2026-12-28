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

//! Exact CPU occluder list and 32×32 spatial dirty-tile 64-bit hasher tracking
//! independent hash arrays per swapchain image index.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use crate::error::DiamUiError;
use crate::geometry::Rect;

/// Edge length of a spatial dirty-tile in physical pixels.
pub const TILE_SIZE: u32 = 32;

const FNV_OFFSET_BASIS: u64 = 0xCBF2_9CE4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01B3;

/// Integer tile coordinates inside a [`TileGrid`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileCoord {
    /// Column index (`0..tiles_x`).
    pub x: u32,
    /// Row index (`0..tiles_y`).
    pub y: u32,
}

/// Exact CPU list of opaque occluding rectangles used to discard hidden primitives.
#[derive(Clone, Debug, Default)]
pub struct OccluderList {
    occluders: Vec<Rect>,
}

impl OccluderList {
    /// Creates an empty occluder list.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            occluders: Vec::new(),
        }
    }

    /// Clears all recorded occluders for the next frame without freeing memory.
    pub fn clear(&mut self) {
        self.occluders.clear();
    }

    /// Adds a fully opaque, axis-aligned rectangle to the occluder set.
    pub fn push(&mut self, rect: Rect) {
        if !rect.is_empty() {
            self.occluders.push(rect);
        }
    }

    /// Returns the number of active occluders.
    #[must_use]
    pub fn len(&self) -> usize {
        self.occluders.len()
    }

    /// Returns `true` if no occluders are recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.occluders.is_empty()
    }

    /// Returns `true` if `target` is completely covered by a single recorded opaque occluder.
    #[must_use]
    pub fn is_occluded(&self, target: Rect) -> bool {
        if target.is_empty() {
            return true;
        }
        self.occluders.iter().any(|occ| occ.contains_rect(target))
    }
}

/// Spatial 32×32 dirty-tile hasher with independent per-swapchain-image hash histories.
#[derive(Clone, Debug)]
pub struct TileGrid {
    tiles_x: u32,
    tiles_y: u32,
    current: Vec<u64>,
    per_image_prev: Vec<Vec<u64>>,
}

impl TileGrid {
    /// Creates a new tile grid for the given viewport dimensions and swapchain image count.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::InvalidSwapchainIndex`] if `swapchain_images` is `0`,
    /// or [`DiamUiError::CapacityExceeded`] if the tile count overflows.
    pub fn new(width: u32, height: u32, swapchain_images: usize) -> Result<Self, DiamUiError> {
        if swapchain_images == 0 {
            return Err(DiamUiError::InvalidSwapchainIndex);
        }
        let tiles_x = width.div_ceil(TILE_SIZE);
        let tiles_y = height.div_ceil(TILE_SIZE);
        let total_tiles = (tiles_x as usize)
            .checked_mul(tiles_y as usize)
            .ok_or(DiamUiError::CapacityExceeded)?;
        let current = vec![FNV_OFFSET_BASIS; total_tiles];
        let per_image_prev = vec![vec![0_u64; total_tiles]; swapchain_images];
        Ok(Self {
            tiles_x,
            tiles_y,
            current,
            per_image_prev,
        })
    }

    /// Returns the number of tile columns.
    #[must_use]
    pub const fn tiles_x(&self) -> u32 {
        self.tiles_x
    }

    /// Returns the number of tile rows.
    #[must_use]
    pub const fn tiles_y(&self) -> u32 {
        self.tiles_y
    }

    /// Resets the working tile hashes for a new frame.
    pub fn begin_frame(&mut self) {
        self.current.fill(FNV_OFFSET_BASIS);
    }

    /// Mixes an instance hash into every tile overlapped by `rect`.
    #[allow(clippy::similar_names)]
    pub fn record_instance(&mut self, rect: Rect, instance_hash: u64) {
        if rect.is_empty() || self.tiles_x == 0 || self.tiles_y == 0 {
            return;
        }
        #[allow(clippy::cast_precision_loss)]
        let tile_size_f = TILE_SIZE as f32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let min_tx = (rect.x.max(0.0) / tile_size_f) as u32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let min_ty = (rect.y.max(0.0) / tile_size_f) as u32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let max_tx = ((rect.right().max(0.0) - 0.0001).max(0.0) / tile_size_f) as u32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let max_ty = ((rect.bottom().max(0.0) - 0.0001).max(0.0) / tile_size_f) as u32;

        let end_tx = max_tx.min(self.tiles_x.saturating_sub(1));
        let end_ty = max_ty.min(self.tiles_y.saturating_sub(1));
        if min_tx > end_tx || min_ty > end_ty {
            return;
        }

        for ty in min_ty..=end_ty {
            for tx in min_tx..=end_tx {
                let idx = (ty as usize)
                    .saturating_mul(self.tiles_x as usize)
                    .saturating_add(tx as usize);
                if let Some(slot) = self.current.get_mut(idx) {
                    *slot = (*slot ^ instance_hash).wrapping_mul(FNV_PRIME);
                }
            }
        }
    }

    /// Computes all dirty tiles for `image_idx` and updates that swapchain image's history.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::InvalidSwapchainIndex`] if `image_idx` is out of bounds.
    pub fn diff_dirty_tiles(
        &mut self,
        image_idx: usize,
        out: &mut Vec<TileCoord>,
    ) -> Result<(), DiamUiError> {
        let prev = self
            .per_image_prev
            .get_mut(image_idx)
            .ok_or(DiamUiError::InvalidSwapchainIndex)?;
        out.clear();
        for (idx, (&curr_hash, prev_hash)) in self.current.iter().zip(prev.iter_mut()).enumerate() {
            if curr_hash != *prev_hash {
                *prev_hash = curr_hash;
                if let Ok(idx_u32) = u32::try_from(idx) {
                    let x = idx_u32 % self.tiles_x;
                    let y = idx_u32 / self.tiles_x;
                    out.push(TileCoord { x, y });
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::{OccluderList, TileCoord, TileGrid};
    use crate::geometry::Rect;
    use alloc::vec::Vec;

    #[test]
    fn occluder_list_detects_full_coverage() {
        let mut list = OccluderList::new();
        list.push(Rect::new(0.0, 0.0, 200.0, 200.0));
        assert!(list.is_occluded(Rect::new(20.0, 20.0, 100.0, 100.0)));
        assert!(!list.is_occluded(Rect::new(150.0, 150.0, 100.0, 100.0)));
        list.clear();
        assert!(list.is_empty());
    }

    #[test]
    fn tile_grid_tracks_swapchain_images_independently() {
        let mut grid = TileGrid::new(64, 64, 2).unwrap();
        let mut dirty = Vec::new();

        grid.begin_frame();
        grid.record_instance(Rect::new(0.0, 0.0, 16.0, 16.0), 0x1111);
        grid.diff_dirty_tiles(0, &mut dirty).unwrap();
        assert_eq!(dirty.len(), 4);

        // Image 1 has not seen this frame yet, so it still reports all 4 tiles dirty.
        grid.diff_dirty_tiles(1, &mut dirty).unwrap();
        assert_eq!(dirty.len(), 4);

        // Repeating the identical frame yields 0 dirty tiles for both images.
        grid.diff_dirty_tiles(0, &mut dirty).unwrap();
        assert_eq!(dirty, [] as [TileCoord; 0]);

        // Mutating only the top-left tile marks only (0, 0) dirty.
        grid.begin_frame();
        grid.record_instance(Rect::new(0.0, 0.0, 16.0, 16.0), 0x2222);
        grid.diff_dirty_tiles(0, &mut dirty).unwrap();
        assert_eq!(dirty, [TileCoord { x: 0, y: 0 }]);
    }
}