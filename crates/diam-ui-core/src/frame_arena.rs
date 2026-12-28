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

//! Per-frame bump allocator reset to offset `0` at frame end for zero steady-state
//! heap allocations.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use crate::error::DiamUiError;

/// Initial capacity of [`FrameArena`] (`256 KiB`).
pub const INITIAL_FRAME_ARENA_CAPACITY: usize = 256 * 1024;

/// Hard maximum capacity of [`FrameArena`] (`8 MiB`).
pub const MAX_FRAME_ARENA_CAPACITY: usize = 8 * 1024 * 1024;

/// Linear bump allocator scoped to a single frame.
#[derive(Debug)]
pub struct FrameArena {
    storage: Vec<u8>,
    offset: usize,
}

impl Default for FrameArena {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameArena {
    /// Creates a new frame arena with [`INITIAL_FRAME_ARENA_CAPACITY`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            storage: vec![0_u8; INITIAL_FRAME_ARENA_CAPACITY],
            offset: 0,
        }
    }

    /// Creates a new frame arena with explicit initial capacity, capped at [`MAX_FRAME_ARENA_CAPACITY`].
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::CapacityExceeded`] if `initial_capacity` exceeds [`MAX_FRAME_ARENA_CAPACITY`],
    /// or [`DiamUiError::OutOfMemory`] if reservation fails.
    pub fn with_capacity(initial_capacity: usize) -> Result<Self, DiamUiError> {
        if initial_capacity > MAX_FRAME_ARENA_CAPACITY {
            return Err(DiamUiError::CapacityExceeded);
        }
        let mut storage = Vec::new();
        storage
            .try_reserve(initial_capacity)
            .map_err(|_| DiamUiError::OutOfMemory)?;
        storage.resize(initial_capacity, 0_u8);
        Ok(Self { storage, offset: 0 })
    }

    /// Returns the number of bytes currently allocated in this frame.
    #[must_use]
    pub const fn bytes_used(&self) -> usize {
        self.offset
    }

    /// Returns the current backing buffer capacity in bytes.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.storage.len()
    }

    /// Resets the bump cursor to `0` without freeing or reallocating backing memory.
    pub const fn reset(&mut self) {
        self.offset = 0;
    }

    /// Allocates `size` bytes aligned to `align` (must be a power of two).
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::InvalidConfig`] if `align` is not a power of two,
    /// [`DiamUiError::CapacityExceeded`] if the allocation overflows or exceeds [`MAX_FRAME_ARENA_CAPACITY`],
    /// or [`DiamUiError::OutOfMemory`] if growing storage fails.
    pub fn alloc_bytes(&mut self, size: usize, align: usize) -> Result<&mut [u8], DiamUiError> {
        if !align.is_power_of_two() {
            return Err(DiamUiError::InvalidConfig);
        }
        let mask = align.saturating_sub(1);
        let aligned = self
            .offset
            .checked_add(mask)
            .map(|v| v & !mask)
            .ok_or(DiamUiError::CapacityExceeded)?;
        let end = aligned
            .checked_add(size)
            .ok_or(DiamUiError::CapacityExceeded)?;

        if end > self.storage.len() {
            self.grow_to(end)?;
        }

        self.offset = end;
        self.storage
            .get_mut(aligned..end)
            .ok_or(DiamUiError::CapacityExceeded)
    }

    /// Copies raw bytes into an aligned region inside the frame arena.
    ///
    /// # Errors
    ///
    /// Returns any error produced by [`FrameArena::alloc_bytes`].
    pub fn alloc_copy(&mut self, src: &[u8], align: usize) -> Result<&mut [u8], DiamUiError> {
        let slot = self.alloc_bytes(src.len(), align)?;
        slot.copy_from_slice(src);
        Ok(slot)
    }

    fn grow_to(&mut self, min_len: usize) -> Result<(), DiamUiError> {
        if min_len > MAX_FRAME_ARENA_CAPACITY {
            return Err(DiamUiError::CapacityExceeded);
        }
        let mut new_cap = if self.storage.is_empty() {
            INITIAL_FRAME_ARENA_CAPACITY.min(MAX_FRAME_ARENA_CAPACITY)
        } else {
            self.storage.len()
        };
        while new_cap < min_len {
            new_cap = new_cap
                .checked_mul(2)
                .unwrap_or(MAX_FRAME_ARENA_CAPACITY)
                .min(MAX_FRAME_ARENA_CAPACITY);
            if new_cap == MAX_FRAME_ARENA_CAPACITY && new_cap < min_len {
                return Err(DiamUiError::CapacityExceeded);
            }
        }
        let additional = new_cap.saturating_sub(self.storage.len());
        self.storage
            .try_reserve(additional)
            .map_err(|_| DiamUiError::OutOfMemory)?;
        self.storage.resize(new_cap, 0_u8);
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::{FrameArena, INITIAL_FRAME_ARENA_CAPACITY, MAX_FRAME_ARENA_CAPACITY};
    use crate::error::DiamUiError;

    #[test]
    fn reset_reuses_capacity_without_realloc() {
        let mut arena = FrameArena::new();
        assert_eq!(arena.capacity(), INITIAL_FRAME_ARENA_CAPACITY);

        let a = arena.alloc_copy(b"diam-ui", 16).unwrap();
        assert_eq!(a, b"diam-ui");
        assert!(arena.bytes_used() >= 7);

        let cap_before = arena.capacity();
        arena.reset();
        assert_eq!(arena.bytes_used(), 0);
        assert_eq!(arena.capacity(), cap_before);

        let b = arena.alloc_bytes(64, 16).unwrap();
        assert_eq!(b.len(), 64);
        assert_eq!(arena.capacity(), cap_before);
    }

    #[test]
    fn enforces_max_capacity() {
        let mut arena = FrameArena::with_capacity(64).unwrap();
        let err = arena.alloc_bytes(MAX_FRAME_ARENA_CAPACITY + 1, 8);
        assert_eq!(err.unwrap_err(), DiamUiError::CapacityExceeded);
    }
}