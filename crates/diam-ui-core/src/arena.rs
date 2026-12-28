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

//! Generational arena with 8-byte `Copy` handles, intrusive free-list, and permanent
//! slot retirement at `u32::MAX`.

#![forbid(unsafe_code)]

use alloc::vec::Vec;
use core::mem::{align_of, size_of};

use crate::error::DiamUiError;

/// Hard capacity cap for generational arenas (`1,048,576` slots).
pub const MAX_ARENA_CAPACITY: usize = 1_048_576;

/// Eight-byte generational handle referencing a slot inside an [`Arena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct NodeId {
    /// Zero-based slot index inside the arena.
    pub index: u32,
    /// Generation counter preventing ABA use-after-free bugs.
    pub generation: u32,
}

const _: () = assert!(size_of::<NodeId>() == 8);
const _: () = assert!(align_of::<NodeId>() == 4);

impl NodeId {
    /// Constructs a handle from raw index and generation values.
    #[must_use]
    pub const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }
}

#[derive(Debug)]
enum Slot<T> {
    Occupied {
        generation: u32,
        value: T,
    },
    Vacant {
        generation: u32,
        next_free: Option<u32>,
    },
    Retired,
}

/// Contiguous generational arena backed by a flat `Vec` and intrusive free-list.
#[derive(Debug)]
pub struct Arena<T> {
    slots: Vec<Slot<T>>,
    free_head: Option<u32>,
    len: usize,
    retired_count: usize,
}

impl<T> Default for Arena<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Arena<T> {
    /// Creates an empty arena with zero initial heap allocations.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_head: None,
            len: 0,
            retired_count: 0,
        }
    }

    /// Creates an empty arena pre-allocated for `capacity` slots, clamped to [`MAX_ARENA_CAPACITY`].
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::CapacityExceeded`] if `capacity` exceeds [`MAX_ARENA_CAPACITY`],
    /// or [`DiamUiError::OutOfMemory`] if reservation fails.
    pub fn with_capacity(capacity: usize) -> Result<Self, DiamUiError> {
        if capacity > MAX_ARENA_CAPACITY {
            return Err(DiamUiError::CapacityExceeded);
        }
        let mut slots = Vec::new();
        slots
            .try_reserve(capacity)
            .map_err(|_| DiamUiError::OutOfMemory)?;
        Ok(Self {
            slots,
            free_head: None,
            len: 0,
            retired_count: 0,
        })
    }

    /// Returns the number of currently occupied slots.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no slots are currently occupied.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the number of slots permanently retired after reaching `u32::MAX`.
    #[must_use]
    pub const fn retired_count(&self) -> usize {
        self.retired_count
    }

    /// Inserts `value` and returns its generational [`NodeId`].
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::CapacityExceeded`] if the arena reaches [`MAX_ARENA_CAPACITY`],
    /// or [`DiamUiError::OutOfMemory`] if growing storage fails.
    pub fn insert(&mut self, value: T) -> Result<NodeId, DiamUiError> {
        if let Some(index) = self.free_head {
            let slot_idx = usize::try_from(index).map_err(|_| DiamUiError::CapacityExceeded)?;
            let slot = self
                .slots
                .get_mut(slot_idx)
                .ok_or(DiamUiError::InvalidHandle)?;
            match slot {
                Slot::Vacant {
                    generation,
                    next_free,
                } => {
                    let gen_val = *generation;
                    let next = *next_free;
                    *slot = Slot::Occupied {
                        generation: gen_val,
                        value,
                    };
                    self.free_head = next;
                    self.len = self.len.saturating_add(1);
                    return Ok(NodeId::new(index, gen_val));
                }
                Slot::Occupied { .. } | Slot::Retired => {
                    return Err(DiamUiError::InvalidHandle);
                }
            }
        }

        if self.slots.len() >= MAX_ARENA_CAPACITY {
            return Err(DiamUiError::CapacityExceeded);
        }
        let index = u32::try_from(self.slots.len()).map_err(|_| DiamUiError::CapacityExceeded)?;
        self.slots
            .try_reserve(1)
            .map_err(|_| DiamUiError::OutOfMemory)?;
        self.slots.push(Slot::Occupied {
            generation: 0,
            value,
        });
        self.len = self.len.saturating_add(1);
        Ok(NodeId::new(index, 0))
    }

    /// Removes the element identified by `id`, returning it if the handle is live.
    ///
    /// If the slot's generation reaches `u32::MAX`, the slot is permanently retired
    /// instead of returning to the free-list.
    pub fn remove(&mut self, id: NodeId) -> Option<T> {
        let slot_idx = usize::try_from(id.index).ok()?;
        let slot = self.slots.get_mut(slot_idx)?;
        match slot {
            Slot::Occupied { generation, .. } if *generation == id.generation => {
                let current_gen = *generation;
                let replacement = if let Some(next_gen) = current_gen.checked_add(1) {
                    let prev_head = self.free_head;
                    self.free_head = Some(id.index);
                    Slot::Vacant {
                        generation: next_gen,
                        next_free: prev_head,
                    }
                } else {
                    self.retired_count = self.retired_count.saturating_add(1);
                    Slot::Retired
                };
                let old = core::mem::replace(slot, replacement);
                self.len = self.len.saturating_sub(1);
                match old {
                    Slot::Occupied { value, .. } => Some(value),
                    Slot::Vacant { .. } | Slot::Retired => None,
                }
            }
            Slot::Occupied { .. } | Slot::Vacant { .. } | Slot::Retired => None,
        }
    }

    /// Returns a shared reference to the live element referenced by `id`.
    #[must_use]
    pub fn get(&self, id: NodeId) -> Option<&T> {
        let slot_idx = usize::try_from(id.index).ok()?;
        match self.slots.get(slot_idx)? {
            Slot::Occupied { generation, value } if *generation == id.generation => Some(value),
            Slot::Occupied { .. } | Slot::Vacant { .. } | Slot::Retired => None,
        }
    }

    /// Returns a mutable reference to the live element referenced by `id`.
    #[must_use]
    pub fn get_mut(&mut self, id: NodeId) -> Option<&mut T> {
        let slot_idx = usize::try_from(id.index).ok()?;
        match self.slots.get_mut(slot_idx)? {
            Slot::Occupied { generation, value } if *generation == id.generation => Some(value),
            Slot::Occupied { .. } | Slot::Vacant { .. } | Slot::Retired => None,
        }
    }

    /// Returns `true` if `id` currently refers to a live slot.
    #[must_use]
    pub fn contains(&self, id: NodeId) -> bool {
        self.get(id).is_some()
    }

    /// Iterates over all live `(NodeId, &T)` entries in slot order.
    pub fn iter(&self) -> impl Iterator<Item = (NodeId, &T)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| match slot {
                Slot::Occupied { generation, value } => {
                    let index = u32::try_from(idx).ok()?;
                    Some((NodeId::new(index, *generation), value))
                }
                Slot::Vacant { .. } | Slot::Retired => None,
            })
    }

    /// Iterates over all live `(NodeId, &mut T)` entries in slot order.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (NodeId, &mut T)> {
        self.slots
            .iter_mut()
            .enumerate()
            .filter_map(|(idx, slot)| match slot {
                Slot::Occupied { generation, value } => {
                    let index = u32::try_from(idx).ok()?;
                    Some((NodeId::new(index, *generation), value))
                }
                Slot::Vacant { .. } | Slot::Retired => None,
            })
    }

    /// Forces a slot's generation to `u32::MAX` for deterministic retirement testing.
    #[cfg(test)]
    pub(crate) fn set_slot_generation_for_test(&mut self, id: NodeId, new_gen: u32) -> NodeId {
        if let Some(Slot::Occupied { generation, .. }) = self.slots.get_mut(id.index as usize) {
            *generation = new_gen;
            return NodeId::new(id.index, new_gen);
        }
        id
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::{Arena, MAX_ARENA_CAPACITY, NodeId};
    use crate::error::DiamUiError;

    #[test]
    fn aba_generation_prevents_use_after_free() {
        let mut arena = Arena::new();
        let id1 = arena.insert(10_i32).unwrap();
        assert_eq!(arena.get(id1), Some(&10));
        assert_eq!(arena.remove(id1), Some(10));
        assert_eq!(arena.get(id1), None);
        assert_eq!(arena.remove(id1), None);

        let id2 = arena.insert(20_i32).unwrap();
        assert_eq!(id1.index, id2.index);
        assert_ne!(id1.generation, id2.generation);
        assert_eq!(arena.get(id1), None);
        assert_eq!(arena.get(id2), Some(&20));
    }

    #[test]
    fn retires_slot_at_u32_max() {
        let mut arena = Arena::new();
        let id = arena.insert(42_u32).unwrap();
        let maxed = arena.set_slot_generation_for_test(id, u32::MAX);
        assert_eq!(arena.remove(maxed), Some(42));
        assert_eq!(arena.retired_count(), 1);
        assert_eq!(arena.get(maxed), None);

        let next = arena.insert(99_u32).unwrap();
        assert_ne!(next.index, maxed.index);
        assert_eq!(arena.get(next), Some(&99));
    }

    #[test]
    fn rejects_over_capacity_prealloc() {
        let res: Result<Arena<u8>, DiamUiError> = Arena::with_capacity(MAX_ARENA_CAPACITY + 1);
        assert_eq!(res.unwrap_err(), DiamUiError::CapacityExceeded);
        assert_eq!(core::mem::size_of::<NodeId>(), 8);
    }
}