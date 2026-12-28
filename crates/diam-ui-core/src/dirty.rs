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

//! Bitmask tracking minimal invalidation scopes across layout, paint, compositing,
//! and backdrop caches.

#![forbid(unsafe_code)]

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign};

/// Compact invalidation bitmask stored per retained node.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct DirtyFlags(u8);

impl DirtyFlags {
    /// No invalidation flags set.
    pub const NONE: Self = Self(0);
    /// Node measure pass must be recomputed.
    pub const MEASURE: Self = Self(1 << 0);
    /// Node arrange pass must be recomputed.
    pub const ARRANGE: Self = Self(1 << 1);
    /// Node display list / paint output must be rebuilt.
    pub const PAINT: Self = Self(1 << 2);
    /// Compositor transform, opacity, or layer order changed.
    pub const COMPOSITE: Self = Self(1 << 3);
    /// Backdrop blur pyramid must be refreshed.
    pub const BACKDROP: Self = Self(1 << 4);
    /// All invalidation flags combined.
    pub const ALL: Self = Self(
        Self::MEASURE.0 | Self::ARRANGE.0 | Self::PAINT.0 | Self::COMPOSITE.0 | Self::BACKDROP.0,
    );

    /// Returns the raw bit representation.
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Returns `true` if no flags are set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` if all bits in `other` are present in `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns the union of `self` and `other`.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Inserts all bits from `other` into `self`.
    pub const fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    /// Removes all bits present in `other` from `self`.
    pub const fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }

    /// Clears all flags back to [`Self::NONE`].
    pub const fn clear(&mut self) {
        self.0 = 0;
    }
}

impl BitOr for DirtyFlags {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for DirtyFlags {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for DirtyFlags {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for DirtyFlags {
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

#[cfg(test)]
mod tests {
    use super::DirtyFlags;

    #[test]
    fn dirty_flag_operations() {
        let mut flags = DirtyFlags::NONE;
        assert!(flags.is_empty());
        flags.insert(DirtyFlags::MEASURE | DirtyFlags::PAINT);
        assert!(flags.contains(DirtyFlags::MEASURE));
        assert!(flags.contains(DirtyFlags::PAINT));
        assert!(!flags.contains(DirtyFlags::BACKDROP));
        flags.remove(DirtyFlags::MEASURE);
        assert!(!flags.contains(DirtyFlags::MEASURE));
        assert!(flags.contains(DirtyFlags::PAINT));
        flags.clear();
        assert!(flags.is_empty());
    }
}