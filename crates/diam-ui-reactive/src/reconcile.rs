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

//! Conditional rendering (`Show`) and keyed list reconciliation helpers.

#![forbid(unsafe_code)]

use alloc::vec::Vec;
use core::hash::Hash;

/// Conditional view helper returning `when_true()` when `condition` is `true`,
/// otherwise `when_false()`.
#[allow(non_snake_case)]
#[must_use]
pub fn Show<T, F, G>(condition: bool, when_true: F, when_false: G) -> T
where
    F: FnOnce() -> T,
    G: FnOnce() -> T,
{
    if condition { when_true() } else { when_false() }
}

/// Keyed list entry pairing a stable key with its retained state.
pub type KeyedItem<K, S> = (K, S);

/// Reconciles `existing` against `new_keys`, preserving state for matching keys,
/// dropping removed keys, and constructing state for newly added keys.
pub fn reconcile_keyed<K, S, F>(existing: &mut Vec<KeyedItem<K, S>>, new_keys: &[K], mut create: F)
where
    K: Eq + Hash + Clone,
    F: FnMut(&K) -> S,
{
    let mut old = core::mem::take(existing);
    existing.reserve(new_keys.len());
    for key in new_keys {
        if let Some(pos) = old.iter().position(|(k, _)| k == key) {
            let item = old.swap_remove(pos);
            existing.push(item);
        } else {
            let state = create(key);
            existing.push((key.clone(), state));
        }
    }
}