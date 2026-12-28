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

//! Zero-dependency `#![no_std]` 2-pass measure/arrange layout engine for `diam-ui`.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod solvers;

use alloc::vec::Vec;
use diam_ui_core::{Constraints, DirtyFlags, NodeId, NodeTree, Rect, Size};

pub use solvers::{
    Canvas, CanvasItem, Dock, DockPanel, Grid, GridItem, Orientation, StackPanel, TrackSize,
    WrapPanel,
};

/// Single-entry `(Constraints, Size)` measure cache keyed by `NodeId.index`.
#[derive(Clone, Debug, Default)]
pub struct MeasureCache {
    entries: Vec<Option<(Constraints, Size)>>,
}

impl MeasureCache {
    /// Creates an empty measure cache.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Returns the cached size if `node` was measured with identical `constraints`.
    #[must_use]
    pub fn get(&self, node: NodeId, constraints: Constraints) -> Option<Size> {
        let idx = usize::try_from(node.index).ok()?;
        let (cached_c, cached_s) = self.entries.get(idx).copied().flatten()?;
        if cached_c == constraints {
            Some(cached_s)
        } else {
            None
        }
    }

    /// Stores `(constraints, size)` for `node`.
    pub fn set(&mut self, node: NodeId, constraints: Constraints, size: Size) {
        let Ok(idx) = usize::try_from(node.index) else {
            return;
        };
        if idx >= self.entries.len() {
            self.entries.resize(idx.saturating_add(1), None);
        }
        if let Some(slot) = self.entries.get_mut(idx) {
            *slot = Some((constraints, size));
        }
    }

    /// Clears the cached measurement for `node`.
    pub fn invalidate(&mut self, node: NodeId) {
        if let Ok(idx) = usize::try_from(node.index)
            && let Some(slot) = self.entries.get_mut(idx)
        {
            *slot = None;
        }
    }
}

/// Context passed to [`LayoutSolver::measure`].
pub struct MeasureCtx<'a> {
    /// Retained UI node tree.
    pub tree: &'a mut NodeTree,
    /// Per-node 1-entry measure cache.
    pub cache: &'a mut MeasureCache,
}

/// Context passed to [`LayoutSolver::arrange`].
pub struct ArrangeCtx<'a> {
    /// Retained UI node tree.
    pub tree: &'a mut NodeTree,
}

/// Two-pass `WinUI` 3 constraint layout solver contract.
pub trait LayoutSolver {
    /// Computes the desired size of `node` given `constraints`.
    fn measure(&self, ctx: &mut MeasureCtx<'_>, node: NodeId, constraints: Constraints) -> Size;

    /// Assigns final layout rectangles to `node` and its children within `bounds`.
    fn arrange(&self, ctx: &mut ArrangeCtx<'_>, node: NodeId, bounds: Rect);
}

/// Runs a pruned measure pass honoring `DirtyFlags::MEASURE` and [`MeasureCache`].
pub fn run_measure<S: LayoutSolver>(
    solver: &S,
    tree: &mut NodeTree,
    cache: &mut MeasureCache,
    node: NodeId,
    constraints: Constraints,
) -> Size {
    let is_dirty = tree
        .get(node)
        .is_none_or(|n| n.dirty.contains(DirtyFlags::MEASURE));
    if !is_dirty && let Some(cached) = cache.get(node, constraints) {
        return cached;
    }
    let mut ctx = MeasureCtx { tree, cache };
    let measured = constraints.constrain(solver.measure(&mut ctx, node, constraints));
    ctx.cache.set(node, constraints, measured);
    if let Some(n) = ctx.tree.get_mut(node) {
        n.dirty.remove(DirtyFlags::MEASURE);
    }
    measured
}

/// Runs a pruned arrange pass honoring `DirtyFlags::ARRANGE`.
pub fn run_arrange<S: LayoutSolver>(solver: &S, tree: &mut NodeTree, node: NodeId, bounds: Rect) {
    let is_dirty = tree
        .get(node)
        .is_none_or(|n| n.dirty.contains(DirtyFlags::ARRANGE));
    if !is_dirty && tree.get(node).is_some_and(|n| n.bounds == bounds) {
        return;
    }
    if let Some(n) = tree.get_mut(node) {
        n.bounds = bounds;
    }
    let mut ctx = ArrangeCtx { tree };
    solver.arrange(&mut ctx, node, bounds);
    if let Some(n) = ctx.tree.get_mut(node) {
        n.dirty.remove(DirtyFlags::ARRANGE);
    }
}