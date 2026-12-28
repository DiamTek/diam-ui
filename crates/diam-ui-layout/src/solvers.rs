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

//! Built-in layout solvers: `StackPanel`, `Grid`, `DockPanel`, `Canvas`, and `WrapPanel`.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;
use diam_ui_core::{Constraints, NodeId, Point, Rect, Size};

use crate::{ArrangeCtx, LayoutSolver, MeasureCtx};

/// Primary axis orientation for linear layout panels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Orientation {
    /// Arrange children left to right.
    Horizontal,
    /// Arrange children top to bottom.
    #[default]
    Vertical,
}

/// Linear stacking layout solver (`Horizontal` or `Vertical`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StackPanel {
    /// Stacking axis.
    pub orientation: Orientation,
    /// Gap between adjacent children.
    pub spacing: f32,
    /// Default desired size assumed for leaf children during measurement.
    pub child_default_size: Size,
}

impl Default for StackPanel {
    fn default() -> Self {
        Self {
            orientation: Orientation::Vertical,
            spacing: 0.0,
            child_default_size: Size::new(40.0, 24.0),
        }
    }
}

impl LayoutSolver for StackPanel {
    fn measure(&self, ctx: &mut MeasureCtx<'_>, node: NodeId, constraints: Constraints) -> Size {
        let mut children = Vec::new();
        ctx.tree.children_into(node, &mut children);
        if children.is_empty() {
            return constraints.constrain(Size::ZERO);
        }
        let mut main_sum = 0.0_f32;
        let mut cross_max = 0.0_f32;
        for (i, _child) in children.iter().enumerate() {
            if i > 0 {
                main_sum += self.spacing.max(0.0);
            }
            let s = self.child_default_size;
            match self.orientation {
                Orientation::Horizontal => {
                    main_sum += s.width;
                    cross_max = cross_max.max(s.height);
                }
                Orientation::Vertical => {
                    main_sum += s.height;
                    cross_max = cross_max.max(s.width);
                }
            }
        }
        let desired = match self.orientation {
            Orientation::Horizontal => Size::new(main_sum, cross_max),
            Orientation::Vertical => Size::new(cross_max, main_sum),
        };
        constraints.constrain(desired)
    }

    fn arrange(&self, ctx: &mut ArrangeCtx<'_>, node: NodeId, bounds: Rect) {
        let mut children = Vec::new();
        ctx.tree.children_into(node, &mut children);
        let mut cursor = 0.0_f32;
        for (i, child) in children.into_iter().enumerate() {
            if i > 0 {
                cursor += self.spacing.max(0.0);
            }
            let rect = match self.orientation {
                Orientation::Horizontal => {
                    let w = self.child_default_size.width;
                    let r = Rect::new(bounds.x + cursor, bounds.y, w, bounds.height);
                    cursor += w;
                    r
                }
                Orientation::Vertical => {
                    let h = self.child_default_size.height;
                    let r = Rect::new(bounds.x, bounds.y + cursor, bounds.width, h);
                    cursor += h;
                    r
                }
            };
            if let Some(n) = ctx.tree.get_mut(child) {
                n.bounds = rect;
            }
        }
    }
}

/// Sizing specification for a [`Grid`] row or column track.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TrackSize {
    /// Fixed pixel extent.
    Px(f32),
    /// Content-sized automatic track.
    Auto,
    /// Proportional `*` weight track distributing remaining space.
    Star(f32),
}

/// Placement descriptor for a child inside a [`Grid`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct GridItem {
    /// Zero-based row index.
    pub row: usize,
    /// Zero-based column index.
    pub col: usize,
}

/// Row/column grid layout supporting fixed `Px`, `Auto`, and `*` `Star` tracks.
#[derive(Clone, Debug)]
pub struct Grid {
    /// Row track definitions.
    pub rows: Vec<TrackSize>,
    /// Column track definitions.
    pub cols: Vec<TrackSize>,
    /// Placement per child in child order.
    pub placements: Vec<GridItem>,
    /// Default size used for `Auto` tracks.
    pub auto_size: Size,
}

impl Grid {
    /// Resolves track sizes along a single axis for the given available extent.
    #[must_use]
    pub fn resolve_tracks(tracks: &[TrackSize], available: f32, auto_extent: f32) -> Vec<f32> {
        let mut sizes = vec![0.0_f32; tracks.len()];
        let mut used = 0.0_f32;
        let mut star_total = 0.0_f32;

        for (i, &track) in tracks.iter().enumerate() {
            match track {
                TrackSize::Px(px) => {
                    let v = px.max(0.0);
                    if let Some(dst) = sizes.get_mut(i) {
                        *dst = v;
                    }
                    used += v;
                }
                TrackSize::Auto => {
                    let v = auto_extent.max(0.0);
                    if let Some(dst) = sizes.get_mut(i) {
                        *dst = v;
                    }
                    used += v;
                }
                TrackSize::Star(w) => {
                    star_total += w.max(0.0);
                }
            }
        }

        let remaining = (available.max(0.0) - used).max(0.0);
        if star_total > 0.0 && remaining.is_finite() {
            for (i, &track) in tracks.iter().enumerate() {
                if let TrackSize::Star(w) = track
                    && let Some(dst) = sizes.get_mut(i)
                {
                    *dst = remaining * (w.max(0.0) / star_total);
                }
            }
        }
        sizes
    }
}

impl LayoutSolver for Grid {
    fn measure(&self, _ctx: &mut MeasureCtx<'_>, _node: NodeId, constraints: Constraints) -> Size {
        let col_sizes =
            Self::resolve_tracks(&self.cols, constraints.max_width, self.auto_size.width);
        let row_sizes =
            Self::resolve_tracks(&self.rows, constraints.max_height, self.auto_size.height);
        let w: f32 = col_sizes.iter().sum();
        let h: f32 = row_sizes.iter().sum();
        constraints.constrain(Size::new(w, h))
    }

    fn arrange(&self, ctx: &mut ArrangeCtx<'_>, node: NodeId, bounds: Rect) {
        let col_sizes = Self::resolve_tracks(&self.cols, bounds.width, self.auto_size.width);
        let row_sizes = Self::resolve_tracks(&self.rows, bounds.height, self.auto_size.height);

        let mut col_offsets = Vec::with_capacity(col_sizes.len());
        let mut x = bounds.x;
        for &w in &col_sizes {
            col_offsets.push(x);
            x += w;
        }
        let mut row_offsets = Vec::with_capacity(row_sizes.len());
        let mut y = bounds.y;
        for &h in &row_sizes {
            row_offsets.push(y);
            y += h;
        }

        let mut children = Vec::new();
        ctx.tree.children_into(node, &mut children);
        for (i, child) in children.into_iter().enumerate() {
            let item = self.placements.get(i).copied().unwrap_or_default();
            let cx = col_offsets.get(item.col).copied().unwrap_or(bounds.x);
            let cy = row_offsets.get(item.row).copied().unwrap_or(bounds.y);
            let cw = col_sizes.get(item.col).copied().unwrap_or(0.0);
            let rh = row_sizes.get(item.row).copied().unwrap_or(0.0);
            if let Some(n) = ctx.tree.get_mut(child) {
                n.bounds = Rect::new(cx, cy, cw, rh);
            }
        }
    }
}

/// Dock edge for a child inside a [`DockPanel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Dock {
    /// Dock to the left edge.
    #[default]
    Left,
    /// Dock to the top edge.
    Top,
    /// Dock to the right edge.
    Right,
    /// Dock to the bottom edge.
    Bottom,
}

/// Edge-docking panel solver with optional fill for the last child.
#[derive(Clone, Debug)]
pub struct DockPanel {
    /// Edge assignment per child in child order.
    pub docks: Vec<Dock>,
    /// Fixed thickness allocated to each docked edge.
    pub dock_thickness: f32,
    /// When `true`, the final child fills all remaining space.
    pub last_child_fill: bool,
}

impl Default for DockPanel {
    fn default() -> Self {
        Self {
            docks: Vec::new(),
            dock_thickness: 32.0,
            last_child_fill: true,
        }
    }
}

impl LayoutSolver for DockPanel {
    fn measure(&self, _ctx: &mut MeasureCtx<'_>, _node: NodeId, constraints: Constraints) -> Size {
        let w = if constraints.max_width.is_finite() {
            constraints.max_width
        } else {
            self.dock_thickness * 2.0
        };
        let h = if constraints.max_height.is_finite() {
            constraints.max_height
        } else {
            self.dock_thickness * 2.0
        };
        constraints.constrain(Size::new(w, h))
    }

    fn arrange(&self, ctx: &mut ArrangeCtx<'_>, node: NodeId, bounds: Rect) {
        let mut children = Vec::new();
        ctx.tree.children_into(node, &mut children);
        let mut left = bounds.x;
        let mut top = bounds.y;
        let mut right = bounds.right();
        let mut bottom = bounds.bottom();
        let count = children.len();

        for (i, child) in children.into_iter().enumerate() {
            let rect = if self.last_child_fill && i + 1 == count {
                Rect::new(left, top, (right - left).max(0.0), (bottom - top).max(0.0))
            } else {
                let dock = self.docks.get(i).copied().unwrap_or_default();
                let t = self.dock_thickness.max(0.0);
                match dock {
                    Dock::Left => {
                        let w = t.min((right - left).max(0.0));
                        let r = Rect::new(left, top, w, (bottom - top).max(0.0));
                        left += w;
                        r
                    }
                    Dock::Right => {
                        let w = t.min((right - left).max(0.0));
                        right -= w;
                        Rect::new(right, top, w, (bottom - top).max(0.0))
                    }
                    Dock::Top => {
                        let h = t.min((bottom - top).max(0.0));
                        let r = Rect::new(left, top, (right - left).max(0.0), h);
                        top += h;
                        r
                    }
                    Dock::Bottom => {
                        let h = t.min((bottom - top).max(0.0));
                        bottom -= h;
                        Rect::new(left, bottom, (right - left).max(0.0), h)
                    }
                }
            };
            if let Some(n) = ctx.tree.get_mut(child) {
                n.bounds = rect;
            }
        }
    }
}

/// Absolute position and size descriptor for a child inside a [`Canvas`].
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct CanvasItem {
    /// Local offset from the canvas origin.
    pub offset: Point,
    /// Explicit size of the child.
    pub size: Size,
}

/// Absolute positioning layout solver.
#[derive(Clone, Debug, Default)]
pub struct Canvas {
    /// Per-child placement descriptors in child order.
    pub items: Vec<CanvasItem>,
}

impl LayoutSolver for Canvas {
    fn measure(&self, _ctx: &mut MeasureCtx<'_>, _node: NodeId, constraints: Constraints) -> Size {
        let mut max_w = 0.0_f32;
        let mut max_h = 0.0_f32;
        for item in &self.items {
            max_w = max_w.max(item.offset.x + item.size.width);
            max_h = max_h.max(item.offset.y + item.size.height);
        }
        constraints.constrain(Size::new(max_w, max_h))
    }

    fn arrange(&self, ctx: &mut ArrangeCtx<'_>, node: NodeId, bounds: Rect) {
        let mut children = Vec::new();
        ctx.tree.children_into(node, &mut children);
        for (i, child) in children.into_iter().enumerate() {
            let item = self.items.get(i).copied().unwrap_or_default();
            if let Some(n) = ctx.tree.get_mut(child) {
                n.bounds = Rect::new(
                    bounds.x + item.offset.x,
                    bounds.y + item.offset.y,
                    item.size.width,
                    item.size.height,
                );
            }
        }
    }
}

/// Wrapping flow panel solver (`Horizontal` or `Vertical`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WrapPanel {
    /// Primary flow axis.
    pub orientation: Orientation,
    /// Gap between items on the same line.
    pub spacing: f32,
    /// Size of each child item.
    pub item_size: Size,
}

impl Default for WrapPanel {
    fn default() -> Self {
        Self {
            orientation: Orientation::Horizontal,
            spacing: 4.0,
            item_size: Size::new(50.0, 24.0),
        }
    }
}

impl LayoutSolver for WrapPanel {
    fn measure(&self, ctx: &mut MeasureCtx<'_>, node: NodeId, constraints: Constraints) -> Size {
        let mut children = Vec::new();
        ctx.tree.children_into(node, &mut children);
        if children.is_empty() {
            return constraints.constrain(Size::ZERO);
        }
        let max_main = match self.orientation {
            Orientation::Horizontal => constraints.max_width,
            Orientation::Vertical => constraints.max_height,
        };
        let item_main = match self.orientation {
            Orientation::Horizontal => self.item_size.width,
            Orientation::Vertical => self.item_size.height,
        };
        let item_cross = match self.orientation {
            Orientation::Horizontal => self.item_size.height,
            Orientation::Vertical => self.item_size.width,
        };

        let mut line_main = 0.0_f32;
        let mut max_line_main = 0.0_f32;
        let mut total_cross = item_cross;
        for (i, _child) in children.iter().enumerate() {
            let add = if i > 0 {
                self.spacing + item_main
            } else {
                item_main
            };
            if line_main > 0.0 && line_main + add > max_main {
                max_line_main = max_line_main.max(line_main);
                line_main = item_main;
                total_cross += self.spacing + item_cross;
            } else {
                line_main += add;
            }
        }
        max_line_main = max_line_main.max(line_main);
        let desired = match self.orientation {
            Orientation::Horizontal => Size::new(max_line_main, total_cross),
            Orientation::Vertical => Size::new(total_cross, max_line_main),
        };
        constraints.constrain(desired)
    }

    fn arrange(&self, ctx: &mut ArrangeCtx<'_>, node: NodeId, bounds: Rect) {
        let mut children = Vec::new();
        ctx.tree.children_into(node, &mut children);
        let mut main_pos = 0.0_f32;
        let mut cross_pos = 0.0_f32;
        let max_main = match self.orientation {
            Orientation::Horizontal => bounds.width,
            Orientation::Vertical => bounds.height,
        };
        let item_main = match self.orientation {
            Orientation::Horizontal => self.item_size.width,
            Orientation::Vertical => self.item_size.height,
        };
        let item_cross = match self.orientation {
            Orientation::Horizontal => self.item_size.height,
            Orientation::Vertical => self.item_size.width,
        };

        for child in children {
            if main_pos > 0.0 && main_pos + item_main > max_main {
                main_pos = 0.0;
                cross_pos += item_cross + self.spacing;
            }
            let rect = match self.orientation {
                Orientation::Horizontal => Rect::new(
                    bounds.x + main_pos,
                    bounds.y + cross_pos,
                    self.item_size.width,
                    self.item_size.height,
                ),
                Orientation::Vertical => Rect::new(
                    bounds.x + cross_pos,
                    bounds.y + main_pos,
                    self.item_size.width,
                    self.item_size.height,
                ),
            };
            if let Some(n) = ctx.tree.get_mut(child) {
                n.bounds = rect;
            }
            main_pos += item_main + self.spacing;
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::{
        Canvas, CanvasItem, Dock, DockPanel, Grid, GridItem, Orientation, StackPanel, TrackSize,
        WrapPanel,
    };
    use crate::{MeasureCache, run_arrange, run_measure};
    use alloc::vec;
    use diam_ui_core::{Constraints, NodeTree, Point, Rect, Size};

    struct Xoshiro256PlusPlus([u64; 4]);

    impl Xoshiro256PlusPlus {
        fn next_u64(&mut self) -> u64 {
            let result = (self.0[0].wrapping_add(self.0[3]))
                .rotate_left(23)
                .wrapping_add(self.0[0]);
            let t = self.0[1] << 17;
            self.0[2] ^= self.0[0];
            self.0[3] ^= self.0[1];
            self.0[1] ^= self.0[2];
            self.0[0] ^= self.0[3];
            self.0[2] ^= t;
            self.0[3] = self.0[3].rotate_left(45);
            result
        }

        fn next_f32_range(&mut self, lo: f32, hi: f32) -> f32 {
            #[allow(clippy::cast_precision_loss)]
            let unit = ((self.next_u64() >> 40) as f32) / ((1_u32 << 24) as f32);
            lo + unit * (hi - lo)
        }
    }

    #[test]
    fn stack_grid_dock_canvas_wrap_solvers() {
        let mut tree = NodeTree::new();
        let mut cache = MeasureCache::new();
        let root = tree.create_node().unwrap();
        let c1 = tree.create_node().unwrap();
        let c2 = tree.create_node().unwrap();
        tree.append_child(root, c1).unwrap();
        tree.append_child(root, c2).unwrap();

        let stack = StackPanel {
            orientation: Orientation::Vertical,
            spacing: 8.0,
            child_default_size: Size::new(100.0, 20.0),
        };
        let size = run_measure(&stack, &mut tree, &mut cache, root, Constraints::UNBOUNDED);
        assert_eq!(size, Size::new(100.0, 48.0));
        run_arrange(&stack, &mut tree, root, Rect::new(0.0, 0.0, 100.0, 48.0));
        assert_eq!(tree.get(c2).unwrap().bounds.y, 28.0);

        let grid = Grid {
            rows: vec![TrackSize::Px(20.0), TrackSize::Star(1.0)],
            cols: vec![TrackSize::Auto, TrackSize::Star(2.0)],
            placements: vec![GridItem { row: 0, col: 0 }, GridItem { row: 1, col: 1 }],
            auto_size: Size::new(30.0, 20.0),
        };
        run_arrange(&grid, &mut tree, root, Rect::new(0.0, 0.0, 130.0, 100.0));
        assert_eq!(
            tree.get(c2).unwrap().bounds,
            Rect::new(30.0, 20.0, 100.0, 80.0)
        );

        let dock = DockPanel {
            docks: vec![Dock::Top],
            dock_thickness: 24.0,
            last_child_fill: true,
        };
        run_arrange(&dock, &mut tree, root, Rect::new(0.0, 0.0, 200.0, 100.0));
        assert_eq!(
            tree.get(c2).unwrap().bounds,
            Rect::new(0.0, 24.0, 200.0, 76.0)
        );

        let canvas = Canvas {
            items: vec![CanvasItem {
                offset: Point::new(10.0, 15.0),
                size: Size::new(40.0, 30.0),
            }],
        };
        run_arrange(&canvas, &mut tree, root, Rect::new(5.0, 5.0, 200.0, 200.0));
        assert_eq!(
            tree.get(c1).unwrap().bounds,
            Rect::new(15.0, 20.0, 40.0, 30.0)
        );

        let wrap = WrapPanel {
            orientation: Orientation::Horizontal,
            spacing: 4.0,
            item_size: Size::new(60.0, 20.0),
        };
        run_arrange(&wrap, &mut tree, root, Rect::new(0.0, 0.0, 100.0, 100.0));
        assert_eq!(tree.get(c2).unwrap().bounds.y, 24.0);
    }

    #[test]
    fn property_test_measure_respects_constraints() {
        let mut rng = Xoshiro256PlusPlus([0x1234, 0x5678, 0x9ABC, 0xDEF0]);
        for _ in 0..256 {
            let mut tree = NodeTree::new();
            let mut cache = MeasureCache::new();
            let root = tree.create_node().unwrap();
            let child_count = (rng.next_u64() % 6) as usize;
            for _ in 0..child_count {
                let c = tree.create_node().unwrap();
                tree.append_child(root, c).unwrap();
            }

            let min_w = rng.next_f32_range(0.0, 100.0);
            let max_w = min_w + rng.next_f32_range(0.0, 400.0);
            let min_h = rng.next_f32_range(0.0, 100.0);
            let max_h = min_h + rng.next_f32_range(0.0, 400.0);
            let constraints = Constraints::new(min_w, max_w, min_h, max_h);

            let solver = StackPanel {
                orientation: if rng.next_u64() % 2 == 0 {
                    Orientation::Horizontal
                } else {
                    Orientation::Vertical
                },
                spacing: rng.next_f32_range(0.0, 16.0),
                child_default_size: Size::new(
                    rng.next_f32_range(1.0, 80.0),
                    rng.next_f32_range(1.0, 80.0),
                ),
            };
            let measured = run_measure(&solver, &mut tree, &mut cache, root, constraints);
            assert!(measured.width >= constraints.min_width);
            assert!(measured.width <= constraints.max_width);
            assert!(measured.height >= constraints.min_height);
            assert!(measured.height <= constraints.max_height);
        }
    }
}