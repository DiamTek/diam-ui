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

//! Scene optimizer: front-to-back opaque sorting, CPU occluder rejection,
//! 9-slice hollow-rim Liquid Glass splitting, and frozen backdrop cache keying.

use diam_ui_core::cull::OccluderList;
use diam_ui_core::geometry::Rect;
use diam_ui_core::gpu_types::UiInstance;

/// Split geometry for a Liquid Glass card: flat interior quad plus refractive outer rim.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HollowRimSplit {
    /// Flat non-refractive inner core rectangle.
    pub interior: Rect,
    /// Outer refractive rim thickness in pixels (`8..=16`).
    pub rim_width: f32,
}

impl HollowRimSplit {
    /// Splits `card` into a flat interior core and a hollow refractive rim of width `rim_width`.
    #[must_use]
    pub fn split(card: Rect, rim_width: f32) -> Self {
        let clamped = rim_width.clamp(0.0, (card.width.min(card.height) * 0.5).max(0.0));
        let interior = Rect::new(
            card.x + clamped,
            card.y + clamped,
            (card.width - clamped * 2.0).max(0.0),
            (card.height - clamped * 2.0).max(0.0),
        );
        Self {
            interior,
            rim_width: clamped,
        }
    }

    /// Fraction of card area moved off the expensive refractive rim shader onto the flat interior path.
    #[must_use]
    pub fn interior_area_ratio(self, card: Rect) -> f32 {
        let total = card.width * card.height;
        if total <= 0.0 {
            return 0.0;
        }
        (self.interior.width * self.interior.height / total).clamp(0.0, 1.0)
    }
}

/// Output of [`SceneOptimizer::optimize`].
#[derive(Clone, Debug, Default)]
pub struct OptimizedFrame {
    /// Front-to-back sorted visible opaque panels.
    pub opaque: Vec<UiInstance>,
    /// Number of instances rejected by CPU Early-Z occluder culling.
    pub culled_count: usize,
}

/// Stateful scene optimizer reusing occluder buffers across frames.
#[derive(Clone, Debug, Default)]
pub struct SceneOptimizer {
    occluders: OccluderList,
    last_backdrop_hash: u64,
}

impl SceneOptimizer {
    /// Creates an empty optimizer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sorts `instances` front-to-back by depth and rejects fully occluded rects.
    pub fn optimize(&mut self, instances: &[UiInstance]) -> OptimizedFrame {
        self.occluders.clear();
        let mut sorted: Vec<UiInstance> = instances.to_vec();
        // Higher low-16-bit depth = closer to camera (front-to-back).
        sorted.sort_by(|a, b| {
            let da = a.depth_and_rim & 0xFFFF;
            let db = b.depth_and_rim & 0xFFFF;
            db.cmp(&da)
        });

        let mut opaque = Vec::with_capacity(sorted.len());
        let mut culled_count = 0_usize;
        for inst in sorted {
            let rect = Rect::new(
                inst.bounds[0],
                inst.bounds[1],
                inst.bounds[2],
                inst.bounds[3],
            );
            if self.occluders.is_occluded(rect) {
                culled_count = culled_count.saturating_add(1);
                continue;
            }
            if inst.tint_rgba[3] >= 0.999
                && inst.corner_radii[0] <= 0.0
                && inst.corner_radii[1] <= 0.0
                && inst.corner_radii[2] <= 0.0
                && inst.corner_radii[3] <= 0.0
            {
                self.occluders.push(rect);
            }
            opaque.push(inst);
        }

        OptimizedFrame {
            opaque,
            culled_count,
        }
    }

    /// Returns `true` when the backdrop content hash changed and the blur pyramid must re-run.
    pub fn backdrop_needs_blur(&mut self, content_hash: u64) -> bool {
        if self.last_backdrop_hash == content_hash {
            return false;
        }
        self.last_backdrop_hash = content_hash;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::{HollowRimSplit, SceneOptimizer};
    use diam_ui_core::geometry::Rect;
    use diam_ui_core::gpu_types::UiInstance;

    #[test]
    fn hollow_rim_split_offloads_majority_of_large_card_area() {
        let card = Rect::new(0.0, 0.0, 400.0, 300.0);
        let split = HollowRimSplit::split(card, 12.0);
        assert!(split.interior_area_ratio(card) > 0.85);
    }

    #[test]
    fn optimizer_culls_fully_occluded_back_panel() {
        let mut opt = SceneOptimizer::new();
        let front = UiInstance {
            bounds: [0.0, 0.0, 200.0, 200.0],
            tint_rgba: [0.1, 0.1, 0.1, 1.0],
            depth_and_rim: 10,
            ..UiInstance::default()
        };
        let back = UiInstance {
            bounds: [20.0, 20.0, 80.0, 80.0],
            tint_rgba: [0.5, 0.5, 0.5, 1.0],
            depth_and_rim: 2,
            ..UiInstance::default()
        };
        let out = opt.optimize(&[back, front]);
        assert_eq!(out.culled_count, 1);
        assert_eq!(out.opaque.len(), 1);
        assert!(opt.backdrop_needs_blur(42));
        assert!(!opt.backdrop_needs_blur(42));
    }
}