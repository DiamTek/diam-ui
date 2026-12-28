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

//! Cross-view connected animation rectangle handoff.

#![forbid(unsafe_code)]

use diam_ui_core::Rect;

use crate::bezier::CubicBezier;

/// Interpolates a source rectangle smoothly into a destination rectangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConnectedAnimation {
    /// Origin rectangle.
    pub from: Rect,
    /// Destination rectangle.
    pub to: Rect,
    /// Easing curve driving the handoff.
    pub curve: CubicBezier,
}

impl ConnectedAnimation {
    /// Creates a new connected animation.
    #[must_use]
    pub const fn new(from: Rect, to: Rect, curve: CubicBezier) -> Self {
        Self { from, to, curve }
    }

    /// Evaluates the interpolated [`Rect`] at normalized progress `t` in `[0.0, 1.0]`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn sample(self, t: f64) -> Rect {
        let eased = self.curve.evaluate(t) as f32;
        Rect::new(
            self.from.x + (self.to.x - self.from.x) * eased,
            self.from.y + (self.to.y - self.from.y) * eased,
            self.from.width + (self.to.width - self.from.width) * eased,
            self.from.height + (self.to.height - self.from.height) * eased,
        )
    }
}