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

//! Exponential gesture inertia decay (Specification Section 4.3).

#![forbid(unsafe_code)]

use crate::math::exp;

/// Exponential deceleration curve `x(t) = x0 + (v0 / lambda) * (1 - e^(-lambda * t))`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inertia {
    /// Initial position `x0`.
    pub position: f64,
    /// Initial velocity `v0`.
    pub velocity: f64,
    /// Deceleration rate `lambda > 0`.
    pub deceleration: f64,
}

impl Inertia {
    /// Creates a new inertia curve.
    #[must_use]
    pub const fn new(position: f64, velocity: f64, deceleration: f64) -> Self {
        Self {
            position,
            velocity,
            deceleration,
        }
    }

    /// Evaluates `(position, velocity)` after elapsed time `t >= 0`.
    #[must_use]
    pub fn evaluate_at(self, t: f64) -> (f64, f64) {
        let lambda = self.deceleration.max(1e-6);
        let decay = exp(-lambda * t.max(0.0));
        let pos = self.position + (self.velocity / lambda) * (1.0 - decay);
        let vel = self.velocity * decay;
        (pos, vel)
    }
}

#[cfg(test)]
mod tests {
    use super::Inertia;

    #[test]
    fn inertia_converges_to_asymptote() {
        let inertia = Inertia::new(0.0, 1000.0, 5.0);
        let (pos, vel) = inertia.evaluate_at(10.0);
        assert!((pos - 200.0).abs() < 1e-4);
        assert!(vel.abs() < 1e-4);
    }
}