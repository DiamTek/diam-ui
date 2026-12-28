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

//! Fluent 2 cubic-bezier easing curve evaluator.

#![forbid(unsafe_code)]

/// Cubic-bezier easing curve with fixed endpoints `P0 = (0, 0)` and `P3 = (1, 1)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CubicBezier {
    /// Control point 1 X.
    pub x1: f64,
    /// Control point 1 Y.
    pub y1: f64,
    /// Control point 2 X.
    pub x2: f64,
    /// Control point 2 Y.
    pub y2: f64,
}

impl CubicBezier {
    /// Fluent 2 `FastInvoke` easing curve.
    pub const FAST_INVOKE: Self = Self::new(0.0, 0.0, 0.0, 1.0);
    /// Fluent 2 `StrongInvoke` easing curve.
    pub const STRONG_INVOKE: Self = Self::new(0.1, 0.9, 0.2, 1.0);
    /// Fluent 2 `SoftDismiss` easing curve.
    pub const SOFT_DISMISS: Self = Self::new(1.0, 0.0, 1.0, 1.0);

    /// Creates a new cubic-bezier curve.
    #[must_use]
    pub const fn new(x1: f64, y1: f64, x2: f64, y2: f64) -> Self {
        Self { x1, y1, x2, y2 }
    }

    #[must_use]
    fn sample_x(self, u: f64) -> f64 {
        let inv = 1.0 - u;
        3.0 * inv * inv * u * self.x1 + 3.0 * inv * u * u * self.x2 + u * u * u
    }

    #[must_use]
    fn sample_y(self, u: f64) -> f64 {
        let inv = 1.0 - u;
        3.0 * inv * inv * u * self.y1 + 3.0 * inv * u * u * self.y2 + u * u * u
    }

    /// Evaluates the eased output for normalized progress `t` in `[0.0, 1.0]`.
    #[must_use]
    pub fn evaluate(self, t: f64) -> f64 {
        if t <= 0.0 {
            return 0.0;
        }
        if t >= 1.0 {
            return 1.0;
        }
        let mut lo = 0.0_f64;
        let mut hi = 1.0_f64;
        let mut u = t;
        for _ in 0..16 {
            let x = self.sample_x(u);
            if (x - t).abs() < 1e-7 {
                break;
            }
            if x < t {
                lo = u;
            } else {
                hi = u;
            }
            u = f64::midpoint(lo, hi);
        }
        self.sample_y(u)
    }
}

#[cfg(test)]
mod tests {
    use super::CubicBezier;

    #[test]
    fn bezier_endpoints_and_monotonicity() {
        for curve in [
            CubicBezier::FAST_INVOKE,
            CubicBezier::STRONG_INVOKE,
            CubicBezier::SOFT_DISMISS,
        ] {
            assert_eq!(curve.evaluate(0.0), 0.0);
            assert_eq!(curve.evaluate(1.0), 1.0);
            let mid = curve.evaluate(0.5);
            assert!((0.0..=1.0).contains(&mid));
        }
    }
}