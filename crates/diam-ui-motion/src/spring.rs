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

//! Closed-form analytical damped harmonic spring solver (Specification Section 4.3).

#![forbid(unsafe_code)]

use crate::math::{cos, exp, sin, sqrt};

/// Maximum permitted frame delta (`50 ms`) to prevent suspend/skew explosions.
pub const MAX_DT_SECONDS: f64 = 0.05;

/// Clamps `dt` into `[0.0, MAX_DT_SECONDS]`, mapping `NaN` to `0.0`.
#[must_use]
pub const fn clamp_dt(dt: f64) -> f64 {
    if dt.is_nan() || dt < 0.0 {
        0.0
    } else if dt > MAX_DT_SECONDS {
        MAX_DT_SECONDS
    } else {
        dt
    }
}

/// Physical parameters of a damped harmonic oscillator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpringConfig {
    /// Spring stiffness `k` (N/m).
    pub stiffness: f64,
    /// Damping coefficient `c` (N·s/m).
    pub damping: f64,
    /// Mass `m` (kg).
    pub mass: f64,
}

impl SpringConfig {
    /// Snappy Fluent-style default spring.
    pub const SNAPPY: Self = Self {
        stiffness: 300.0,
        damping: 26.0,
        mass: 1.0,
    };

    /// Creates a new spring configuration.
    #[must_use]
    pub const fn new(stiffness: f64, damping: f64, mass: f64) -> Self {
        Self {
            stiffness,
            damping,
            mass,
        }
    }
}

/// Dynamic state of a single spring-driven scalar property.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpringState {
    /// Current position `x`.
    pub position: f64,
    /// Current velocity `v`.
    pub velocity: f64,
    /// Equilibrium target `x_target`.
    pub target: f64,
}

impl SpringState {
    /// Creates a new spring state.
    #[must_use]
    pub const fn new(position: f64, velocity: f64, target: f64) -> Self {
        Self {
            position,
            velocity,
            target,
        }
    }

    /// Retargets the spring while preserving its current velocity for smooth interruption.
    pub const fn retarget(&mut self, new_target: f64) {
        self.target = new_target;
    }

    /// Evaluates the exact closed-form analytical `(position, velocity)` at elapsed time `t >= 0`.
    ///
    /// Does not clamp `t`; use [`Self::step`] for per-frame clamped simulation.
    #[must_use]
    #[allow(clippy::many_single_char_names, clippy::similar_names)]
    pub fn evaluate_at(self, config: SpringConfig, t: f64) -> (f64, f64) {
        let m = config.mass.max(1e-6);
        let k = config.stiffness.max(1e-6);
        let c = config.damping.max(0.0);
        let omega0 = sqrt(k / m);
        let zeta = c / (2.0 * sqrt(k * m));
        let x0 = self.position - self.target;
        let v0 = self.velocity;

        if zeta < 1.0 - 1e-6 {
            // Underdamped (zeta < 1)
            let omega_d = omega0 * sqrt(1.0 - zeta * zeta);
            let decay = exp(-zeta * omega0 * t);
            let cos_t = cos(omega_d * t);
            let sin_t = sin(omega_d * t);
            let coeff = (v0 + zeta * omega0 * x0) / omega_d;
            let disp = decay * (x0 * cos_t + coeff * sin_t);
            let vel = decay
                * ((-zeta * omega0 * x0 + omega_d * coeff) * cos_t
                    + (-zeta * omega0 * coeff - omega_d * x0) * sin_t);
            (self.target + disp, vel)
        } else if zeta <= 1.0 + 1e-6 {
            // Critically damped (zeta == 1)
            let decay = exp(-omega0 * t);
            let b = v0 + omega0 * x0;
            let disp = (x0 + b * t) * decay;
            let vel = (b - omega0 * (x0 + b * t)) * decay;
            (self.target + disp, vel)
        } else {
            // Overdamped (zeta > 1)
            let disc = sqrt(zeta * zeta - 1.0);
            let r1 = -omega0 * (zeta - disc);
            let r2 = -omega0 * (zeta + disc);
            let c2 = (v0 - r1 * x0) / (r2 - r1);
            let c1 = x0 - c2;
            let e1 = exp(r1 * t);
            let e2 = exp(r2 * t);
            let disp = c1 * e1 + c2 * e2;
            let vel = c1 * r1 * e1 + c2 * r2 * e2;
            (self.target + disp, vel)
        }
    }

    /// Advances the spring by clamped `dt` seconds (`[0.0, 0.05]`).
    pub fn step(&mut self, config: SpringConfig, dt: f64) {
        let clamped = clamp_dt(dt);
        if clamped <= 0.0 {
            return;
        }
        let (pos, vel) = self.evaluate_at(config, clamped);
        self.position = pos;
        self.velocity = vel;
    }

    /// Returns `true` if both position error and velocity are within settling tolerances.
    #[must_use]
    pub fn is_settled(self, pos_eps: f64, vel_eps: f64) -> bool {
        (self.position - self.target).abs() <= pos_eps && self.velocity.abs() <= vel_eps
    }
}

#[cfg(test)]
mod tests {
    use super::{SpringConfig, SpringState, clamp_dt};
    use crate::math::{cos, exp, sin, sqrt};

    #[test]
    fn spec_section_12_2_underdamped_spring_vectors() {
        let cfg = SpringConfig::new(300.0, 26.0, 1.0);
        let state = SpringState::new(0.0, 500.0, 100.0);

        let omega0 = sqrt(300.0_f64);
        let zeta = 26.0_f64 / (2.0 * omega0);
        let omega_d = omega0 * sqrt(1.0 - zeta * zeta);
        let x0 = -100.0_f64;
        let v0 = 500.0_f64;

        for &t in &[0.016_f64, 0.100, 0.500, 2.000] {
            let (pos, _vel) = state.evaluate_at(cfg, t);
            let expected = 100.0
                + exp(-zeta * omega0 * t)
                    * (x0 * cos(omega_d * t)
                        + ((v0 + zeta * omega0 * x0) / omega_d) * sin(omega_d * t));
            assert!(
                (pos - expected).abs() <= 1e-5,
                "t={t}: pos={pos}, expected={expected}"
            );
        }
    }

    #[test]
    fn critically_and_overdamped_converge() {
        let crit_cfg = SpringConfig::new(100.0, 20.0, 1.0);
        let mut crit = SpringState::new(0.0, 0.0, 100.0);
        let (pos_c, _) = crit.evaluate_at(crit_cfg, 2.0);
        assert!((pos_c - 100.0).abs() < 1e-4);

        let over_cfg = SpringConfig::new(100.0, 30.0, 1.0);
        let (pos_o, _) = SpringState::new(0.0, 0.0, 100.0).evaluate_at(over_cfg, 3.0);
        assert!((pos_o - 100.0).abs() < 1e-2);

        crit.retarget(200.0);
        assert_eq!(crit.target, 200.0);
        assert_eq!(clamp_dt(3600.0), 0.05);
    }
}