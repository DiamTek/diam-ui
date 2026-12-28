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

//! Structure-of-Arrays (`SoA`) `MotionEngine` with swap-remove slot reuse and
//! reduced-motion instant snapping.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::spring::{SpringConfig, SpringState, clamp_dt};

/// Handle identifying an active spring slot inside [`MotionEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MotionHandle(pub u64);

/// Contiguous Structure-of-Arrays pool stepping active springs with zero steady-state allocations.
#[derive(Clone, Debug, Default)]
pub struct MotionEngine {
    ids: Vec<u64>,
    positions: Vec<f64>,
    velocities: Vec<f64>,
    targets: Vec<f64>,
    stiffnesses: Vec<f64>,
    damping_values: Vec<f64>,
    masses: Vec<f64>,
    next_id: u64,
    reduced_motion: bool,
}

impl MotionEngine {
    /// Creates an empty motion engine.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            ids: Vec::new(),
            positions: Vec::new(),
            velocities: Vec::new(),
            targets: Vec::new(),
            stiffnesses: Vec::new(),
            damping_values: Vec::new(),
            masses: Vec::new(),
            next_id: 1,
            reduced_motion: false,
        }
    }

    /// Enables or disables reduced-motion mode (snaps springs immediately to targets).
    pub const fn set_reduced_motion(&mut self, enabled: bool) {
        self.reduced_motion = enabled;
    }

    /// Returns `true` when no active animations remain.
    #[must_use]
    pub fn is_idle(&self) -> bool {
        self.ids.is_empty()
    }

    /// Returns the number of active spring animations.
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.ids.len()
    }

    /// Adds a spring animation and returns its [`MotionHandle`].
    pub fn add_spring(&mut self, state: SpringState, config: SpringConfig) -> MotionHandle {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        self.ids.push(id);
        self.positions.push(if self.reduced_motion {
            state.target
        } else {
            state.position
        });
        self.velocities.push(if self.reduced_motion {
            0.0
        } else {
            state.velocity
        });
        self.targets.push(state.target);
        self.stiffnesses.push(config.stiffness);
        self.damping_values.push(config.damping);
        self.masses.push(config.mass);
        MotionHandle(id)
    }

    /// Reads the current position for `handle`, if still active.
    #[must_use]
    pub fn position(&self, handle: MotionHandle) -> Option<f64> {
        let idx = self.ids.iter().position(|&id| id == handle.0)?;
        self.positions.get(idx).copied()
    }

    /// Steps all active springs by clamped `dt` seconds and swap-removes settled entries.
    pub fn step(&mut self, dt: f64) {
        let clamped = clamp_dt(dt);
        let mut idx = 0_usize;
        while idx < self.ids.len() {
            let Some(&target) = self.targets.get(idx) else {
                break;
            };
            if self.reduced_motion {
                if let Some(p) = self.positions.get_mut(idx) {
                    *p = target;
                }
                if let Some(v) = self.velocities.get_mut(idx) {
                    *v = 0.0;
                }
                self.swap_remove(idx);
                continue;
            }

            let pos = self.positions.get(idx).copied().unwrap_or(target);
            let vel = self.velocities.get(idx).copied().unwrap_or(0.0);
            let k = self.stiffnesses.get(idx).copied().unwrap_or(300.0);
            let c = self.damping_values.get(idx).copied().unwrap_or(26.0);
            let m = self.masses.get(idx).copied().unwrap_or(1.0);

            let mut state = SpringState::new(pos, vel, target);
            state.step(SpringConfig::new(k, c, m), clamped);

            if state.is_settled(1e-3, 1e-3) {
                self.swap_remove(idx);
                continue;
            }

            if let Some(p) = self.positions.get_mut(idx) {
                *p = state.position;
            }
            if let Some(v) = self.velocities.get_mut(idx) {
                *v = state.velocity;
            }
            idx = idx.saturating_add(1);
        }
    }

    fn swap_remove(&mut self, idx: usize) {
        let _ = self.ids.swap_remove(idx);
        let _ = self.positions.swap_remove(idx);
        let _ = self.velocities.swap_remove(idx);
        let _ = self.targets.swap_remove(idx);
        let _ = self.stiffnesses.swap_remove(idx);
        let _ = self.damping_values.swap_remove(idx);
        let _ = self.masses.swap_remove(idx);
    }
}

#[cfg(test)]
mod tests {
    use super::MotionEngine;
    use crate::spring::{SpringConfig, SpringState};

    #[test]
    fn reduced_motion_snaps_and_becomes_idle() {
        let mut engine = MotionEngine::new();
        engine.set_reduced_motion(true);
        let _h = engine.add_spring(SpringState::new(0.0, 100.0, 50.0), SpringConfig::SNAPPY);
        assert!(!engine.is_idle());
        engine.step(0.016);
        assert!(engine.is_idle());
    }

    #[test]
    fn active_spring_advances_and_swap_removes_when_settled() {
        let mut engine = MotionEngine::new();
        let h = engine.add_spring(SpringState::new(0.0, 0.0, 100.0), SpringConfig::SNAPPY);
        engine.step(0.016);
        let p = engine.position(h);
        assert!(p.is_some());
        assert!(p.unwrap_or(0.0) > 0.0);
        for _ in 0..200 {
            engine.step(0.016);
        }
        assert!(engine.is_idle());
    }
}