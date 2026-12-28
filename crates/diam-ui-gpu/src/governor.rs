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

//! Rolling P95 GPU frame-time governor adapting blur cadence and resolution to budget.

use diam_ui_hal::PowerState;

/// Active blur quality level managed by [`FrameGovernor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum BlurQuality {
    /// Full Dual-Kawase pyramid updated every frame.
    Full,
    /// Half-resolution blur updated every frame.
    Half,
    /// Quarter-resolution blur updated every second frame.
    Quarter,
    /// Frozen backdrop cache only (minimal GPU load).
    Frozen,
}

/// Rolling P95 frame-time governor that steps down quality after 6 consecutive frames
/// exceeding `85%` of the frame budget, and recovers after 30 healthy frames.
#[derive(Clone, Debug)]
pub struct FrameGovernor {
    budget_ms: f32,
    history: [f32; 32],
    cursor: usize,
    filled: usize,
    over_budget_streak: u32,
    under_budget_streak: u32,
    quality: BlurQuality,
}

impl FrameGovernor {
    /// Creates a new governor targeting `target_fps` (e.g. `60.0` or `120.0`).
    #[must_use]
    pub fn new(target_fps: f32) -> Self {
        let fps = target_fps.max(15.0);
        Self {
            budget_ms: 1000.0 / fps,
            history: [0.0; 32],
            cursor: 0,
            filled: 0,
            over_budget_streak: 0,
            under_budget_streak: 0,
            quality: BlurQuality::Full,
        }
    }

    /// Returns the currently selected [`BlurQuality`].
    #[must_use]
    pub const fn quality(&self) -> BlurQuality {
        self.quality
    }

    /// Records a completed frame duration in milliseconds and adjusts [`BlurQuality`] if needed.
    pub fn record_frame(&mut self, frame_ms: f32, power: PowerState) -> BlurQuality {
        if let Some(slot) = self.history.get_mut(self.cursor) {
            *slot = frame_ms.max(0.0);
        }
        self.cursor = (self.cursor + 1) % self.history.len();
        if self.filled < self.history.len() {
            self.filled += 1;
        }

        let effective_budget = match power {
            PowerState::Ac => self.budget_ms,
            PowerState::Battery => self.budget_ms * 0.75,
            PowerState::LowPower => self.budget_ms * 0.50,
        };
        let high_water = effective_budget * 0.85;
        let low_water = effective_budget * 0.45;

        if frame_ms > high_water {
            self.over_budget_streak = self.over_budget_streak.saturating_add(1);
            self.under_budget_streak = 0;
            if self.over_budget_streak >= 6 {
                self.step_down();
                self.over_budget_streak = 0;
            }
        } else if frame_ms < low_water {
            self.under_budget_streak = self.under_budget_streak.saturating_add(1);
            self.over_budget_streak = 0;
            if self.under_budget_streak >= 30 {
                self.step_up();
                self.under_budget_streak = 0;
            }
        } else {
            self.over_budget_streak = 0;
        }

        self.quality
    }

    /// Computes the P95 frame time in milliseconds across the rolling history window.
    #[must_use]
    pub fn p95_ms(&self) -> f32 {
        if self.filled == 0 {
            return 0.0;
        }
        let mut samples = Vec::with_capacity(self.filled);
        for &v in self.history.iter().take(self.filled) {
            samples.push(v);
        }
        samples.sort_by(f32::total_cmp);
        let idx = ((self.filled.saturating_mul(95)) / 100).min(self.filled - 1);
        samples.get(idx).copied().unwrap_or(0.0)
    }

    const fn step_down(&mut self) {
        self.quality = match self.quality {
            BlurQuality::Full => BlurQuality::Half,
            BlurQuality::Half => BlurQuality::Quarter,
            BlurQuality::Quarter | BlurQuality::Frozen => BlurQuality::Frozen,
        };
    }

    const fn step_up(&mut self) {
        self.quality = match self.quality {
            BlurQuality::Frozen => BlurQuality::Quarter,
            BlurQuality::Quarter => BlurQuality::Half,
            BlurQuality::Half | BlurQuality::Full => BlurQuality::Full,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::{BlurQuality, FrameGovernor};
    use diam_ui_hal::PowerState;

    #[test]
    fn governor_steps_down_after_six_over_budget_frames_and_recovers() {
        let mut gov = FrameGovernor::new(60.0); // 16.67ms budget; 85% = 14.17ms
        assert_eq!(gov.quality(), BlurQuality::Full);
        for _ in 0..6 {
            gov.record_frame(15.5, PowerState::Ac);
        }
        assert_eq!(gov.quality(), BlurQuality::Half);
        for _ in 0..30 {
            gov.record_frame(4.0, PowerState::Ac);
        }
        assert_eq!(gov.quality(), BlurQuality::Full);
        assert!(gov.p95_ms() > 0.0);
    }
}