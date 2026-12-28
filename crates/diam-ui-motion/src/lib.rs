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

//! Zero-dependency `#![no_std]` compositor motion engine for `diam-ui`.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod bezier;
pub mod connected;
pub mod engine;
pub mod inertia;
pub mod math;
pub mod spring;

pub use bezier::CubicBezier;
pub use connected::ConnectedAnimation;
pub use engine::{MotionEngine, MotionHandle};
pub use inertia::Inertia;
pub use spring::{MAX_DT_SECONDS, SpringConfig, SpringState, clamp_dt};