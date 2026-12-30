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

//! Public umbrella facade, `App` lifecycle builder, configuration precedence,
//! `DoctorReport`, and `FlightRecorder` for `diam-ui`.

#![forbid(unsafe_code)]

pub use diam_ui_core as core;
pub use diam_ui_fluent as fluent;
pub use diam_ui_gpu as gpu;
pub use diam_ui_hal as hal;
pub use diam_ui_layout as layout;
pub use diam_ui_motion as motion;
pub use diam_ui_reactive as reactive;
pub use diam_ui_sw as sw;
pub use diam_ui_text as text;

pub mod app;

pub use app::{
    App, AppConfig, DoctorReport, EmbeddedFrameInput, EmbeddedFrameOutput,
    FLIGHT_RECORDER_CAPACITY, FlightFrame, FlightRecorder, InteractiveWindowControl,
};

/// Commonly used types and traits re-exported for ergonomic imports.
pub mod prelude {
    pub use crate::app::{App, AppConfig, DoctorReport, EmbeddedFrameInput, EmbeddedFrameOutput};
    pub use diam_ui_core::error::DiamUiError;
    pub use diam_ui_core::geometry::{Color, Constraints, Point, Rect, Size};
    pub use diam_ui_core::gpu_types::{
        MATERIAL_ACRYLIC, MATERIAL_LIQUID_GLASS, MATERIAL_MICA, MATERIAL_SOLID,
    };
    pub use diam_ui_fluent::{FluentTheme, SurfaceMaterial, ThemeMode};
    pub use diam_ui_gpu::HardwareTier;
    pub use diam_ui_hal::{BackdropMode, PowerState};
}