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

//! Headless interactive primitives, `WinUI` 3 / Fluent 2 & Liquid Glass controls,
//! and `FluentTheme` optical token system for `diam-ui`.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod controls;
pub mod primitives;
pub mod theme;

pub use controls::{
    AcrylicPanel, Button, Card, CheckBox, CommandBar, ConfirmDialog, ContentDialog,
    DialogFocusTarget, Flyout, GridView, LiquidGlassCard, ListView, NavigationView, ProgressBar,
    ProgressRing, RadioButton, Slider, TextBox, ToggleSwitch, Tooltip, ViewportRange,
};
pub use primitives::{
    ButtonBase, PasswordBox, ScrollViewBase, SliderBase, TextInputBase, ToggleBase,
};
pub use theme::{
    DUITHEME_MAX_BYTES, DUITHEME_MAX_DEPTH, FluentTheme, SurfaceMaterial, ThemeMode,
    ensure_aa_contrast, parse_duitheme_json,
};