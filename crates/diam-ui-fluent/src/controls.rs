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

//! `WinUI` 3 / Fluent 2 & Liquid Glass control descriptors, non-recursive glass
//! stacking enforcement, destructive confirm-dialog focus guards, and $O(1)$
//! virtualized `ListView` / `GridView` windowing.

use alloc::string::String;
use core::ops::Range;

use crate::primitives::{ButtonBase, SliderBase, TextInputBase, ToggleBase};
use crate::theme::SurfaceMaterial;

/// Navigation sidebar control.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NavigationView {
    /// Active selected pane index.
    pub selected_index: usize,
    /// `true` when the sidebar is expanded.
    pub expanded: bool,
}

/// Push button control.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Button {
    /// Visible label.
    pub label: String,
    /// Headless press state.
    pub state: ButtonBase,
}

/// Toggle switch control.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToggleSwitch {
    /// Visible label.
    pub label: String,
    /// Headless toggle state.
    pub state: ToggleBase,
}

/// Checkbox control.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckBox {
    /// Visible label.
    pub label: String,
    /// Headless toggle state.
    pub state: ToggleBase,
}

/// Radio button control.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RadioButton {
    /// Visible label.
    pub label: String,
    /// Group identifier.
    pub group_id: u32,
    /// Whether this radio button is selected.
    pub selected: bool,
}

/// Slider control.
#[derive(Clone, Debug, PartialEq)]
pub struct Slider {
    /// Accessible label.
    pub label: String,
    /// Headless range state.
    pub state: SliderBase,
}

/// Single-line or multi-line text input control.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextBox {
    /// Placeholder hint when empty.
    pub placeholder: String,
    /// Headless text buffer state.
    pub state: TextInputBase,
}

/// Determinate or indeterminate horizontal progress bar.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProgressBar {
    /// Normalized progress in `[0.0, 1.0]`.
    pub value: f32,
    /// `true` when progress is indeterminate.
    pub indeterminate: bool,
}

/// Circular progress ring indicator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProgressRing {
    /// `true` when actively spinning.
    pub active: bool,
    /// Normalized progress in `[0.0, 1.0]` when determinate.
    pub value: f32,
}

/// Elevated content card.
#[derive(Clone, Debug, PartialEq)]
pub struct Card {
    /// Corner radius in logical pixels.
    pub corner_radius: f32,
    /// Surface material.
    pub material: SurfaceMaterial,
}

impl Card {
    /// Returns the canonical GPU `material_kind` identifier for this card.
    #[must_use]
    pub const fn material_kind(&self) -> u32 {
        self.material.material_kind()
    }
}

/// Flat 4-layer Fluent 2 Acrylic panel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcrylicPanel {
    /// Tint opacity in `[0.0, 1.0]`.
    pub tint_opacity: f32,
    /// Corner radius in logical pixels.
    pub corner_radius: f32,
}

impl AcrylicPanel {
    /// Returns the canonical GPU `material_kind` identifier (`MATERIAL_ACRYLIC = 2`).
    #[must_use]
    pub const fn material_kind(&self) -> u32 {
        diam_ui_core::gpu_types::MATERIAL_ACRYLIC
    }
}

/// Refractive hollow-rim Liquid Glass card enforcing non-recursive glass-on-glass
/// stacking: nested cards automatically fall back to [`SurfaceMaterial::Acrylic`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiquidGlassCard {
    /// Effective material after checking nesting depth.
    pub effective_material: SurfaceMaterial,
    /// Refractive rim width in logical pixels.
    pub rim_width: f32,
}

impl LiquidGlassCard {
    /// Constructs a [`LiquidGlassCard`], downgrading nested glass-on-glass cards
    /// (`nested_inside_glass == true`) to [`SurfaceMaterial::Acrylic`].
    #[must_use]
    pub const fn new(nested_inside_glass: bool, rim_width: f32) -> Self {
        let effective_material = if nested_inside_glass {
            SurfaceMaterial::Acrylic
        } else {
            SurfaceMaterial::LiquidGlass
        };
        Self {
            effective_material,
            rim_width,
        }
    }

    /// Returns the canonical GPU `material_kind` identifier for the effective material.
    #[must_use]
    pub const fn material_kind(&self) -> u32 {
        self.effective_material.material_kind()
    }
}

/// Command bar action strip.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CommandBar {
    /// Number of primary actions visible.
    pub primary_count: usize,
}

/// Anchored transient flyout overlay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Flyout {
    /// `true` when open.
    pub open: bool,
}

/// Hover/focus tooltip descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tooltip {
    /// Tooltip body text.
    pub text: String,
}

/// Modal content dialog.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContentDialog {
    /// Dialog heading.
    pub title: String,
    /// Primary button label.
    pub primary_label: String,
    /// Cancel/close button label.
    pub close_label: String,
}

/// Initial focus target inside a [`ConfirmDialog`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DialogFocusTarget {
    /// Safe cancel/dismiss button (default for destructive confirmations).
    Cancel,
    /// Confirm button (only permitted for non-destructive confirmations).
    Confirm,
}

/// Destructive-aware confirmation dialog enforcing mandatory non-default focus
/// on destructive actions (Spec Section 5.6).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfirmDialog {
    /// Dialog heading.
    pub title: String,
    /// `true` when confirming triggers an irreversible/destructive action.
    pub destructive: bool,
    /// Guaranteed safe initial focus target.
    pub initial_focus: DialogFocusTarget,
}

impl ConfirmDialog {
    /// Creates a [`ConfirmDialog`], forcing [`DialogFocusTarget::Cancel`] whenever
    /// `destructive` is `true`.
    #[must_use]
    pub const fn new(title: String, destructive: bool) -> Self {
        let initial_focus = if destructive {
            DialogFocusTarget::Cancel
        } else {
            DialogFocusTarget::Confirm
        };
        Self {
            title,
            destructive,
            initial_focus,
        }
    }
}

/// Visible index window returned by $O(1)$ virtualization calculations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewportRange {
    /// Half-open visible item range including overscan.
    pub indices: Range<usize>,
}

/// Virtualized vertical list view computing visible indices in $O(1)$ time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ListView {
    /// Total logical item count.
    pub item_count: usize,
    /// Fixed row height in logical pixels.
    pub item_height: f32,
    /// Overscan item count added above and below the viewport.
    pub overscan: usize,
}

impl ListView {
    /// Computes the visible item range for the given scroll offset and viewport height in $O(1)$.
    #[must_use]
    pub fn visible_range(&self, scroll_y: f32, viewport_height: f32) -> ViewportRange {
        if self.item_count == 0 || self.item_height <= f32::EPSILON || viewport_height <= 0.0 {
            return ViewportRange { indices: 0..0 };
        }
        let safe_y = if scroll_y.is_finite() {
            scroll_y.max(0.0)
        } else {
            0.0
        };
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let first = (safe_y / self.item_height) as usize;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let visible = ((viewport_height / self.item_height) as usize).saturating_add(1);
        let start = first.saturating_sub(self.overscan).min(self.item_count);
        let end = first
            .saturating_add(visible)
            .saturating_add(self.overscan)
            .min(self.item_count);
        ViewportRange {
            indices: start..end,
        }
    }
}

/// Virtualized uniform grid view computing visible indices in $O(1)$ time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridView {
    /// Total logical item count.
    pub item_count: usize,
    /// Number of columns per row.
    pub columns: usize,
    /// Fixed row height in logical pixels.
    pub row_height: f32,
}

impl GridView {
    /// Computes the visible item range for the given scroll offset and viewport height in $O(1)$.
    #[must_use]
    pub fn visible_range(&self, scroll_y: f32, viewport_height: f32) -> ViewportRange {
        if self.item_count == 0 || self.columns == 0 || self.row_height <= f32::EPSILON {
            return ViewportRange { indices: 0..0 };
        }
        let list = ListView {
            item_count: self.item_count.div_ceil(self.columns),
            item_height: self.row_height,
            overscan: 1,
        };
        let rows = list.visible_range(scroll_y, viewport_height);
        let start = rows
            .indices
            .start
            .saturating_mul(self.columns)
            .min(self.item_count);
        let end = rows
            .indices
            .end
            .saturating_mul(self.columns)
            .min(self.item_count);
        ViewportRange {
            indices: start..end,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ConfirmDialog, DialogFocusTarget, LiquidGlassCard, ListView};
    use crate::theme::SurfaceMaterial;
    use alloc::string::String;

    #[test]
    fn confirm_dialog_forces_cancel_focus_on_destructive_actions() {
        let destructive = ConfirmDialog::new(String::from("Delete file?"), true);
        assert_eq!(destructive.initial_focus, DialogFocusTarget::Cancel);
        let safe = ConfirmDialog::new(String::from("Save changes?"), false);
        assert_eq!(safe.initial_focus, DialogFocusTarget::Confirm);
    }

    #[test]
    fn liquid_glass_card_forbids_recursive_glass_stacking() {
        use diam_ui_core::gpu_types::{MATERIAL_ACRYLIC, MATERIAL_LIQUID_GLASS};
        let root = LiquidGlassCard::new(false, 12.0);
        assert_eq!(root.effective_material, SurfaceMaterial::LiquidGlass);
        assert_eq!(root.material_kind(), MATERIAL_LIQUID_GLASS);
        let nested = LiquidGlassCard::new(true, 12.0);
        assert_eq!(nested.effective_material, SurfaceMaterial::Acrylic);
        assert_eq!(nested.material_kind(), MATERIAL_ACRYLIC);
    }

    #[test]
    fn list_view_windowing_handles_one_million_rows_in_o1() {
        let list = ListView {
            item_count: 1_000_000,
            item_height: 40.0,
            overscan: 2,
        };
        let range = list.visible_range(20_000.0, 400.0);
        assert_eq!(range.indices, 498..513);
    }
}