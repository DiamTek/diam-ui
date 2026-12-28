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

//! Headless interactive primitives including `PasswordBox` backed by `SensitiveBuffer`.

use alloc::string::String;
use diam_ui_core::error::DiamUiError;
use diam_ui_core::sensitive::SensitiveBuffer;

/// Headless press/cancel state machine for buttons.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ButtonBase {
    /// `true` while a pointer press is captured inside bounds.
    pub pressed: bool,
    /// `true` when the button cannot be invoked.
    pub disabled: bool,
}

impl ButtonBase {
    /// Handles pointer down; ignores input when disabled.
    pub const fn pointer_down(&mut self) {
        if !self.disabled {
            self.pressed = true;
        }
    }

    /// Cancels an active press (e.g. pointer dragged out or scroll started).
    pub const fn pointer_cancel(&mut self) {
        self.pressed = false;
    }

    /// Handles pointer up; returns `true` only if a click should commit.
    pub const fn pointer_up(&mut self, inside_bounds: bool) -> bool {
        let should_commit = self.pressed && inside_bounds && !self.disabled;
        self.pressed = false;
        should_commit
    }
}

/// Headless boolean toggle primitive (`ToggleSwitch`, `CheckBox`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ToggleBase {
    /// Current toggled state.
    pub checked: bool,
    /// `true` when interaction is disabled.
    pub disabled: bool,
}

impl ToggleBase {
    /// Flips `checked` when enabled and returns the new value.
    pub const fn toggle(&mut self) -> bool {
        if !self.disabled {
            self.checked = !self.checked;
        }
        self.checked
    }
}

/// Headless bounded range slider primitive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SliderBase {
    /// Minimum value.
    pub min: f32,
    /// Maximum value.
    pub max: f32,
    /// Current clamped value.
    pub value: f32,
}

impl SliderBase {
    /// Creates a new slider with clamped initial value.
    #[must_use]
    pub fn new(min: f32, max: f32, value: f32) -> Self {
        let hi = if max < min { min } else { max };
        Self {
            min,
            max: hi,
            value: value.clamp(min, hi),
        }
    }

    /// Sets the slider value clamped to `[min, max]`.
    pub fn set_value(&mut self, value: f32) {
        if value.is_finite() {
            self.value = value.clamp(self.min, self.max);
        }
    }

    /// Returns the normalized progress fraction in `[0.0, 1.0]`.
    #[must_use]
    pub fn normalized(&self) -> f32 {
        let span = self.max - self.min;
        if span <= f32::EPSILON {
            0.0
        } else {
            ((self.value - self.min) / span).clamp(0.0, 1.0)
        }
    }
}

/// Headless text input state with byte-safe cursor movement.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TextInputBase {
    /// UTF-8 buffer.
    pub text: String,
    /// Cursor byte offset (always on a UTF-8 char boundary).
    pub cursor: usize,
}

impl TextInputBase {
    /// Inserts a UTF-8 string slice at the cursor and advances the cursor.
    pub fn insert(&mut self, s: &str) {
        if self.cursor <= self.text.len() && self.text.is_char_boundary(self.cursor) {
            self.text.insert_str(self.cursor, s);
            self.cursor = self.cursor.saturating_add(s.len());
        }
    }

    /// Deletes the previous Unicode scalar value before the cursor.
    pub fn backspace(&mut self) {
        if self.cursor == 0 || self.cursor > self.text.len() {
            return;
        }
        if let Some(prefix) = self.text.get(..self.cursor)
            && let Some((idx, _)) = prefix.char_indices().next_back()
        {
            self.text.replace_range(idx..self.cursor, "");
            self.cursor = idx;
        }
    }
}

/// Masked password input backed by [`SensitiveBuffer`] with volatile scrubbing and
/// redacted `Debug` output.
pub struct PasswordBox {
    buffer: SensitiveBuffer,
}

impl core::fmt::Debug for PasswordBox {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("PasswordBox([REDACTED])")
    }
}

impl PasswordBox {
    /// Creates an empty [`PasswordBox`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            buffer: SensitiveBuffer::new(),
        }
    }

    /// Appends UTF-8 secret bytes to the underlying [`SensitiveBuffer`].
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::SensitiveCapacityExceeded`] if the buffer cap is exceeded.
    pub fn push_str(&mut self, s: &str) -> Result<(), DiamUiError> {
        self.buffer.push_slice(s.as_bytes())
    }

    /// Scrubs all stored secret bytes via volatile zeroization.
    pub fn clear(&mut self) {
        self.buffer.clear();
    }

    /// Returns the number of stored secret bytes without exposing them.
    #[must_use]
    pub fn len(&self) -> usize {
        self.buffer.len()
    }

    /// Returns `true` when no secret bytes are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }

    /// Always returns `true` so accessibility bridges redact value queries.
    #[must_use]
    pub const fn is_password(&self) -> bool {
        true
    }
}

impl Default for PasswordBox {
    fn default() -> Self {
        Self::new()
    }
}

/// Headless scroll container state with drag-out pointer cancellation tracking.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ScrollViewBase {
    /// Vertical scroll offset in logical pixels.
    pub offset_y: f32,
    /// Maximum scrollable offset.
    pub max_offset_y: f32,
    /// `true` while actively dragging to scroll.
    pub dragging: bool,
}

impl ScrollViewBase {
    /// Applies a scroll delta clamped to `[0.0, max_offset_y]`.
    pub fn scroll_by(&mut self, dy: f32) {
        if dy.is_finite() {
            self.offset_y = (self.offset_y + dy).clamp(0.0, self.max_offset_y.max(0.0));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ButtonBase, PasswordBox, SliderBase};
    use alloc::format;

    #[test]
    fn button_base_cancels_on_drag_out() {
        let mut btn = ButtonBase::default();
        btn.pointer_down();
        assert!(!btn.pointer_up(false));
        btn.pointer_down();
        btn.pointer_cancel();
        assert!(!btn.pointer_up(true));
        btn.pointer_down();
        assert!(btn.pointer_up(true));
    }

    #[test]
    fn password_box_redacts_debug_and_clears() {
        let mut pw = PasswordBox::new();
        assert!(pw.push_str("s3cr3t").is_ok());
        assert_eq!(pw.len(), 6);
        assert!(pw.is_password());
        assert_eq!(format!("{pw:?}"), "PasswordBox([REDACTED])");
        pw.clear();
        assert!(pw.is_empty());
    }

    #[test]
    fn slider_base_clamps_range() {
        let mut s = SliderBase::new(0.0, 100.0, 150.0);
        assert!((s.value - 100.0).abs() < 1e-6);
        s.set_value(-20.0);
        assert!((s.normalized() - 0.0).abs() < 1e-6);
        s.set_value(50.0);
        assert!((s.normalized() - 0.5).abs() < 1e-6);
    }
}