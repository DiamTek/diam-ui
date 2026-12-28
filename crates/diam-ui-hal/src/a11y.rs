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

//! Unified cross-platform accessibility tree descriptors and native bridge adapters.

use diam_ui_core::arena::NodeId;
use diam_ui_core::geometry::Rect;

/// Semantic role reported to platform screen readers (UIA, AT-SPI, `NSAccessibility`,
/// `AccessibilityNodeInfo`, and browser ARIA).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum A11yRole {
    /// Top-level window.
    Window,
    /// Generic container or panel.
    Group,
    /// Push button.
    Button,
    /// Toggle switch.
    Switch,
    /// Checkbox.
    CheckBox,
    /// Radio button.
    RadioButton,
    /// Range slider.
    Slider,
    /// Editable text field.
    TextInput,
    /// Masked password input (`is_password = true`).
    PasswordInput,
    /// Static text label.
    Label,
    /// Modal dialog.
    Dialog,
    /// Scrollable list or grid item.
    ListItem,
    /// Progress indicator.
    ProgressIndicator,
}

/// Interactive state flags for an accessibility node.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct A11yState {
    /// Control currently holds keyboard focus.
    pub focused: bool,
    /// Control is disabled and cannot be invoked.
    pub disabled: bool,
    /// Control is checked / toggled on.
    pub checked: bool,
    /// Sensitive password field: value queries are strictly redacted.
    pub is_password: bool,
}

/// Single retained accessibility node exported to OS assistive technologies.
#[derive(Clone, Debug, PartialEq)]
pub struct A11yNode {
    /// Corresponding UI tree node identifier.
    pub id: NodeId,
    /// Semantic role.
    pub role: A11yRole,
    /// Accessible name / label.
    pub name: String,
    /// Optional value text (always redacted when `state.is_password` is `true`).
    value: Option<String>,
    /// Screen-space bounding rectangle.
    pub bounds: Rect,
    /// Interactive state flags.
    pub state: A11yState,
    /// Ordered child node identifiers.
    pub children: Vec<NodeId>,
}

impl A11yNode {
    /// Creates a new accessibility node.
    #[must_use]
    pub fn new(id: NodeId, role: A11yRole, name: String, bounds: Rect) -> Self {
        let state = A11yState {
            is_password: role == A11yRole::PasswordInput,
            ..A11yState::default()
        };
        Self {
            id,
            role,
            name,
            value: None,
            bounds,
            state,
            children: Vec::new(),
        }
    }

    /// Sets the exposed value text. Ignored when `state.is_password` is `true`.
    pub fn set_value(&mut self, value: Option<String>) {
        if self.state.is_password {
            self.value = None;
        } else {
            self.value = value;
        }
    }

    /// Queries the exposed value text, returning `None` for password fields (`SEC-PASS-01`).
    #[must_use]
    pub fn value(&self) -> Option<&str> {
        if self.state.is_password {
            None
        } else {
            self.value.as_deref()
        }
    }
}

/// Immutable snapshot of the retained accessibility tree and tab focus order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct A11yTreeSnapshot {
    /// All exported accessibility nodes in traversal order.
    pub nodes: Vec<A11yNode>,
    /// Keyboard tab-order sequence.
    pub focus_order: Vec<NodeId>,
}

/// Advances keyboard focus forward (`Tab`) or backward (`Shift+Tab`).
#[must_use]
pub fn move_focus(
    focus_order: &[NodeId],
    current: Option<NodeId>,
    forward: bool,
) -> Option<NodeId> {
    if focus_order.is_empty() {
        return None;
    }
    let Some(curr) = current else {
        return if forward {
            focus_order.first().copied()
        } else {
            focus_order.last().copied()
        };
    };
    let Some(pos) = focus_order.iter().position(|id| *id == curr) else {
        return focus_order.first().copied();
    };
    let len = focus_order.len();
    let next = if forward {
        (pos + 1) % len
    } else {
        (pos + len - 1) % len
    };
    focus_order.get(next).copied()
}

/// Platform accessibility bridge identifier selected at compile time.
#[must_use]
pub const fn active_a11y_bridge_name() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "Windows UI Automation (UIA)"
    }
    #[cfg(target_os = "linux")]
    {
        "Linux AT-SPI"
    }
    #[cfg(target_os = "macos")]
    {
        "macOS NSAccessibility"
    }
    #[cfg(target_os = "android")]
    {
        "Android AccessibilityNodeInfo"
    }
    #[cfg(target_arch = "wasm32")]
    {
        "Browser ARIA Mirror"
    }
    #[cfg(not(any(
        target_os = "windows",
        target_os = "linux",
        target_os = "macos",
        target_os = "android",
        target_arch = "wasm32"
    )))]
    {
        "Generic A11y Snapshot"
    }
}

#[cfg(test)]
mod tests {
    use super::{A11yNode, A11yRole, active_a11y_bridge_name, move_focus};
    use diam_ui_core::arena::Arena;
    use diam_ui_core::geometry::Rect;

    #[test]
    fn password_node_redacts_value_queries() {
        let mut arena: Arena<()> = Arena::new();
        let id = arena.insert(()).unwrap_or_else(|_| unreachable!());
        let mut node = A11yNode::new(
            id,
            A11yRole::PasswordInput,
            String::from("Password"),
            Rect::new(0.0, 0.0, 200.0, 32.0),
        );
        node.set_value(Some(String::from("super-secret")));
        assert!(node.state.is_password);
        assert_eq!(node.value(), None);
    }

    #[test]
    fn focus_order_wraps_forward_and_backward() {
        let mut arena: Arena<()> = Arena::new();
        let a = arena.insert(()).unwrap_or_else(|_| unreachable!());
        let b = arena.insert(()).unwrap_or_else(|_| unreachable!());
        let c = arena.insert(()).unwrap_or_else(|_| unreachable!());
        let order = [a, b, c];
        assert_eq!(move_focus(&order, None, true), Some(a));
        assert_eq!(move_focus(&order, None, false), Some(c));
        assert_eq!(move_focus(&order, Some(a), true), Some(b));
        assert_eq!(move_focus(&order, Some(c), true), Some(a));
        assert_eq!(move_focus(&order, Some(a), false), Some(c));
        assert_ne!(active_a11y_bridge_name(), "");
    }
}