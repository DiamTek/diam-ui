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

//! Geometry primitives (`Point`, `Size`, `Rect`, `Constraints`) and linear premultiplied
//! [`Color`] with WCAG 2.2 luminance and contrast helpers.

#![forbid(unsafe_code)]

/// Replaces `NaN` with `0.0` and clamps negative values to `0.0`.
#[must_use]
const fn sanitize_non_negative(value: f32) -> f32 {
    if value.is_nan() || value < 0.0 {
        0.0
    } else {
        value
    }
}

/// Replaces `NaN` with `0.0`.
#[must_use]
const fn sanitize_coord(value: f32) -> f32 {
    if value.is_nan() { 0.0 } else { value }
}

/// Two-dimensional point in logical or physical pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point {
    /// Horizontal coordinate.
    pub x: f32,
    /// Vertical coordinate.
    pub y: f32,
}

impl Point {
    /// Origin `(0.0, 0.0)`.
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    /// Creates a new point, sanitizing `NaN` coordinates to `0.0`.
    #[must_use]
    pub const fn new(x: f32, y: f32) -> Self {
        Self {
            x: sanitize_coord(x),
            y: sanitize_coord(y),
        }
    }
}

/// Two-dimensional non-negative extent.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Size {
    /// Width extent.
    pub width: f32,
    /// Height extent.
    pub height: f32,
}

impl Size {
    /// Zero size `(0.0, 0.0)`.
    pub const ZERO: Self = Self {
        width: 0.0,
        height: 0.0,
    };

    /// Creates a new size, sanitizing `NaN` and negative values to `0.0`.
    #[must_use]
    pub const fn new(width: f32, height: f32) -> Self {
        Self {
            width: sanitize_non_negative(width),
            height: sanitize_non_negative(height),
        }
    }

    /// Returns `true` if either dimension is zero.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.width <= 0.0 || self.height <= 0.0
    }
}

/// Axis-aligned rectangle defined by origin `(x, y)` and non-negative `(width, height)`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    /// Left edge coordinate.
    pub x: f32,
    /// Top edge coordinate.
    pub y: f32,
    /// Rectangle width.
    pub width: f32,
    /// Rectangle height.
    pub height: f32,
}

impl Rect {
    /// Empty zero-sized rectangle at origin.
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        width: 0.0,
        height: 0.0,
    };

    /// Creates a new rectangle with sanitized coordinates and non-negative extents.
    #[must_use]
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x: sanitize_coord(x),
            y: sanitize_coord(y),
            width: sanitize_non_negative(width),
            height: sanitize_non_negative(height),
        }
    }

    /// Returns the right edge (`x + width`).
    #[must_use]
    pub const fn right(self) -> f32 {
        self.x + self.width
    }

    /// Returns the bottom edge (`y + height`).
    #[must_use]
    pub const fn bottom(self) -> f32 {
        self.y + self.height
    }

    /// Returns the origin point.
    #[must_use]
    pub const fn origin(self) -> Point {
        Point {
            x: self.x,
            y: self.y,
        }
    }

    /// Returns the size extent.
    #[must_use]
    pub const fn size(self) -> Size {
        Size {
            width: self.width,
            height: self.height,
        }
    }

    /// Returns `true` if the rectangle has zero or negative area.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.width <= 0.0 || self.height <= 0.0
    }

    /// Returns `true` if `point` lies inside `[x, right) × [y, bottom)`.
    #[must_use]
    pub const fn contains_point(self, point: Point) -> bool {
        point.x >= self.x && point.x < self.right() && point.y >= self.y && point.y < self.bottom()
    }

    /// Returns `true` if `self` completely covers `other`.
    #[must_use]
    pub const fn contains_rect(self, other: Self) -> bool {
        !self.is_empty()
            && other.x >= self.x
            && other.y >= self.y
            && other.right() <= self.right()
            && other.bottom() <= self.bottom()
    }

    /// Returns the intersection of two rectangles, or `None` if disjoint.
    #[must_use]
    pub const fn intersection(self, other: Self) -> Option<Self> {
        let min_x = if self.x > other.x { self.x } else { other.x };
        let min_y = if self.y > other.y { self.y } else { other.y };
        let max_x = if self.right() < other.right() {
            self.right()
        } else {
            other.right()
        };
        let max_y = if self.bottom() < other.bottom() {
            self.bottom()
        } else {
            other.bottom()
        };
        if max_x <= min_x || max_y <= min_y {
            None
        } else {
            Some(Self::new(min_x, min_y, max_x - min_x, max_y - min_y))
        }
    }

    /// Returns the bounding rectangle enclosing both `self` and `other`.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        let min_x = if self.x < other.x { self.x } else { other.x };
        let min_y = if self.y < other.y { self.y } else { other.y };
        let max_x = if self.right() > other.right() {
            self.right()
        } else {
            other.right()
        };
        let max_y = if self.bottom() > other.bottom() {
            self.bottom()
        } else {
            other.bottom()
        };
        Self::new(min_x, min_y, max_x - min_x, max_y - min_y)
    }

    /// Converts to GPU `[x, y, width, height]` array.
    #[must_use]
    pub const fn to_array(self) -> [f32; 4] {
        [self.x, self.y, self.width, self.height]
    }
}

/// Box layout constraints enforcing `min <= size <= max` with `NaN` sanitization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Constraints {
    /// Minimum allowed width.
    pub min_width: f32,
    /// Maximum allowed width (`f32::INFINITY` for unbounded).
    pub max_width: f32,
    /// Minimum allowed height.
    pub min_height: f32,
    /// Maximum allowed height (`f32::INFINITY` for unbounded).
    pub max_height: f32,
}

impl Default for Constraints {
    fn default() -> Self {
        Self::UNBOUNDED
    }
}

impl Constraints {
    /// Unbounded constraints (`0..=∞` on both axes).
    pub const UNBOUNDED: Self = Self {
        min_width: 0.0,
        max_width: f32::INFINITY,
        min_height: 0.0,
        max_height: f32::INFINITY,
    };

    /// Creates sanitized constraints ensuring `0.0 <= min <= max`.
    #[must_use]
    pub const fn new(min_width: f32, max_width: f32, min_height: f32, max_height: f32) -> Self {
        let min_w = sanitize_non_negative(min_width);
        let raw_max_w = sanitize_non_negative(max_width);
        let max_w = if raw_max_w < min_w { min_w } else { raw_max_w };

        let min_h = sanitize_non_negative(min_height);
        let raw_max_h = sanitize_non_negative(max_height);
        let max_h = if raw_max_h < min_h { min_h } else { raw_max_h };

        Self {
            min_width: min_w,
            max_width: max_w,
            min_height: min_h,
            max_height: max_h,
        }
    }

    /// Creates tight constraints fixing the exact size.
    #[must_use]
    pub const fn tight(size: Size) -> Self {
        let w = sanitize_non_negative(size.width);
        let h = sanitize_non_negative(size.height);
        Self {
            min_width: w,
            max_width: w,
            min_height: h,
            max_height: h,
        }
    }

    /// Creates loose constraints with `min = 0` and the given maximum size.
    #[must_use]
    pub const fn loose(max: Size) -> Self {
        Self::new(0.0, max.width, 0.0, max.height)
    }

    /// Clamps `size` to satisfy `min <= result <= max`.
    #[must_use]
    pub const fn constrain(self, size: Size) -> Size {
        let w = sanitize_non_negative(size.width);
        let h = sanitize_non_negative(size.height);
        let cw = if w < self.min_width {
            self.min_width
        } else if w > self.max_width {
            self.max_width
        } else {
            w
        };
        let ch = if h < self.min_height {
            self.min_height
        } else if h > self.max_height {
            self.max_height
        } else {
            h
        };
        Size {
            width: cw,
            height: ch,
        }
    }
}

/// Linear-light premultiplied RGBA color.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Color {
    /// Premultiplied linear red channel.
    pub r: f32,
    /// Premultiplied linear green channel.
    pub g: f32,
    /// Premultiplied linear blue channel.
    pub b: f32,
    /// Alpha channel in `[0.0, 1.0]`.
    pub a: f32,
}

impl Color {
    /// Fully transparent black.
    pub const TRANSPARENT: Self = Self {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 0.0,
    };
    /// Opaque white.
    pub const WHITE: Self = Self {
        r: 1.0,
        g: 1.0,
        b: 1.0,
        a: 1.0,
    };
    /// Opaque black.
    pub const BLACK: Self = Self {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 1.0,
    };

    /// Constructs a linear premultiplied RGBA color.
    #[must_use]
    pub const fn new(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }

    /// Constructs a linear premultiplied color from 8-bit linear RGBA components.
    #[must_use]
    pub fn from_rgba_u8(r: u8, g: u8, b: u8, a: u8) -> Self {
        let af = f32::from(a) / 255.0;
        Self {
            r: (f32::from(r) / 255.0) * af,
            g: (f32::from(g) / 255.0) * af,
            b: (f32::from(b) / 255.0) * af,
            a: af,
        }
    }

    /// Returns the WCAG 2.2 relative luminance `L = 0.2126*R + 0.7152*G + 0.0722*B`.
    #[must_use]
    pub fn relative_luminance(self) -> f32 {
        0.2126 * self.r + 0.7152 * self.g + 0.0722 * self.b
    }

    /// Returns the WCAG 2.2 contrast ratio `(L1 + 0.05) / (L2 + 0.05)`.
    #[must_use]
    pub fn contrast_ratio(self, other: Self) -> f32 {
        let l1 = self.relative_luminance();
        let l2 = other.relative_luminance();
        let (hi, lo) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
        (hi + 0.05) / (lo + 0.05)
    }

    /// Converts to GPU `[r, g, b, a]` array.
    #[must_use]
    pub const fn to_array(self) -> [f32; 4] {
        [self.r, self.g, self.b, self.a]
    }
}

#[cfg(test)]
mod tests {
    use super::{Color, Constraints, Rect, Size};

    #[test]
    fn constraints_sanitize_nan_and_negatives() {
        let c = Constraints::new(f32::NAN, -5.0, 20.0, 10.0);
        assert_eq!(c.min_width, 0.0);
        assert_eq!(c.max_width, 0.0);
        assert_eq!(c.min_height, 20.0);
        assert_eq!(c.max_height, 20.0);

        let clamped = c.constrain(Size::new(50.0, 5.0));
        assert_eq!(clamped, Size::new(0.0, 20.0));
    }

    #[test]
    fn wcag_contrast_ratio_black_white() {
        let ratio = Color::WHITE.contrast_ratio(Color::BLACK);
        assert!((ratio - 21.0).abs() < 1e-4);
    }

    #[test]
    fn rect_intersection_and_containment() {
        let a = Rect::new(0.0, 0.0, 100.0, 100.0);
        let b = Rect::new(50.0, 50.0, 100.0, 100.0);
        let inter = a.intersection(b);
        assert_eq!(inter, Some(Rect::new(50.0, 50.0, 50.0, 50.0)));
        assert!(a.contains_rect(Rect::new(10.0, 10.0, 20.0, 20.0)));
        assert!(!a.contains_rect(b));
    }
}