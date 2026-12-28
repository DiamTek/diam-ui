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

//! Typed error definitions with stable `DUI-E*` codes and zero user-input leakage.

#![forbid(unsafe_code)]

use core::fmt;

/// Stable error type returned by fallible `diam-ui` APIs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DiamUiError {
    /// Platform or windowing HAL initialization failed (`DUI-E012`).
    PlatformInitFailed,
    /// Invalid explicit configuration override (`DUI-E102`).
    InvalidConfig,
    /// Invalid `.duitheme` schema or value type (`DUI-E103`).
    InvalidTheme,
    /// `.duishader` bundle failed magic, version, bounds, or SHA-256 verification (`DUI-E104`).
    InvalidShaderBundle,
    /// Generational arena or buffer reached its configured hard capacity cap (`DUI-E201`).
    CapacityExceeded,
    /// Fallible heap allocation failed (`DUI-E202`).
    OutOfMemory,
    /// Iterative tree traversal exceeded `MAX_TREE_DEPTH` (`DUI-E203`).
    MaxDepthExceeded,
    /// Reactive signal flush exceeded the 64-pass cycle breaker (`DUI-E204`).
    ReactiveCycle,
    /// Invalid or retired node handle (`DUI-E205`).
    InvalidHandle,
    /// GPU device was lost (`DUI-E301`).
    DeviceLost,
    /// Invalid swapchain image index (`DUI-E302`).
    InvalidSwapchainIndex,
    /// Malformed or truncated font table (`DUI-E402`).
    InvalidFont,
    /// Sensitive buffer exceeded its maximum permitted byte capacity (`DUI-E403`).
    SensitiveCapacityExceeded,
}

impl DiamUiError {
    /// Returns the stable diagnostic error code string (`DUI-E*`).
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::PlatformInitFailed => "DUI-E012",
            Self::InvalidConfig => "DUI-E102",
            Self::InvalidTheme => "DUI-E103",
            Self::InvalidShaderBundle => "DUI-E104",
            Self::CapacityExceeded => "DUI-E201",
            Self::OutOfMemory => "DUI-E202",
            Self::MaxDepthExceeded => "DUI-E203",
            Self::ReactiveCycle => "DUI-E204",
            Self::InvalidHandle => "DUI-E205",
            Self::DeviceLost => "DUI-E301",
            Self::InvalidSwapchainIndex => "DUI-E302",
            Self::InvalidFont => "DUI-E402",
            Self::SensitiveCapacityExceeded => "DUI-E403",
        }
    }

    /// Returns a static, release-ready diagnostic message containing no user input.
    #[must_use]
    pub const fn message(self) -> &'static str {
        match self {
            Self::PlatformInitFailed => "failed to initialize platform windowing backend",
            Self::InvalidConfig => "invalid explicit configuration override",
            Self::InvalidTheme => "invalid theme schema or token value type",
            Self::InvalidShaderBundle => "shader bundle failed integrity verification",
            Self::CapacityExceeded => "hard arena or buffer capacity cap exceeded",
            Self::OutOfMemory => "memory allocation failed",
            Self::MaxDepthExceeded => "maximum tree traversal depth exceeded",
            Self::ReactiveCycle => "reactive signal cycle exceeded 64-pass cap",
            Self::InvalidHandle => "invalid or retired generational handle",
            Self::DeviceLost => "graphics device lost",
            Self::InvalidSwapchainIndex => "swapchain image index out of bounds",
            Self::InvalidFont => "malformed or truncated font table",
            Self::SensitiveCapacityExceeded => "sensitive buffer capacity cap exceeded",
        }
    }
}

impl fmt::Display for DiamUiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code(), self.message())
    }
}

impl core::error::Error for DiamUiError {}

#[cfg(test)]
mod tests {
    use super::DiamUiError;
    use alloc::format;

    #[test]
    fn error_display_contains_code() {
        let err = DiamUiError::ReactiveCycle;
        assert_eq!(err.code(), "DUI-E204");
        assert!(format!("{err}").starts_with("DUI-E204: "));
    }
}