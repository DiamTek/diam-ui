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

//! `FluentTheme` optical token system, WCAG 2.2 AA contrast guard, and bounded
//! `.duitheme` C-locale JSON parser.

use alloc::string::String;
use diam_ui_core::error::DiamUiError;
use diam_ui_core::geometry::Color;

/// Maximum permitted `.duitheme` JSON nesting depth.
pub const DUITHEME_MAX_DEPTH: usize = 16;
/// Maximum permitted `.duitheme` JSON document size in bytes (`512 KiB`).
pub const DUITHEME_MAX_BYTES: usize = 512 * 1024;
/// WCAG 2.2 AA minimum contrast ratio for normal text.
pub const WCAG_AA_RATIO: f32 = 4.5;

/// Active Fluent 2 theme polarity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ThemeMode {
    /// Dark surface palette.
    #[default]
    Dark,
    /// Light surface palette.
    Light,
}

/// Optical surface material preset aligned with canonical GPU material IDs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum SurfaceMaterial {
    /// Opaque solid surface (`MATERIAL_SOLID = 0`).
    Solid = diam_ui_core::gpu_types::MATERIAL_SOLID,
    /// Refractive hollow-rim Liquid Glass material (`MATERIAL_LIQUID_GLASS = 1`).
    LiquidGlass = diam_ui_core::gpu_types::MATERIAL_LIQUID_GLASS,
    /// 4-layer Dual-Kawase Acrylic material (`MATERIAL_ACRYLIC = 2`).
    #[default]
    Acrylic = diam_ui_core::gpu_types::MATERIAL_ACRYLIC,
    /// Desktop-tinted Mica backdrop (`MATERIAL_MICA = 3`).
    Mica = diam_ui_core::gpu_types::MATERIAL_MICA,
}

impl SurfaceMaterial {
    /// Returns the canonical GPU `material_kind` identifier (`0..=3`).
    #[must_use]
    pub const fn material_kind(self) -> u32 {
        self as u32
    }

    /// Maps a canonical GPU `material_kind` identifier (`0..=3`) back to a [`SurfaceMaterial`].
    #[must_use]
    pub const fn from_material_kind(kind: u32) -> Self {
        match kind & diam_ui_core::gpu_types::MATERIAL_KIND_MASK {
            diam_ui_core::gpu_types::MATERIAL_SOLID => Self::Solid,
            diam_ui_core::gpu_types::MATERIAL_LIQUID_GLASS => Self::LiquidGlass,
            diam_ui_core::gpu_types::MATERIAL_ACRYLIC => Self::Acrylic,
            _ => Self::Mica,
        }
    }
}

/// Complete optical token palette for Fluent 2 and Liquid Glass rendering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluentTheme {
    /// Dark or Light polarity.
    pub mode: ThemeMode,
    /// Live OS or user-configured accent color.
    pub accent: Color,
    /// Primary surface background color.
    pub surface_bg: Color,
    /// Primary foreground text color.
    pub text_fg: Color,
    /// Subtle hairline border / specular bevel tint.
    pub border_tint: Color,
    /// Default tint opacity for Acrylic panels.
    pub acrylic_tint_opacity: f32,
}

impl FluentTheme {
    /// Returns the built-in Dark Fluent 2 preset.
    #[must_use]
    pub const fn dark(accent: Color) -> Self {
        Self {
            mode: ThemeMode::Dark,
            accent,
            surface_bg: Color::new(0.08, 0.08, 0.09, 1.0),
            text_fg: Color::new(0.95, 0.95, 0.97, 1.0),
            border_tint: Color::new(1.0, 1.0, 1.0, 0.14),
            acrylic_tint_opacity: 0.72,
        }
    }

    /// Returns the built-in Light Fluent 2 preset.
    #[must_use]
    pub const fn light(accent: Color) -> Self {
        Self {
            mode: ThemeMode::Light,
            accent,
            surface_bg: Color::new(0.96, 0.96, 0.97, 1.0),
            text_fg: Color::new(0.08, 0.08, 0.10, 1.0),
            border_tint: Color::new(0.0, 0.0, 0.0, 0.12),
            acrylic_tint_opacity: 0.78,
        }
    }

    /// Builds a theme matching the OS polarity flag.
    #[must_use]
    pub const fn from_os(dark_mode: bool, accent: Color) -> Self {
        if dark_mode {
            Self::dark(accent)
        } else {
            Self::light(accent)
        }
    }
}

/// Ensures foreground text achieves at least WCAG 2.2 AA (`4.5:1`) contrast against
/// `background`, returning white or near-black when the requested foreground falls short.
#[must_use]
pub fn ensure_aa_contrast(foreground: Color, background: Color) -> Color {
    if background.contrast_ratio(foreground) >= WCAG_AA_RATIO {
        return foreground;
    }
    let white = Color::new(1.0, 1.0, 1.0, 1.0);
    let black = Color::new(0.0, 0.0, 0.0, 1.0);
    if background.contrast_ratio(white) >= background.contrast_ratio(black) {
        white
    } else {
        black
    }
}

/// Parsed metadata from a `.duitheme` C-locale JSON document.
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedTheme {
    /// Theme name if present.
    pub name: String,
    /// Parsed polarity mode.
    pub mode: ThemeMode,
    /// Optional accent opacity override parsed with C-locale decimal point (`.`).
    pub acrylic_tint_opacity: Option<f32>,
}

/// Validates and parses a `.duitheme` JSON document, enforcing `DUITHEME_MAX_BYTES`
/// (`512 KiB`) and `DUITHEME_MAX_DEPTH` (`16`).
///
/// # Errors
///
/// Returns [`DiamUiError::InvalidTheme`] if size, depth, or UTF-8/syntax bounds are violated.
pub fn parse_duitheme_json(bytes: &[u8]) -> Result<ParsedTheme, DiamUiError> {
    if bytes.is_empty() || bytes.len() > DUITHEME_MAX_BYTES {
        return Err(DiamUiError::InvalidTheme);
    }
    let text = core::str::from_utf8(bytes).map_err(|_| DiamUiError::InvalidTheme)?;
    let trimmed = text.trim();
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return Err(DiamUiError::InvalidTheme);
    }

    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for ch in trimmed.chars() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' | '[' => {
                depth = depth.saturating_add(1);
                if depth > DUITHEME_MAX_DEPTH {
                    return Err(DiamUiError::InvalidTheme);
                }
            }
            '}' | ']' => {
                if depth == 0 {
                    return Err(DiamUiError::InvalidTheme);
                }
                depth -= 1;
            }
            _ => {}
        }
    }
    if depth != 0 || in_string {
        return Err(DiamUiError::InvalidTheme);
    }

    let mode = if trimmed.contains("\"light\"") {
        ThemeMode::Light
    } else {
        ThemeMode::Dark
    };
    let name = extract_json_string(trimmed, "\"name\"").unwrap_or_else(|| String::from("custom"));
    let acrylic_tint_opacity = extract_json_f32(trimmed, "\"acrylic_tint_opacity\"");

    Ok(ParsedTheme {
        name,
        mode,
        acrylic_tint_opacity,
    })
}

fn extract_json_string(src: &str, key: &str) -> Option<String> {
    let idx = src.find(key)?;
    let rest = src.get(idx + key.len()..)?;
    let colon = rest.find(':')?;
    let after_colon = rest.get(colon + 1..)?.trim_start();
    let content = after_colon.strip_prefix('"')?;
    let end = content.find('"')?;
    Some(String::from(content.get(..end)?))
}

fn extract_json_f32(src: &str, key: &str) -> Option<f32> {
    let idx = src.find(key)?;
    let rest = src.get(idx + key.len()..)?;
    let colon = rest.find(':')?;
    let after_colon = rest.get(colon + 1..)?.trim_start();
    let end = after_colon
        .find(|c: char| !c.is_ascii_digit() && c != '.' && c != '-')
        .unwrap_or(after_colon.len());
    let token = after_colon.get(..end)?;
    token.parse::<f32>().ok().filter(|v| v.is_finite())
}

#[cfg(test)]
mod tests {
    use super::{
        DUITHEME_MAX_DEPTH, SurfaceMaterial, ThemeMode, WCAG_AA_RATIO, ensure_aa_contrast,
        parse_duitheme_json,
    };
    use alloc::string::String;
    use diam_ui_core::geometry::Color;
    use diam_ui_core::gpu_types::{
        MATERIAL_ACRYLIC, MATERIAL_LIQUID_GLASS, MATERIAL_MICA, MATERIAL_SOLID,
    };

    #[test]
    fn surface_material_matches_canonical_material_ids() {
        let cases = [
            (SurfaceMaterial::Solid, MATERIAL_SOLID),
            (SurfaceMaterial::LiquidGlass, MATERIAL_LIQUID_GLASS),
            (SurfaceMaterial::Acrylic, MATERIAL_ACRYLIC),
            (SurfaceMaterial::Mica, MATERIAL_MICA),
        ];
        for (mat, id) in cases {
            assert_eq!(mat.material_kind(), id);
            assert_eq!(SurfaceMaterial::from_material_kind(id), mat);
        }
    }

    #[test]
    fn wcag_aa_contrast_guard_adjusts_illegible_foreground() {
        let dark_bg = Color::new(0.05, 0.05, 0.06, 1.0);
        let low_contrast = Color::new(0.10, 0.10, 0.12, 1.0);
        let fixed = ensure_aa_contrast(low_contrast, dark_bg);
        assert!(dark_bg.contrast_ratio(fixed) >= WCAG_AA_RATIO);
    }

    #[test]
    fn duitheme_parser_accepts_valid_and_rejects_deep_nesting() {
        let valid = br#"{"name":"Nordic","mode":"dark","acrylic_tint_opacity":0.82}"#;
        let parsed = parse_duitheme_json(valid);
        assert!(parsed.is_ok());
        if let Ok(theme) = parsed {
            assert_eq!(theme.name, "Nordic");
            assert_eq!(theme.mode, ThemeMode::Dark);
            assert_eq!(theme.acrylic_tint_opacity, Some(0.82));
        }

        let mut deep = String::new();
        for _ in 0..=DUITHEME_MAX_DEPTH {
            deep.push('{');
        }
        for _ in 0..=DUITHEME_MAX_DEPTH {
            deep.push('}');
        }
        assert!(parse_duitheme_json(deep.as_bytes()).is_err());
    }
}