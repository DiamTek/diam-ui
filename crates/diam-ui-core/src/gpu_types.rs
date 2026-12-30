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

//! ABI-locked GPU instance structures matching Specification Section 5.2 byte-for-byte.

#![forbid(unsafe_code)]

use core::mem::{align_of, offset_of, size_of};

/// Canonical material ID: opaque / solid Early-Z rounded rectangle (`Accent Solid`).
pub const MATERIAL_SOLID: u32 = 0;
/// Canonical material ID: refractive Liquid Glass (Fresnel glow + directional catch-light + chromatic rim).
pub const MATERIAL_LIQUID_GLASS: u32 = 1;
/// Canonical material ID: 4-layer frosted Acrylic (drop shadow, luminosity/exclusion tint, micro-grain, hairline border).
pub const MATERIAL_ACRYLIC: u32 = 2;
/// Canonical material ID: Mica elevation surface (vertical sheen + soft border lift).
pub const MATERIAL_MICA: u32 = 3;
/// Bitmask covering the 2-bit canonical material ID field.
pub const MATERIAL_KIND_MASK: u32 = 0x3;
/// Opt-in flag in [`UiInstance::material_flags`] enabling a subtle downward Fluent 2 elevation shadow.
pub const MATERIAL_FLAG_ELEVATION_SHADOW: u32 = 1 << 8;
/// Bit shift for the pass-kind material ID slot inside [`UiInstance::material_flags`].
pub const MATERIAL_KIND_SHIFT: u32 = 12;

/// 96-byte panel / Acrylic / Liquid Glass instance uploaded to the GPU.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C, align(16))]
pub struct UiInstance {
    /// Physical-pixel `[x, y, width, height]`.
    pub bounds: [f32; 4],
    /// Physical-pixel clip `[min_x, min_y, max_x, max_y]`.
    pub clip_rect: [f32; 4],
    /// Per-corner radius `[tl, tr, br, bl]` in physical pixels.
    pub corner_radii: [f32; 4],
    /// Premultiplied linear RGBA tint color.
    pub tint_rgba: [f32; 4],
    /// Premultiplied linear RGBA directional inner specular border.
    pub border_rgba: [f32; 4],
    /// Packed material ID (`0..7`), blur mip (`8..11`), pass kind (`12..15`), flags (`16..31`).
    pub material_flags: u32,
    /// Index of refraction (`1.0` disabled; `1.33..=1.55` Liquid Glass).
    pub refraction_ior: f32,
    /// Low 16 bits: Early-Z layer depth; high 16 bits: packed rim/border width (`f16`).
    pub depth_and_rim: u32,
    /// Byte offset into optional custom material uniform buffer (`0` = none).
    pub custom_offset: u32,
}

const _: () = assert!(size_of::<UiInstance>() == 96);
const _: () = assert!(align_of::<UiInstance>() == 16);
const _: () = assert!(offset_of!(UiInstance, bounds) == 0x00);
const _: () = assert!(offset_of!(UiInstance, clip_rect) == 0x10);
const _: () = assert!(offset_of!(UiInstance, corner_radii) == 0x20);
const _: () = assert!(offset_of!(UiInstance, tint_rgba) == 0x30);
const _: () = assert!(offset_of!(UiInstance, border_rgba) == 0x40);
const _: () = assert!(offset_of!(UiInstance, material_flags) == 0x50);
const _: () = assert!(offset_of!(UiInstance, refraction_ior) == 0x54);
const _: () = assert!(offset_of!(UiInstance, depth_and_rim) == 0x58);
const _: () = assert!(offset_of!(UiInstance, custom_offset) == 0x5C);

impl UiInstance {
    /// Encodes a canonical material ID (`0..=3`) into both the low material-ID bits
    /// (`0..=1`) and the pass-kind bits (`12..=13`) of [`Self::material_flags`].
    #[must_use]
    pub const fn pack_material_flags(material_kind: u32) -> u32 {
        let k = material_kind & MATERIAL_KIND_MASK;
        k | (k << MATERIAL_KIND_SHIFT)
    }

    /// Returns the canonical material ID (`0..=3`) encoded in [`Self::material_flags`],
    /// preferring pass-kind bits (`12..=13`) when non-zero and falling back to bits `0..=1`.
    #[must_use]
    pub const fn material_kind(self) -> u32 {
        let hi = (self.material_flags >> MATERIAL_KIND_SHIFT) & MATERIAL_KIND_MASK;
        if hi != 0 {
            hi
        } else {
            self.material_flags & MATERIAL_KIND_MASK
        }
    }

    /// Returns a copy of `self` with its canonical material ID replaced.
    #[must_use]
    pub const fn with_material_kind(mut self, material_kind: u32) -> Self {
        let clear_mask = MATERIAL_KIND_MASK | (MATERIAL_KIND_MASK << MATERIAL_KIND_SHIFT);
        self.material_flags =
            (self.material_flags & !clear_mask) | Self::pack_material_flags(material_kind);
        self
    }

    /// Returns the low 16-bit Early-Z layer depth from [`Self::depth_and_rim`].
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn depth(self) -> u16 {
        (self.depth_and_rim & 0xFFFF) as u16
    }

    /// Packs a 16-bit Early-Z depth (low) and an explicit border width in quarter-pixels (high).
    /// Passing a non-positive or non-finite `border_width_px` stores `0`, selecting the material default.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn pack_depth_and_rim_px(depth: u16, border_width_px: f32) -> u32 {
        let rim_qpx = if border_width_px.is_finite() && border_width_px > 0.0 {
            ((border_width_px * 4.0).clamp(1.0, f32::from(u16::MAX)) + 0.5) as u16
        } else {
            0
        };
        u32::from(depth) | (u32::from(rim_qpx) << 16)
    }

    /// Decodes an explicit border width in pixels from the high 16 bits of [`Self::depth_and_rim`],
    /// returning `None` when the high 16 bits are `0`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn explicit_border_width_px(self) -> Option<f32> {
        let rim_qpx = (self.depth_and_rim >> 16) as u16;
        if rim_qpx == 0 {
            None
        } else {
            Some(f32::from(rim_qpx) * 0.25)
        }
    }
}

/// 96-byte canonical GPU SDF push-constant / storage instance matching the exact
/// 6-`vec4` contract shared by Vulkan SPIR-V 1.6, Metal MSL, and WebGPU WGSL shaders.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C, align(16))]
pub struct SdfInstance {
    /// NDC quad bounds `[x, y, width, height]`.
    pub rect_ndc: [f32; 4],
    /// Straight-alpha fill/tint RGBA color (never clamped to `1.0`).
    pub fill_color: [f32; 4],
    /// Per-corner radii `[tl, tr, br, bl]` in physical pixels.
    pub corner_radius: [f32; 4],
    /// Straight-alpha border / hairline rim RGBA color.
    pub border_color: [f32; 4],
    /// Material parameters: `[border_width_px, shadow_blur_px, material_kind, specular_strength]`.
    pub params: [f32; 4],
    /// Quad dimensions and optics: `[quad_width_px, quad_height_px, time, ior]`.
    pub size_and_ior: [f32; 4],
}

const _: () = assert!(size_of::<SdfInstance>() == 96);
const _: () = assert!(align_of::<SdfInstance>() == 16);
const _: () = assert!(offset_of!(SdfInstance, rect_ndc) == 0x00);
const _: () = assert!(offset_of!(SdfInstance, fill_color) == 0x10);
const _: () = assert!(offset_of!(SdfInstance, corner_radius) == 0x20);
const _: () = assert!(offset_of!(SdfInstance, border_color) == 0x30);
const _: () = assert!(offset_of!(SdfInstance, params) == 0x40);
const _: () = assert!(offset_of!(SdfInstance, size_and_ior) == 0x50);

impl SdfInstance {
    /// Returns the canonical default border color for `material_kind`.
    #[must_use]
    pub const fn default_border_color(material_kind: u32, rim_active: bool) -> [f32; 4] {
        match material_kind & MATERIAL_KIND_MASK {
            MATERIAL_LIQUID_GLASS => {
                if rim_active {
                    [1.0, 1.0, 1.0, 0.34]
                } else {
                    [1.0, 1.0, 1.0, 0.08]
                }
            }
            MATERIAL_ACRYLIC => {
                if rim_active {
                    [1.0, 1.0, 1.0, 0.28]
                } else {
                    [1.0, 1.0, 1.0, 0.07]
                }
            }
            MATERIAL_MICA => [1.0, 1.0, 1.0, 0.14],
            _ => [1.0, 1.0, 1.0, 0.08],
        }
    }

    /// Converts a [`UiInstance`] into the canonical 96-byte [`SdfInstance`] for GPU upload.
    ///
    /// For [`MATERIAL_ACRYLIC`], expands the quad bounds on all four sides by up to `10.0 px`
    /// so Layer 1's ambient drop shadow renders cleanly without clipping at the card edge.
    #[must_use]
    pub fn from_ui_instance(inst: &UiInstance, viewport_w: f32, viewport_h: f32) -> Self {
        let finite_or = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        let fb_w = finite_or(viewport_w, 1.0).max(1.0);
        let fb_h = finite_or(viewport_h, 1.0).max(1.0);
        let [bx, by] = [
            finite_or(inst.bounds[0], 0.0),
            finite_or(inst.bounds[1], 0.0),
        ];
        let bw = finite_or(inst.bounds[2], 0.0).max(0.0);
        let bh = finite_or(inst.bounds[3], 0.0).max(0.0);
        let mat_kind = inst.material_kind();
        let ior = if inst.refraction_ior.is_finite() {
            inst.refraction_ior.max(1.0)
        } else {
            1.0
        };
        let rim_active = ior > 1.01;
        let has_explicit_border = inst.border_rgba[0] != 0.0
            || inst.border_rgba[1] != 0.0
            || inst.border_rgba[2] != 0.0
            || inst.border_rgba[3] != 0.0;
        let border_color = if has_explicit_border {
            inst.border_rgba
        } else {
            Self::default_border_color(mat_kind, rim_active)
        };
        let default_bw = match mat_kind {
            MATERIAL_LIQUID_GLASS => {
                if rim_active {
                    1.35
                } else {
                    0.75
                }
            }
            _ => 1.0,
        };
        let border_width_px = inst.explicit_border_width_px().unwrap_or(default_bw);
        let shadow_blur_px = if (inst.material_flags & MATERIAL_FLAG_ELEVATION_SHADOW) != 0 {
            (bw.min(bh) * 0.25).min(12.0)
        } else {
            0.0
        };
        let specular_strength = match mat_kind {
            MATERIAL_LIQUID_GLASS => {
                if rim_active {
                    0.45
                } else {
                    0.08
                }
            }
            MATERIAL_ACRYLIC => {
                if rim_active {
                    0.18
                } else {
                    0.05
                }
            }
            MATERIAL_MICA => 0.08,
            _ => 0.0,
        };
        let qx = bx - shadow_blur_px;
        let qy = by - shadow_blur_px;
        let qw = (bw + shadow_blur_px * 2.0).max(1.0);
        let qh = (bh + shadow_blur_px * 2.0).max(1.0);
        let half_min = (qw * 0.5 - shadow_blur_px)
            .min(qh * 0.5 - shadow_blur_px)
            .max(0.0);
        let corner_radius = inst.corner_radii.map(|r| {
            if r.is_finite() {
                r.clamp(0.0, half_min)
            } else {
                0.0
            }
        });
        let mat_f32 = match mat_kind {
            MATERIAL_LIQUID_GLASS => 1.0_f32,
            MATERIAL_ACRYLIC => 2.0_f32,
            MATERIAL_MICA => 3.0_f32,
            _ => 0.0_f32,
        };
        Self {
            rect_ndc: [
                (qx / fb_w) * 2.0 - 1.0,
                (qy / fb_h) * 2.0 - 1.0,
                (qw / fb_w) * 2.0,
                (qh / fb_h) * 2.0,
            ],
            fill_color: inst.tint_rgba,
            corner_radius,
            border_color,
            params: [border_width_px, shadow_blur_px, mat_f32, specular_strength],
            size_and_ior: [qw, qh, 0.0, ior],
        }
    }

    /// Returns the canonical material ID (`0..=3`) stored in `params[2]`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn material_kind(&self) -> u32 {
        ((self.params[2].clamp(0.0, 3.0) + 0.5) as u32) & MATERIAL_KIND_MASK
    }

    /// Returns the border width in physical pixels (`params[0]`).
    #[must_use]
    pub const fn border_width_px(&self) -> f32 {
        self.params[0]
    }

    /// Returns the drop-shadow blur padding in physical pixels (`params[1]`).
    #[must_use]
    pub const fn shadow_blur_px(&self) -> f32 {
        self.params[1]
    }

    /// Returns the specular highlight strength (`params[3]`).
    #[must_use]
    pub const fn specular_strength(&self) -> f32 {
        self.params[3]
    }

    /// Flattens this [`SdfInstance`] into a 24-float array matching the 96-byte GPU push-constant block.
    #[must_use]
    pub const fn to_f32_array(self) -> [f32; 24] {
        [
            self.rect_ndc[0],
            self.rect_ndc[1],
            self.rect_ndc[2],
            self.rect_ndc[3],
            self.fill_color[0],
            self.fill_color[1],
            self.fill_color[2],
            self.fill_color[3],
            self.corner_radius[0],
            self.corner_radius[1],
            self.corner_radius[2],
            self.corner_radius[3],
            self.border_color[0],
            self.border_color[1],
            self.border_color[2],
            self.border_color[3],
            self.params[0],
            self.params[1],
            self.params[2],
            self.params[3],
            self.size_and_ior[0],
            self.size_and_ior[1],
            self.size_and_ior[2],
            self.size_and_ior[3],
        ]
    }
}

/// 24-byte compact text glyph instance for 4x bandwidth savings over [`UiInstance`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C, align(4))]
pub struct GlyphInstance {
    /// Physical-pixel glyph quad origin `[x, y]`.
    pub pos_xy: [f32; 2],
    /// Packed `u16` width (low) and `u16` height (high) in physical pixels.
    pub size_wh_packed: u32,
    /// Packed `u16` atlas X (low) and `u16` atlas Y (high) in the `4096×4096` `R8` atlas.
    pub atlas_xy_packed: u32,
    /// Premultiplied RGBA8 text color.
    pub color_rgba8: u32,
    /// Bits `0..=15`: clip-rect table index; bits `16..=29`: 14-bit Early-Z depth; bits `30..=31`: 2-bit `SizeBand` tag.
    pub clip_and_depth: u32,
}

const _: () = assert!(size_of::<GlyphInstance>() == 24);
const _: () = assert!(align_of::<GlyphInstance>() == 4);
const _: () = assert!(offset_of!(GlyphInstance, pos_xy) == 0x00);
const _: () = assert!(offset_of!(GlyphInstance, size_wh_packed) == 0x08);
const _: () = assert!(offset_of!(GlyphInstance, atlas_xy_packed) == 0x0C);
const _: () = assert!(offset_of!(GlyphInstance, color_rgba8) == 0x10);
const _: () = assert!(offset_of!(GlyphInstance, clip_and_depth) == 0x14);

impl GlyphInstance {
    /// Dynamic 1:1 atlas band tag (`atlas_wh == size_wh`).
    pub const BAND_TAG_DYNAMIC: u32 = 0;
    /// Caption band tag (`24×28` cell in the `2048×2048` atlas).
    pub const BAND_TAG_CAPTION: u32 = 1;
    /// Body band tag (`32×36` cell in the `2048×2048` atlas).
    pub const BAND_TAG_BODY: u32 = 2;
    /// Title band tag (`44×48` cell in the `2048×2048` atlas).
    pub const BAND_TAG_TITLE: u32 = 3;
    /// Maximum 14-bit Early-Z depth value that fits in bits `16..=29` without colliding with `BAND_TAG_*`.
    pub const MAX_DEPTH: u16 = 0x3FFF;

    /// Packs two `u16` values into a single `u32` (low = `a`, high = `b`).
    #[must_use]
    pub const fn pack_u16_pair(a: u16, b: u16) -> u32 {
        (a as u32) | ((b as u32) << 16)
    }

    /// Encodes a 2-bit atlas size-band tag into bits `30..31` of `clip_and_depth`.
    #[must_use]
    pub const fn pack_band_tag(band_tag: u32) -> u32 {
        (band_tag & 0x3) << 30
    }

    /// Packs a 16-bit clip-rect index, a 14-bit Early-Z depth (clamped to [`Self::MAX_DEPTH`]),
    /// and a 2-bit `SizeBand` tag into `clip_and_depth` without bit collisions.
    #[must_use]
    pub const fn pack_clip_depth_band(clip_index: u16, depth: u16, band_tag: u32) -> u32 {
        let clamped_depth = if depth > Self::MAX_DEPTH {
            Self::MAX_DEPTH
        } else {
            depth
        };
        (clip_index as u32) | ((clamped_depth as u32) << 16) | Self::pack_band_tag(band_tag)
    }

    /// Unpacks the 16-bit clip-rect table index from bits `0..=15` of `clip_and_depth`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn clip_index(self) -> u16 {
        (self.clip_and_depth & 0xFFFF) as u16
    }

    /// Unpacks the 14-bit Early-Z depth from bits `16..=29` of `clip_and_depth`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn depth(self) -> u16 {
        ((self.clip_and_depth >> 16) & 0x3FFF) as u16
    }

    /// Unpacks the 2-bit `SizeBand` tag from bits `30..=31` of `clip_and_depth`.
    #[must_use]
    pub const fn band_tag(self) -> u32 {
        (self.clip_and_depth >> 30) & 0x3
    }

    /// Unpacks the emitted quad `(width, height)` in physical pixels.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn size_wh(self) -> (u16, u16) {
        (
            (self.size_wh_packed & 0xFFFF) as u16,
            ((self.size_wh_packed >> 16) & 0xFFFF) as u16,
        )
    }

    /// Returns the emitted quad `[width, height]` as `f32` physical pixels.
    #[must_use]
    pub fn size_xy(self) -> [f32; 2] {
        let (w, h) = self.size_wh();
        [f32::from(w), f32::from(h)]
    }

    /// Unpacks the top-left `(x, y)` cell origin in atlas texels.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn atlas_xy(self) -> (u16, u16) {
        (
            (self.atlas_xy_packed & 0xFFFF) as u16,
            ((self.atlas_xy_packed >> 16) & 0xFFFF) as u16,
        )
    }

    /// Returns the source atlas cell `(width, height)` in texels for this glyph's band tag.
    #[must_use]
    pub const fn atlas_wh(self) -> (u16, u16) {
        match self.band_tag() {
            Self::BAND_TAG_CAPTION => (24, 28),
            Self::BAND_TAG_BODY => (32, 36),
            Self::BAND_TAG_TITLE => (44, 48),
            _ => self.size_wh(),
        }
    }

    /// Returns normalized minimum atlas UV `[u0, v0]` for an `atlas_dim × atlas_dim` texture.
    #[must_use]
    pub fn uv_min(self, atlas_dim: f32) -> [f32; 2] {
        let denom = atlas_dim.max(1.0);
        let (ax, ay) = self.atlas_xy();
        [f32::from(ax) / denom, f32::from(ay) / denom]
    }

    /// Returns normalized maximum atlas UV `[u1, v1]` for an `atlas_dim × atlas_dim` texture.
    #[must_use]
    pub fn uv_max(self, atlas_dim: f32) -> [f32; 2] {
        let denom = atlas_dim.max(1.0);
        let (ax, ay) = self.atlas_xy();
        let (cw, ch) = self.atlas_wh();
        [
            f32::from(ax.saturating_add(cw)) / denom,
            f32::from(ay.saturating_add(ch)) / denom,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::{
        GlyphInstance, MATERIAL_ACRYLIC, MATERIAL_LIQUID_GLASS, MATERIAL_MICA, MATERIAL_SOLID,
        SdfInstance, UiInstance,
    };
    use core::mem::{align_of, size_of};

    #[test]
    fn gpu_instance_layouts_match_spec() {
        assert_eq!(size_of::<UiInstance>(), 96);
        assert_eq!(align_of::<UiInstance>(), 16);
        assert_eq!(size_of::<SdfInstance>(), 96);
        assert_eq!(align_of::<SdfInstance>(), 16);
        assert_eq!(size_of::<GlyphInstance>(), 24);
        assert_eq!(align_of::<GlyphInstance>(), 4);
        assert_eq!(GlyphInstance::pack_u16_pair(0x00AB, 0x00CD), 0x00CD_00AB);
    }

    #[test]
    fn canonical_material_constants_and_sdf_instance_roundtrip() {
        assert_eq!(MATERIAL_SOLID, 0);
        assert_eq!(MATERIAL_LIQUID_GLASS, 1);
        assert_eq!(MATERIAL_ACRYLIC, 2);
        assert_eq!(MATERIAL_MICA, 3);

        for kind in [
            MATERIAL_SOLID,
            MATERIAL_LIQUID_GLASS,
            MATERIAL_ACRYLIC,
            MATERIAL_MICA,
        ] {
            let ui = UiInstance {
                bounds: [100.0, 80.0, 200.0, 120.0],
                corner_radii: [12.0, 12.0, 12.0, 12.0],
                tint_rgba: [0.2, 0.3, 0.4, 0.42],
                refraction_ior: 1.45,
                material_flags: UiInstance::pack_material_flags(kind),
                depth_and_rim: UiInstance::pack_depth_and_rim_px(7, 1.5),
                ..UiInstance::default()
            };
            assert_eq!(ui.material_kind(), kind);
            assert_eq!(ui.depth(), 7);
            assert_eq!(ui.explicit_border_width_px(), Some(1.5));

            let sdf = SdfInstance::from_ui_instance(&ui, 1280.0, 720.0);
            assert_eq!(sdf.material_kind(), kind);
            assert!((sdf.border_width_px() - 1.5).abs() < 1e-6);
            assert!((sdf.fill_color[3] - 0.42).abs() < 1e-6);
            assert!((sdf.shadow_blur_px() - 0.0).abs() < 1e-6);
            assert!((sdf.size_and_ior[0] - 200.0).abs() < 1e-6);
            assert!((sdf.size_and_ior[1] - 120.0).abs() < 1e-6);

            let switched = ui.with_material_kind(MATERIAL_MICA);
            assert_eq!(switched.material_kind(), MATERIAL_MICA);
        }

        // Legacy shift-only encoding remains readable.
        let legacy = UiInstance {
            material_flags: MATERIAL_ACRYLIC << 12,
            ..UiInstance::default()
        };
        assert_eq!(legacy.material_kind(), MATERIAL_ACRYLIC);
    }

    #[test]
    fn glyph_instance_band_uv_bounds_match_cells() {
        let cases = [
            (
                GlyphInstance::BAND_TAG_DYNAMIC,
                10_u16,
                20_u16,
                16_u16,
                18_u16,
            ),
            (
                GlyphInstance::BAND_TAG_CAPTION,
                24_u16,
                56_u16,
                24_u16,
                28_u16,
            ),
            (
                GlyphInstance::BAND_TAG_BODY,
                64_u16,
                512_u16,
                32_u16,
                36_u16,
            ),
            (
                GlyphInstance::BAND_TAG_TITLE,
                88_u16,
                1152_u16,
                44_u16,
                48_u16,
            ),
        ];
        for (tag, ax, ay, cw, ch) in cases {
            let g = GlyphInstance {
                pos_xy: [10.0, 20.0],
                size_wh_packed: GlyphInstance::pack_u16_pair(16, 18),
                atlas_xy_packed: GlyphInstance::pack_u16_pair(ax, ay),
                color_rgba8: 0xFFFF_FFFF,
                clip_and_depth: GlyphInstance::pack_band_tag(tag),
            };
            assert_eq!(g.atlas_wh(), (cw, ch));
            assert_eq!(
                g.uv_min(2048.0),
                [f32::from(ax) / 2048.0, f32::from(ay) / 2048.0]
            );
            assert_eq!(
                g.uv_max(2048.0),
                [f32::from(ax + cw) / 2048.0, f32::from(ay + ch) / 2048.0]
            );
        }
    }

    #[test]
    fn glyph_instance_clip_depth_and_band_tag_roundtrip_without_collision() {
        let tags = [
            (GlyphInstance::BAND_TAG_DYNAMIC, (16_u16, 18_u16)),
            (GlyphInstance::BAND_TAG_CAPTION, (24_u16, 28_u16)),
            (GlyphInstance::BAND_TAG_BODY, (32_u16, 36_u16)),
            (GlyphInstance::BAND_TAG_TITLE, (44_u16, 48_u16)),
        ];
        let clips = [0_u16, 1, 0x55AA, 0xAA55, u16::MAX];
        let depths = [
            0_u16,
            1,
            0x1234,
            0x2AAA,
            GlyphInstance::MAX_DEPTH,
            0x4000,
            u16::MAX,
        ];
        for (tag, expected_wh) in tags {
            for clip in clips {
                for depth in depths {
                    let g = GlyphInstance {
                        pos_xy: [0.0, 0.0],
                        size_wh_packed: GlyphInstance::pack_u16_pair(16, 18),
                        atlas_xy_packed: GlyphInstance::pack_u16_pair(0, 0),
                        color_rgba8: 0xFFFF_FFFF,
                        clip_and_depth: GlyphInstance::pack_clip_depth_band(clip, depth, tag),
                    };
                    assert_eq!(g.clip_index(), clip);
                    assert_eq!(g.depth(), depth.min(GlyphInstance::MAX_DEPTH));
                    assert_eq!(g.band_tag(), tag);
                    assert_eq!(g.atlas_wh(), expected_wh);
                }
            }
        }
    }

    #[test]
    fn sdf_instance_clamps_edge_case_radii_and_thin_bounds() {
        let radii_cases = [
            (0.0_f32, 0.0_f32),
            (1.0, 1.0),
            (-8.0, 0.0),
            (f32::NAN, 0.0),
            (9_999.0, 20.0),
        ];
        for (input_r, expected_std) in radii_cases {
            let std_inst = UiInstance {
                bounds: [10.0, 12.0, 80.0, 40.0],
                corner_radii: [input_r; 4],
                material_flags: UiInstance::pack_material_flags(MATERIAL_LIQUID_GLASS),
                refraction_ior: 1.45,
                ..UiInstance::default()
            };
            let sdf = SdfInstance::from_ui_instance(&std_inst, 1280.0, 720.0);
            for r in sdf.corner_radius {
                assert!((r - expected_std).abs() < 1e-6);
            }
            for vp in [1.0_f32, 1280.0] {
                for bounds in [
                    [0.0_f32, 0.0, 1.0, 24.0],
                    [0.0, 0.0, 1.0, 1.0],
                    [0.0, 0.0, 0.0, 0.0],
                ] {
                    let thin = UiInstance {
                        bounds,
                        corner_radii: [input_r; 4],
                        material_flags: UiInstance::pack_material_flags(MATERIAL_LIQUID_GLASS),
                        refraction_ior: 1.45,
                        ..UiInstance::default()
                    };
                    let tsdf = SdfInstance::from_ui_instance(&thin, vp, vp);
                    for r in tsdf.corner_radius {
                        assert!(r.is_finite());
                        assert!((0.0..=0.5).contains(&r));
                    }
                    assert!(tsdf.rect_ndc.iter().all(|v| v.is_finite()));
                    assert!(tsdf.size_and_ior.iter().all(|v| v.is_finite()));
                }
            }
        }
    }
}