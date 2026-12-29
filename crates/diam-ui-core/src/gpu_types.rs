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
    use super::{GlyphInstance, UiInstance};
    use core::mem::{align_of, size_of};

    #[test]
    fn gpu_instance_layouts_match_spec() {
        assert_eq!(size_of::<UiInstance>(), 96);
        assert_eq!(align_of::<UiInstance>(), 16);
        assert_eq!(size_of::<GlyphInstance>(), 24);
        assert_eq!(align_of::<GlyphInstance>(), 4);
        assert_eq!(GlyphInstance::pack_u16_pair(0x00AB, 0x00CD), 0x00CD_00AB);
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
}