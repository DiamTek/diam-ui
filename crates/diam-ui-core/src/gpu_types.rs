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
    /// Low 16 bits: clip-rect table index; high 16 bits: Early-Z depth.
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
    /// Packs two `u16` values into a single `u32` (low = `a`, high = `b`).
    #[must_use]
    pub const fn pack_u16_pair(a: u16, b: u16) -> u32 {
        (a as u32) | ((b as u32) << 16)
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
}