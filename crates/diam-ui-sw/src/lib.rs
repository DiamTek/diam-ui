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

//! Deterministic `#![no_std]` CPU software rasterizer implementing Spec Section 5.8
//! materials, SDF anti-aliasing, Dual-Kawase blur, Acrylic, Liquid Glass, and `R8` glyphs.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod framebuffer;
pub mod raster;

pub use framebuffer::{Framebuffer, TILE_SIZE};
pub use raster::{
    AcrylicParams, LiquidGlassParams, blit_glyph_r8, draw_acrylic_panel, draw_liquid_glass_full,
    draw_liquid_glass_hollow_rim, draw_rounded_rect, ign_noise, kawase_downsample, kawase_upsample,
    linear_to_srgb, schlick_fresnel, sdf_rounded_box,
};