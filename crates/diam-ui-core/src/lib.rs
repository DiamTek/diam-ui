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

//! Zero-dependency `#![no_std]` core primitives for `diam-ui`.

#![no_std]

extern crate alloc;

pub mod arena;
pub mod cull;
pub mod dirty;
pub mod error;
pub mod frame_arena;
pub mod geometry;
pub mod gpu_types;
pub mod integrity;
pub mod sensitive;
pub mod tree;

pub use arena::{Arena, MAX_ARENA_CAPACITY, NodeId};
pub use cull::{OccluderList, TILE_SIZE, TileCoord, TileGrid};
pub use dirty::DirtyFlags;
pub use error::DiamUiError;
pub use frame_arena::{FrameArena, INITIAL_FRAME_ARENA_CAPACITY, MAX_FRAME_ARENA_CAPACITY};
pub use geometry::{Color, Constraints, Point, Rect, Size};
pub use gpu_types::{
    GlyphInstance, MATERIAL_ACRYLIC, MATERIAL_KIND_MASK, MATERIAL_KIND_SHIFT,
    MATERIAL_LIQUID_GLASS, MATERIAL_MICA, MATERIAL_SOLID, SdfInstance, UiInstance,
};
pub use integrity::{
    SHADER_BUNDLE_MAGIC, SHADER_BUNDLE_VERSION, SHADER_ENTRY_SIZE, SHADER_HEADER_SIZE,
    ShaderBundle, ShaderBundleHeader, ShaderEntry, ShaderStage, ShaderTarget, crc32c,
    parse_and_verify_shader_bundle, sha256,
};
pub use sensitive::SensitiveBuffer;
pub use tree::{MAX_TREE_DEPTH, NodeTree, TreeNode};