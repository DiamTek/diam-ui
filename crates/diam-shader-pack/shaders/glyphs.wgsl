// Copyright (C) 2026 DiamTek / Alexéy Shishkin
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiamTek-Commercial
// Compact 24-byte GlyphInstance R8 atlas blit shader.

@group(0) @binding(0) var atlas_tex: texture_2d<f32>;
@group(0) @binding(1) var atlas_sampler: sampler;

@fragment
fn fs_main(
    @location(0) uv: vec2<f32>,
    @location(1) color_rgba: vec4<f32>,
) -> @location(0) vec4<f32> {
    let coverage = textureSample(atlas_tex, atlas_sampler, uv).r;
    return color_rgba * coverage;
}