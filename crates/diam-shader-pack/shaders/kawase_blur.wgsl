// Copyright (C) 2026 DiamTek / Alexéy Shishkin
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiamTek-Commercial
// Dual-Kawase downsample and upsample pyramid shader (Spec Section 5.8).

struct BlurUniforms {
    texel_size: vec2<f32>,
    offset: f32,
    _pad: f32,
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var<uniform> params: BlurUniforms;

@fragment
fn fs_downsample(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let half_px = params.texel_size * params.offset;
    var sum = textureSample(src_tex, src_sampler, uv) * 4.0;
    sum += textureSample(src_tex, src_sampler, uv - half_px);
    sum += textureSample(src_tex, src_sampler, uv + half_px);
    sum += textureSample(src_tex, src_sampler, uv + vec2<f32>(half_px.x, -half_px.y));
    sum += textureSample(src_tex, src_sampler, uv + vec2<f32>(-half_px.x, half_px.y));
    return sum * 0.125;
}

@fragment
fn fs_upsample(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let hp = params.texel_size * params.offset;
    var sum = vec4<f32>(0.0);
    sum += textureSample(src_tex, src_sampler, uv + vec2<f32>(-hp.x * 2.0, 0.0));
    sum += textureSample(src_tex, src_sampler, uv + vec2<f32>(-hp.x, hp.y)) * 2.0;
    sum += textureSample(src_tex, src_sampler, uv + vec2<f32>(0.0, hp.y * 2.0));
    sum += textureSample(src_tex, src_sampler, uv + vec2<f32>(hp.x, hp.y)) * 2.0;
    sum += textureSample(src_tex, src_sampler, uv + vec2<f32>(hp.x * 2.0, 0.0));
    sum += textureSample(src_tex, src_sampler, uv + vec2<f32>(hp.x, -hp.y)) * 2.0;
    sum += textureSample(src_tex, src_sampler, uv + vec2<f32>(0.0, -hp.y * 2.0));
    sum += textureSample(src_tex, src_sampler, uv + vec2<f32>(-hp.x, -hp.y)) * 2.0;
    return sum * (1.0 / 12.0);
}