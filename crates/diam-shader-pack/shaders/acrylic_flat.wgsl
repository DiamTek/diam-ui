// Copyright (C) 2026 DiamTek / Alexéy Shishkin
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiamTek-Commercial
// 4-layer Fluent 2 Acrylic shader: blur + luminosity + tint + IGN ALU noise + bevel.

@group(0) @binding(0) var backdrop_tex: texture_2d<f32>;
@group(0) @binding(1) var backdrop_sampler: sampler;

fn ign_noise(frag_xy: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(frag_xy, vec2<f32>(0.06711056, 0.00583715))));
}

@fragment
fn fs_main(
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) tint_rgba: vec4<f32>,
    @location(2) border_rgba: vec4<f32>,
    @location(3) dist: f32,
) -> @location(0) vec4<f32> {
    let blur = textureSample(backdrop_tex, backdrop_sampler, uv);
    let luma = dot(blur.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let lum_layer = mix(blur.rgb, vec3<f32>(luma), 0.15);
    let tinted = mix(lum_layer, tint_rgba.rgb, tint_rgba.a);
    let grain = (ign_noise(pos.xy) - 0.5) * 0.025;
    let bevel = clamp(1.0 - abs(dist + 0.5), 0.0, 1.0) * border_rgba.rgb;
    let rgb = clamp(tinted + vec3<f32>(grain) + bevel, vec3<f32>(0.0), vec3<f32>(1.0));
    let aa = clamp(0.5 - dist, 0.0, 1.0);
    return vec4<f32>(rgb * aa, aa);
}