// Copyright (C) 2026 DiamTek / Alexéy Shishkin
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiamTek-Commercial
// Hollow-rim Liquid Glass shader: Snell's-law refraction + Schlick Fresnel rim.

@group(0) @binding(0) var backdrop_tex: texture_2d<f32>;
@group(0) @binding(1) var backdrop_sampler: sampler;

fn schlick_fresnel(cos_theta: f32, ior: f32) -> f32 {
    let r0 = pow((1.0 - ior) / (1.0 + ior), 2.0);
    return r0 + (1.0 - r0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

@fragment
fn fs_main(
    @location(0) uv: vec2<f32>,
    @location(1) normal: vec2<f32>,
    @location(2) dist: f32,
    @location(3) ior: f32,
    @location(4) tint_rgba: vec4<f32>,
) -> @location(0) vec4<f32> {
    let eta = 1.0 / max(ior, 1.0);
    let refracted_uv = uv + normal * (1.0 - eta) * 0.04;
    let refracted = textureSample(backdrop_tex, backdrop_sampler, refracted_uv).rgb;
    let cos_theta = clamp(1.0 - length(normal), 0.0, 1.0);
    let fresnel = schlick_fresnel(cos_theta, max(ior, 1.0));
    let color = mix(refracted, tint_rgba.rgb, tint_rgba.a) + vec3<f32>(fresnel * 0.35);
    let aa = clamp(0.5 - dist, 0.0, 1.0);
    return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)) * aa, aa);
}