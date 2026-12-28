// Copyright (C) 2026 DiamTek / Alexéy Shishkin
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiamTek-Commercial
// Opaque solid rounded-panel shader with Early-Z support (Spec Section 5.8).

struct FragmentIn {
    @location(0) local_pos: vec2<f32>,
    @location(1) half_size: vec2<f32>,
    @location(2) radius: f32,
    @location(3) tint_rgba: vec4<f32>,
    @location(4) border_rgba: vec4<f32>,
}

fn sdf_rounded_box(p: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
    let q = abs(p) - b + vec2<f32>(r, r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

@fragment
fn fs_main(in: FragmentIn) -> @location(0) vec4<f32> {
    let d = sdf_rounded_box(in.local_pos, in.half_size, in.radius);
    let alpha = clamp(0.5 - d, 0.0, 1.0);
    let rim = clamp(1.0 - abs(d + 0.5), 0.0, 1.0);
    let base = in.tint_rgba + in.border_rgba * rim * 0.25;
    return base * alpha;
}