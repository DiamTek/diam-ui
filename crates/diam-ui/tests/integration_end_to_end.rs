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

//! End-to-end integration tests exercising the reactive, motion, layout,
//! occlusion/dirty-tile, software rasterizer parity, embedded engine loop,
//! `DoctorReport`, and `FlightRecorder` pipelines.

use diam_ui::app::{
    App, EmbeddedFrameInput, FLIGHT_RECORDER_CAPACITY, FlightFrame, FlightRecorder,
    process_embedded_frame,
};
use diam_ui::core::cull::{TileCoord, TileGrid};
use diam_ui::core::frame_arena::FrameArena;
use diam_ui::core::geometry::{Color, Constraints, Rect, Size};
use diam_ui::core::gpu_types::UiInstance;
use diam_ui::core::tree::NodeTree;
use diam_ui::gpu::HardwareTier;
use diam_ui::gpu::optimizer::{HollowRimSplit, SceneOptimizer};
use diam_ui::layout::{MeasureCache, Orientation, StackPanel, run_arrange, run_measure};
use diam_ui::motion::{MotionEngine, SpringConfig, SpringState};
use diam_ui::reactive::Runtime;
use diam_ui::sw::{
    Framebuffer, LiquidGlassParams, draw_liquid_glass_full, draw_liquid_glass_hollow_rim,
};

#[test]
fn end_to_end_pipeline_steady_state_dirty_tiles_and_swapchain_tracking() {
    let mut rt = Runtime::new();
    let offset_sig = rt.create_signal(0.0_f64);
    let doubled_memo = rt.create_memo(move |r| r.get(offset_sig).unwrap_or(0.0) * 2.0);
    assert!(rt.set(offset_sig, 12.0).is_ok());
    assert_eq!(rt.get_memo(doubled_memo), Some(24.0));

    let mut motion = MotionEngine::new();
    let handle = motion.add_spring(
        SpringState {
            position: 0.0,
            velocity: 0.0,
            target: 24.0,
        },
        SpringConfig {
            stiffness: 300.0,
            damping: 26.0,
            mass: 1.0,
        },
    );
    motion.step(0.016);
    assert!(motion.position(handle).is_some_and(|p| p > 0.0));

    let mut tree = NodeTree::new();
    let Ok(root) = tree.create_node() else {
        return;
    };
    tree.set_root(Some(root));
    let Ok(child) = tree.create_node() else {
        return;
    };
    let _ = tree.append_child(root, child);
    let mut cache = MeasureCache::new();
    let solver = StackPanel {
        orientation: Orientation::Vertical,
        spacing: 4.0,
        child_default_size: Size::new(120.0, 32.0),
    };
    let measured = run_measure(
        &solver,
        &mut tree,
        &mut cache,
        root,
        Constraints::new(0.0, 256.0, 0.0, 256.0),
    );
    assert_eq!(measured, Size::new(120.0, 32.0));
    run_arrange(&solver, &mut tree, root, Rect::new(0.0, 0.0, 256.0, 256.0));

    let mut optimizer = SceneOptimizer::new();
    let front = UiInstance {
        bounds: [0.0, 0.0, 200.0, 200.0],
        tint_rgba: [0.1, 0.1, 0.1, 1.0],
        depth_and_rim: 10,
        ..UiInstance::default()
    };
    let occluded = UiInstance {
        bounds: [16.0, 16.0, 64.0, 64.0],
        tint_rgba: [0.5, 0.5, 0.5, 1.0],
        depth_and_rim: 1,
        ..UiInstance::default()
    };
    let frame = optimizer.optimize(&[occluded, front]);
    assert_eq!(frame.culled_count, 1);
    assert_eq!(frame.opaque.len(), 1);
    assert!(optimizer.backdrop_needs_blur(0xABCD));
    assert!(!optimizer.backdrop_needs_blur(0xABCD));

    // Steady-state FrameArena reuse produces zero backing reallocations.
    let mut frame_arena = FrameArena::new();
    let initial_cap = frame_arena.capacity();
    for _ in 0..100 {
        let alloc_res = frame_arena.alloc_bytes(256, 16);
        assert!(alloc_res.is_ok());
        frame_arena.reset();
        assert_eq!(frame_arena.bytes_used(), 0);
        assert_eq!(frame_arena.capacity(), initial_cap);
    }

    // Verify independent per-swapchain-image tracking for both 2-buffer and 3-buffer grids.
    for swapchain_images in [2_usize, 3_usize] {
        let Ok(mut grid) = TileGrid::new(256, 256, swapchain_images) else {
            return;
        };
        let mut dirty = Vec::new();
        grid.begin_frame();
        grid.record_instance(Rect::new(0.0, 0.0, 128.0, 128.0), 0x1001);
        for img in 0..swapchain_images {
            assert!(grid.diff_dirty_tiles(img, &mut dirty).is_ok());
            assert_eq!(dirty.len(), 64);
            assert!(grid.diff_dirty_tiles(img, &mut dirty).is_ok());
            assert_eq!(dirty.len(), 0);
        }

        // Mutate a single small widget inside one 32×32 tile.
        grid.begin_frame();
        grid.record_instance(Rect::new(0.0, 0.0, 128.0, 128.0), 0x1001);
        grid.record_instance(Rect::new(34.0, 34.0, 12.0, 12.0), 0x2002);
        assert!(grid.diff_dirty_tiles(0, &mut dirty).is_ok());
        assert_eq!(dirty, [TileCoord { x: 1, y: 1 }]);
    }
}

#[test]
fn hollow_rim_liquid_glass_pixel_parity() {
    let width = 160_u32;
    let height = 120_u32;
    let Ok(mut fb_full) = Framebuffer::new(width, height) else {
        return;
    };
    let Ok(mut fb_split) = Framebuffer::new(width, height) else {
        return;
    };

    for y in 0..height {
        for x in 0..width {
            #[allow(clippy::cast_precision_loss)]
            let r = (x as f32) / (width as f32);
            #[allow(clippy::cast_precision_loss)]
            let g = (y as f32) / (height as f32);
            let b = if ((x / 8) + (y / 8)) % 2 == 0 {
                0.75
            } else {
                0.25
            };
            let px = Color::new(r, g, b, 1.0);
            fb_full.blend_pixel(x, y, px);
            fb_split.blend_pixel(x, y, px);
        }
    }
    let backdrop = fb_full.snapshot();

    let card = Rect::new(20.0, 16.0, 120.0, 88.0);
    let params = LiquidGlassParams {
        tint: Color::new(0.92, 0.96, 1.0, 0.22),
        radius: 14.0,
        ior: 1.45,
        rim_width: 10.0,
    };

    assert!(HollowRimSplit::split(card, params.rim_width).interior_area_ratio(card) > 0.5);

    draw_liquid_glass_full(&mut fb_full, &backdrop, card, params);
    draw_liquid_glass_hollow_rim(&mut fb_split, &backdrop, card, params);

    let full_rgba = fb_full.to_srgb_rgba8();
    let split_rgba = fb_split.to_srgb_rgba8();
    assert_eq!(full_rgba.len(), split_rgba.len());

    let mut max_delta = 0_u8;
    for (&a, &b) in full_rgba.iter().zip(split_rgba.iter()) {
        let delta = a.abs_diff(b);
        if delta > max_delta {
            max_delta = delta;
        }
    }
    assert!(
        max_delta <= 1,
        "hollow-rim parity exceeded 1/255: max_delta={max_delta}"
    );
}

#[test]
fn embedded_engine_loop_capture_vs_passthrough() {
    let gameplay = process_embedded_frame(EmbeddedFrameInput {
        width: 1920,
        height: 1080,
        dt_seconds: 0.016,
        pointer_over_ui: false,
        keyboard_focused: false,
    });
    assert!(!gameplay.wants_pointer);
    assert!(!gameplay.wants_keyboard);

    let hover = process_embedded_frame(EmbeddedFrameInput {
        width: 1920,
        height: 1080,
        dt_seconds: 0.016,
        pointer_over_ui: true,
        keyboard_focused: false,
    });
    assert!(hover.wants_pointer);
    assert!(!hover.wants_keyboard);

    let focused = process_embedded_frame(EmbeddedFrameInput {
        width: 1920,
        height: 1080,
        dt_seconds: 0.016,
        pointer_over_ui: true,
        keyboard_focused: true,
    });
    assert!(focused.wants_pointer);
    assert!(focused.wants_keyboard);
}

#[test]
fn doctor_report_json_and_flight_recorder_wraparound() {
    let report = App::new("e2e")
        .hardware_tier(HardwareTier::Tier2PotatoIGPU)
        .disable_pipeline_cache(true)
        .doctor();
    let json = report.to_json();
    assert!(json.contains("\"version\":\"0.1.0\""));
    assert!(json.contains("\"a11y_bridge\""));
    assert!(json.contains("\"hardware_tier\":\"tier2\""));
    assert!(json.contains("\"pipeline_cache_disabled\":true"));

    let mut recorder = FlightRecorder::new();
    let total = FLIGHT_RECORDER_CAPACITY + 128;
    for i in 0..total {
        recorder.record(FlightFrame {
            frame_index: u64::try_from(i).unwrap_or(0),
            frame_ms: 2.5,
            dirty_tiles: 4,
        });
    }
    assert_eq!(recorder.len(), FLIGHT_RECORDER_CAPACITY);
    assert_eq!(recorder.total_recorded(), u64::try_from(total).unwrap_or(0));
}