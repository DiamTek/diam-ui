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

//! Zero-dependency deterministic benchmark harness for `diam-ui` covering
//! reactive signal fan-out, dGPU Liquid Glass scene optimization, iGPU
//! dirty-tile caret blinking, 1,000,000-row virtualized scrolling, and
//! `DoctorReport` JSON diagnostics.

use std::time::Instant;

use diam_ui::app::App;
use diam_ui::core::cull::TileGrid;
use diam_ui::core::geometry::{Color, Rect};
use diam_ui::core::gpu_types::UiInstance;
use diam_ui::fluent::ListView;
use diam_ui::gpu::optimizer::{HollowRimSplit, SceneOptimizer};
use diam_ui::reactive::Runtime;
use diam_ui::sw::{Framebuffer, LiquidGlassParams, draw_liquid_glass_hollow_rim};

fn bench_signal_fanout() {
    let mut rt = Runtime::new();
    let root = rt.create_signal(0_u64);
    let mut memos = Vec::with_capacity(1_000);
    for i in 0_u64..1_000 {
        memos.push(rt.create_memo(move |r| r.get(root).unwrap_or(0).wrapping_add(i)));
    }
    let start = Instant::now();
    for step in 1_u64..=200 {
        let _ = rt.set(root, step);
    }
    let elapsed = start.elapsed();
    let last_val = memos
        .last()
        .copied()
        .and_then(|m| rt.get_memo(m))
        .unwrap_or(0);
    println!(
        "bench_signal_fanout: 200 updates x 1000 memos total={elapsed:.2?} per_flush={:.2}us checksum={last_val}",
        elapsed.as_secs_f64() * 1_000_000.0 / 200.0
    );
}

fn bench_liquid_glass_dgpu() {
    let mut cards = Vec::with_capacity(500);
    for i in 0_u32..500 {
        #[allow(clippy::cast_precision_loss)]
        let x = ((i % 25) * 48) as f32;
        #[allow(clippy::cast_precision_loss)]
        let y = ((i / 25) * 32) as f32;
        cards.push(UiInstance {
            bounds: [x, y, 160.0, 120.0],
            tint_rgba: [0.9, 0.95, 1.0, 0.25],
            depth_and_rim: i,
            ..UiInstance::default()
        });
    }
    let mut optimizer = SceneOptimizer::new();
    let Ok(mut grid) = TileGrid::new(1280, 720, 2) else {
        return;
    };
    let mut dirty = Vec::new();
    let card_rect = Rect::new(0.0, 0.0, 160.0, 120.0);
    let offload = HollowRimSplit::split(card_rect, 12.0).interior_area_ratio(card_rect);

    let start = Instant::now();
    for frame in 0_u64..100 {
        let _ = optimizer.optimize(&cards);
        grid.begin_frame();
        for (idx, inst) in cards.iter().enumerate() {
            let r = Rect::new(
                inst.bounds[0],
                inst.bounds[1],
                inst.bounds[2],
                inst.bounds[3],
            );
            grid.record_instance(r, u64::try_from(idx).unwrap_or(0) ^ frame);
        }
        let img = usize::try_from(frame % 2).unwrap_or(0);
        let _ = grid.diff_dirty_tiles(img, &mut dirty);
    }
    let opt_elapsed = start.elapsed();

    let Ok(mut fb) = Framebuffer::new(160, 120) else {
        return;
    };
    fb.clear(Color::new(0.12, 0.18, 0.28, 1.0));
    let backdrop = fb.snapshot();
    let params = LiquidGlassParams {
        tint: Color::new(0.92, 0.96, 1.0, 0.22),
        radius: 12.0,
        ior: 1.45,
        rim_width: 12.0,
    };
    let sw_start = Instant::now();
    draw_liquid_glass_hollow_rim(
        &mut fb,
        &backdrop,
        Rect::new(16.0, 16.0, 128.0, 88.0),
        params,
    );
    let sw_elapsed = sw_start.elapsed();

    println!(
        "bench_liquid_glass_dgpu: 100 frames x 500 cards total={opt_elapsed:.2?} per_frame={:.2}us offload={:.1}% sw_card={sw_elapsed:.2?}",
        opt_elapsed.as_secs_f64() * 1_000_000.0 / 100.0,
        offload * 100.0
    );
}

fn bench_potato_igpu_glass() {
    let Ok(mut grid) = TileGrid::new(1280, 720, 2) else {
        return;
    };
    let mut dirty = Vec::new();
    let mut widgets = Vec::with_capacity(250);
    for i in 0_u32..250 {
        #[allow(clippy::cast_precision_loss)]
        let x = ((i % 25) * 50) as f32;
        #[allow(clippy::cast_precision_loss)]
        let y = ((i / 25) * 70) as f32;
        widgets.push((Rect::new(x, y, 44.0, 60.0), u64::from(i) + 1));
    }

    // Warm both swapchain image histories.
    for img in 0..2 {
        grid.begin_frame();
        for &(r, h) in &widgets {
            grid.record_instance(r, h);
        }
        let _ = grid.diff_dirty_tiles(img, &mut dirty);
    }

    let caret = Rect::new(100.0, 100.0, 2.0, 20.0);
    let mut max_dirty = 0_usize;
    let start = Instant::now();
    for frame in 0_u64..120 {
        grid.begin_frame();
        for &(r, h) in &widgets {
            grid.record_instance(r, h);
        }
        if frame % 2 == 0 {
            grid.record_instance(caret, 0xCAFE_BABE);
        }
        let img = usize::try_from(frame % 2).unwrap_or(0);
        if grid.diff_dirty_tiles(img, &mut dirty).is_ok() && dirty.len() > max_dirty {
            max_dirty = dirty.len();
        }
    }
    let elapsed = start.elapsed();
    println!(
        "bench_potato_igpu_glass: 120 caret frames x 250 widgets total={elapsed:.2?} per_frame={:.2}us max_dirty_tiles={max_dirty}",
        elapsed.as_secs_f64() * 1_000_000.0 / 120.0
    );
}

fn bench_virtual_list_1m() {
    let list = ListView {
        item_count: 1_000_000,
        item_height: 36.0,
        overscan: 2,
    };
    let start = Instant::now();
    let mut checksum = 0_usize;
    for i in 0_u32..10_000 {
        #[allow(clippy::cast_precision_loss)]
        let scroll_y = (i * 3_500) as f32;
        let range = list.visible_range(scroll_y, 720.0);
        checksum = checksum.wrapping_add(range.indices.end - range.indices.start);
    }
    let elapsed = start.elapsed();
    println!(
        "bench_virtual_list_1m: 10000 scrolls total={elapsed:.2?} per_scroll={:.1}ns checksum={checksum}",
        elapsed.as_secs_f64() * 1_000_000_000.0 / 10_000.0
    );
}

fn main() {
    bench_signal_fanout();
    bench_liquid_glass_dgpu();
    bench_potato_igpu_glass();
    bench_virtual_list_1m();
    println!(
        "doctor_report: {}",
        App::new("diam-ui-bench").doctor().to_json()
    );
}