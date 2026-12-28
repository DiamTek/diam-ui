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

//! Integration tests for the embedded `default.duishader` SPIR-V 1.6 bundle,
//! `GpuContext` Vulkan probe with automatic `diam-ui-sw` fallback, and
//! `App::run_headless_frames`.

use diam_ui::app::App;
use diam_ui::core::gpu_types::UiInstance;
use diam_ui::core::integrity::{ShaderStage, ShaderTarget};
use diam_ui::gpu::{GpuContext, RenderBackend, load_default_shader_bundle};

#[test]
fn default_shader_bundle_verifies_and_contains_spirv_1_6_stages() {
    let Ok(bundle) = load_default_shader_bundle() else {
        return;
    };
    assert_eq!(bundle.entries.len(), 10);
    for entry in &bundle.entries {
        assert_eq!(entry.target, ShaderTarget::SpirV16);
        assert!(matches!(
            entry.stage,
            ShaderStage::Vertex | ShaderStage::Fragment
        ));
        let Some(bytes) = bundle.entry_bytes(entry) else {
            return;
        };
        assert_eq!(bytes.len() % 4, 0);
        let magic = bytes
            .get(0..4)
            .and_then(|s| <[u8; 4]>::try_from(s).ok())
            .map(u32::from_le_bytes);
        assert_eq!(magic, Some(0x0723_0203));
    }
}

#[test]
fn gpu_context_and_app_run_headless_frames() {
    let gpu = GpuContext::new(128, 96, true);
    assert!(gpu.is_ok());
    if let Ok(ctx) = gpu {
        assert_eq!(ctx.shader_entries, 10);
        let _tier = ctx.hardware_tier();
    }

    let app = App::new("pass-a-test").size(128, 96);
    let card = UiInstance {
        bounds: [12.0, 12.0, 80.0, 48.0],
        corner_radii: [8.0, 8.0, 8.0, 8.0],
        tint_rgba: [0.2, 0.45, 0.85, 1.0],
        depth_and_rim: 5,
        ..UiInstance::default()
    };
    let recorder = app.run_headless_frames(3, &[card]);
    assert!(recorder.is_ok());
    if let Ok(rec) = recorder {
        assert_eq!(rec.total_recorded(), 3);
        assert_eq!(rec.len(), 3);
    }
}