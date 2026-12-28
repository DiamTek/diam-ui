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
// along with this program.  If not, see https://www.gnu.org/licenses/.

//! Runnable `WinUI` 3 Fluent 2 + Liquid Glass desktop showcase example.

use diam_ui_core::error::DiamUiError;
use diam_ui_core::geometry::Color;
use diam_ui_core::gpu_types::UiInstance;
use diam_ui_core::sensitive::SensitiveBuffer;
use diam_ui_fluent::{FluentTheme, ThemeMode};
use diam_ui_hal::BackdropMode;

fn build_showcase_scene(width: f32, height: f32) -> Vec<UiInstance> {
    let mut instances = Vec::new();
    let theme = FluentTheme::dark(Color::new(0.0, 0.47, 0.84, 1.0));
    let secret = SensitiveBuffer::new();
    let _ = secret.len();

    // Sidebar Acrylic panel
    instances.push(UiInstance {
        bounds: [16.0, 16.0, 260.0, (height - 32.0).max(100.0)],
        corner_radii: [14.0, 14.0, 14.0, 14.0],
        tint_rgba: [0.16, 0.17, 0.21, theme.acrylic_tint_opacity],
        material_flags: 1 << 12,
        ..UiInstance::default()
    });

    // Floating Liquid Glass toolbar card
    instances.push(UiInstance {
        bounds: [296.0, 20.0, (width - 316.0).max(120.0), 68.0],
        corner_radii: [16.0, 16.0, 16.0, 16.0],
        tint_rgba: [0.22, 0.26, 0.34, 0.38],
        refraction_ior: 1.45,
        material_flags: 2 << 12,
        ..UiInstance::default()
    });

    // Content cards demonstrating solid Early-Z + theme accent
    for i in 0_u8..4 {
        let fi = f32::from(i);
        let x = 296.0 + fi * 220.0;
        let tint_rgba = if i == 0 {
            [theme.accent.r, theme.accent.g, theme.accent.b, 1.0]
        } else {
            [0.13 + fi * 0.02, 0.15, 0.20, 1.0]
        };
        instances.push(UiInstance {
            bounds: [x, 112.0, 204.0, 168.0],
            corner_radii: [12.0, 12.0, 12.0, 12.0],
            tint_rgba,
            material_flags: 0,
            ..UiInstance::default()
        });
    }

    instances
}

fn main() -> Result<(), DiamUiError> {
    let app = diam_ui::App::new("diam-ui Fluent 2 + Liquid Glass Showcase")
        .backdrop(BackdropMode::Auto)
        .theme(ThemeMode::Dark)
        .size(1280, 720);

    if std::env::args().any(|a| a == "--headless") {
        let scene = build_showcase_scene(1280.0, 720.0);
        let rec = app.run_headless_frames(3, &scene)?;
        println!("{}", app.doctor().to_json());
        println!("recorded_frames={}", rec.total_recorded());
        return Ok(());
    }

    #[allow(clippy::cast_precision_loss)]
    let rec = app.run(|cfg| build_showcase_scene(cfg.width as f32, cfg.height as f32))?;
    println!("closed_after_frames={}", rec.total_recorded());
    Ok(())
}