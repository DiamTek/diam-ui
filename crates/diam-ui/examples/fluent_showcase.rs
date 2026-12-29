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

//! Runnable `WinUI` 3 Fluent 2 + Liquid Glass interactive desktop showcase example.

use diam_ui_core::error::DiamUiError;
use diam_ui_core::geometry::Color;
use diam_ui_core::gpu_types::{GlyphInstance, UiInstance};
use diam_ui_core::sensitive::SensitiveBuffer;
use diam_ui_fluent::{FluentTheme, ThemeMode};
use diam_ui_gpu::{FramePacket, GpuContext, RenderBackend};
use diam_ui_hal::BackdropMode;
use diam_ui_text::{center_text_y, emit_text_glyphs, measure_text_width};

const NAV_TABS: [&str; 4] = ["Overview", "Materials", "Controls", "Telemetry"];

const COLOR_WHITE: u32 = 0xFFFF_FFFF;
const COLOR_MUTED: u32 = 0xFFB8_C0CC;
const COLOR_DARK_TEXT: u32 = 0xFF1A_1F26;

#[derive(Clone, Copy, Debug)]
struct RectF {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

impl RectF {
    const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    fn contains(self, px: f32, py: f32) -> bool {
        px >= self.x && px <= self.x + self.w && py >= self.y && py <= self.y + self.h
    }
}

/// Interactive state for the Fluent 2 + Liquid Glass showcase application.
#[derive(Clone, Debug)]
#[allow(clippy::struct_excessive_bools)]
pub struct ShowcaseState {
    /// Active navigation rail tab index (`0..4`).
    pub active_tab: usize,
    /// `true` when dark theme is enabled.
    pub dark_theme: bool,
    /// `true` when Liquid Glass material is active on hero cards.
    pub liquid_glass: bool,
    /// `true` when checkbox option is checked.
    pub show_specular_rim: bool,
    /// Click counter for the primary accent button.
    pub primary_clicks: u32,
    /// Click counter for the secondary/standard button.
    pub standard_clicks: u32,
    /// Click counter for the subtle ghost button.
    pub subtle_clicks: u32,
    /// Click counter for the glass button.
    pub glass_clicks: u32,
    /// Corner radius slider value in physical pixels (`0.0..=28.0`).
    pub corner_radius: f32,
    /// Tint opacity slider value (`0.15..=0.95`).
    pub tint_opacity: f32,
    /// Text input buffer.
    pub text_input: String,
    /// `true` when the text input holds keyboard focus.
    pub text_focused: bool,
    /// Currently hovered control ID (if any).
    pub hovered_id: Option<usize>,
    /// Currently dragged slider ID (`0` = corner radius, `1` = tint opacity).
    pub dragging_slider: Option<usize>,
    /// Last pointer position.
    pub pointer_xy: (f32, f32),
    /// Focus index for `Tab` traversal.
    pub focus_index: usize,
    /// Frame counter shown in telemetry.
    pub frame_count: u64,
    /// Last frame duration in milliseconds shown in telemetry.
    pub frame_ms: f32,
    /// Last frame dirty tiles.
    pub dirty_tiles: usize,
}

impl Default for ShowcaseState {
    fn default() -> Self {
        Self {
            active_tab: 0,
            dark_theme: true,
            liquid_glass: true,
            show_specular_rim: true,
            primary_clicks: 0,
            standard_clicks: 0,
            subtle_clicks: 0,
            glass_clicks: 0,
            corner_radius: 14.0,
            tint_opacity: 0.42,
            text_input: String::from("diam-ui Fluent 2"),
            text_focused: false,
            hovered_id: None,
            dragging_slider: None,
            pointer_xy: (0.0, 0.0),
            focus_index: 0,
            frame_count: 0,
            frame_ms: 16.6,
            dirty_tiles: 0,
        }
    }
}

impl ShowcaseState {
    /// Handles a pointer move event and updates hover / active slider dragging.
    pub fn on_pointer_move(&mut self, x: f32, y: f32) -> bool {
        self.pointer_xy = (x, y);
        if let Some(slider_id) = self.dragging_slider {
            self.update_slider(slider_id, x);
            return true;
        }
        let prev = self.hovered_id;
        self.hovered_id = Self::hit_test(x, y);
        prev != self.hovered_id
    }

    /// Handles a pointer button press at `(x, y)`.
    pub fn on_pointer_down(&mut self, x: f32, y: f32) -> bool {
        self.pointer_xy = (x, y);
        self.text_focused = false;
        let Some(id) = Self::hit_test(x, y) else {
            return false;
        };
        match id {
            0..=3 => self.active_tab = id,
            10 => self.primary_clicks = self.primary_clicks.saturating_add(1),
            11 => self.standard_clicks = self.standard_clicks.saturating_add(1),
            12 => self.subtle_clicks = self.subtle_clicks.saturating_add(1),
            13 => self.glass_clicks = self.glass_clicks.saturating_add(1),
            20 => self.liquid_glass = !self.liquid_glass,
            21 => self.dark_theme = !self.dark_theme,
            22 => self.show_specular_rim = !self.show_specular_rim,
            30 => {
                self.dragging_slider = Some(0);
                self.update_slider(0, x);
            }
            31 => {
                self.dragging_slider = Some(1);
                self.update_slider(1, x);
            }
            40 => self.text_focused = true,
            _ => return false,
        }
        true
    }

    /// Handles a pointer button release.
    pub fn on_pointer_up(&mut self) {
        self.dragging_slider = None;
    }

    /// Handles a character typed on the keyboard.
    pub fn on_char(&mut self, ch: char) -> bool {
        if !self.text_focused || ch.is_control() {
            return false;
        }
        if self.text_input.len() < 48 {
            self.text_input.push(ch);
            return true;
        }
        false
    }

    /// Handles `Backspace` when text input is focused.
    pub fn on_backspace(&mut self) -> bool {
        if !self.text_focused {
            return false;
        }
        self.text_input.pop().is_some()
    }

    /// Cycles keyboard focus (`Tab` / `Shift+Tab`).
    pub fn on_tab(&mut self, reverse: bool) {
        let count = 5_usize;
        self.focus_index = if reverse {
            (self.focus_index + count - 1) % count
        } else {
            (self.focus_index + 1) % count
        };
        self.text_focused = self.focus_index == 4;
    }

    fn update_slider(&mut self, slider_id: usize, x: f32) {
        let track_x = 320.0_f32;
        let track_w = 240.0_f32;
        let t = ((x - track_x) / track_w).clamp(0.0, 1.0);
        if slider_id == 0 {
            self.corner_radius = (t * 28.0).round();
        } else if slider_id == 1 {
            self.tint_opacity = 0.15 + t * 0.80;
        }
    }

    fn hit_test(x: f32, y: f32) -> Option<usize> {
        for i in 0..NAV_TABS.len() {
            #[allow(clippy::cast_precision_loss)]
            let r = RectF::new(28.0, 96.0 + (i as f32) * 46.0, 224.0, 38.0);
            if r.contains(x, y) {
                return Some(i);
            }
        }
        if RectF::new(320.0, 326.0, 152.0, 40.0).contains(x, y) {
            return Some(10);
        }
        if RectF::new(486.0, 326.0, 152.0, 40.0).contains(x, y) {
            return Some(11);
        }
        if RectF::new(652.0, 326.0, 152.0, 40.0).contains(x, y) {
            return Some(12);
        }
        if RectF::new(818.0, 326.0, 152.0, 40.0).contains(x, y) {
            return Some(13);
        }
        if RectF::new(320.0, 404.0, 200.0, 32.0).contains(x, y) {
            return Some(20);
        }
        if RectF::new(540.0, 404.0, 200.0, 32.0).contains(x, y) {
            return Some(21);
        }
        if RectF::new(760.0, 404.0, 220.0, 32.0).contains(x, y) {
            return Some(22);
        }
        if RectF::new(320.0, 470.0, 240.0, 26.0).contains(x, y) {
            return Some(30);
        }
        if RectF::new(320.0, 526.0, 240.0, 26.0).contains(x, y) {
            return Some(31);
        }
        if RectF::new(600.0, 472.0, 360.0, 40.0).contains(x, y) {
            return Some(40);
        }
        None
    }
}

fn push_rect(
    instances: &mut Vec<UiInstance>,
    r: RectF,
    radius: f32,
    tint: [f32; 4],
    material_kind: u32,
    refraction_ior: f32,
) {
    instances.push(UiInstance {
        bounds: [r.x, r.y, r.w, r.h],
        corner_radii: [radius, radius, radius, radius],
        tint_rgba: tint,
        refraction_ior,
        material_flags: material_kind << 12,
        ..UiInstance::default()
    });
}

#[allow(clippy::too_many_lines)]
fn build_showcase_scene(
    state: &ShowcaseState,
    width: f32,
    height: f32,
    backend_name: &str,
) -> (Vec<UiInstance>, Vec<GlyphInstance>) {
    let mut instances = Vec::new();
    let mut glyphs = Vec::with_capacity(4096);
    let theme = if state.dark_theme {
        FluentTheme::dark(Color::new(0.0, 0.47, 0.84, 1.0))
    } else {
        FluentTheme::light(Color::new(0.0, 0.42, 0.78, 1.0))
    };
    let secret = SensitiveBuffer::new();
    let _ = secret.len();

    let text_primary = if state.dark_theme {
        COLOR_WHITE
    } else {
        COLOR_DARK_TEXT
    };
    let text_muted = if state.dark_theme {
        COLOR_MUTED
    } else {
        0xFF44_4E5C
    };
    let card_bg = if state.dark_theme {
        [0.14, 0.16, 0.21, 0.96]
    } else {
        [0.95, 0.96, 0.98, 0.96]
    };
    let glass_bg = if state.dark_theme {
        [0.20, 0.24, 0.33, state.tint_opacity]
    } else {
        [0.90, 0.93, 0.98, state.tint_opacity]
    };
    let hero_mat = if state.liquid_glass { 2 } else { 1 };
    let rim_ior = if state.show_specular_rim { 1.45 } else { 1.0 };

    // Subtle ambient sheen behind the glass cards so DWM desktop translucency shines through.
    let orbs: [(f32, f32, f32, [f32; 3]); 3] = [
        (420.0, 180.0, 190.0, [0.08, 0.44, 0.96]),
        (760.0, 185.0, 175.0, [0.56, 0.18, 0.92]),
        (1060.0, 210.0, 165.0, [0.06, 0.72, 0.80]),
    ];
    for (cx, cy, r, rgb) in orbs {
        push_rect(
            &mut instances,
            RectF::new(cx - r, cy - r, r * 2.0, r * 2.0),
            r,
            [rgb[0], rgb[1], rgb[2], 0.028],
            0,
            1.0,
        );
    }

    // Left Acrylic navigation rail
    push_rect(
        &mut instances,
        RectF::new(16.0, 16.0, 252.0, (height - 32.0).max(120.0)),
        state.corner_radius,
        if state.dark_theme {
            [0.13, 0.14, 0.18, theme.acrylic_tint_opacity]
        } else {
            [0.90, 0.91, 0.94, 0.92]
        },
        1,
        1.0,
    );
    emit_text_glyphs(
        "diam-ui Showcase",
        34.0,
        32.0,
        1.0,
        text_primary,
        &mut glyphs,
    );
    emit_text_glyphs(
        "Fluent 2 + Glass",
        34.0,
        54.0,
        0.85,
        text_muted,
        &mut glyphs,
    );

    for (i, label) in NAV_TABS.iter().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let ry = 96.0 + (i as f32) * 46.0;
        let selected = state.active_tab == i;
        let hovered = state.hovered_id == Some(i);
        let bg = if selected {
            [theme.accent.r, theme.accent.g, theme.accent.b, 0.95]
        } else if hovered {
            [0.25, 0.28, 0.35, 0.65]
        } else {
            [0.0, 0.0, 0.0, 0.0]
        };
        if selected || hovered {
            push_rect(
                &mut instances,
                RectF::new(28.0, ry, 224.0, 38.0),
                8.0,
                bg,
                0,
                1.0,
            );
        }
        if selected {
            push_rect(
                &mut instances,
                RectF::new(28.0, ry + 9.0, 3.0, 20.0),
                1.5,
                [0.45, 0.80, 1.0, 1.0],
                0,
                1.0,
            );
        }
        let tc = if selected { COLOR_WHITE } else { text_primary };
        emit_text_glyphs(
            label,
            42.0,
            center_text_y(ry, 38.0, 1.0),
            1.0,
            tc,
            &mut glyphs,
        );
    }

    // Sidebar telemetry footer
    let metrics_y = (height - 132.0).max(320.0);
    push_rect(
        &mut instances,
        RectF::new(28.0, metrics_y, 224.0, 88.0),
        10.0,
        [0.10, 0.12, 0.16, 0.72],
        1,
        1.0,
    );
    let backend_line = format!("Backend: {backend_name}");
    let fps = if state.frame_ms > 0.1 {
        (1000.0 / state.frame_ms).min(999.0)
    } else {
        60.0
    };
    let frame_line = format!(
        "Frame: {} | {:.1} ms ({:.0} FPS)",
        state.frame_count, state.frame_ms, fps
    );
    let tiles_line = format!("Tiles: {} ({}x{})", state.dirty_tiles, width, height);
    emit_text_glyphs(
        &backend_line,
        40.0,
        metrics_y + 11.0,
        0.85,
        COLOR_WHITE,
        &mut glyphs,
    );
    emit_text_glyphs(
        &frame_line,
        40.0,
        metrics_y + 35.0,
        0.85,
        COLOR_MUTED,
        &mut glyphs,
    );
    emit_text_glyphs(
        &tiles_line,
        40.0,
        metrics_y + 58.0,
        0.85,
        COLOR_MUTED,
        &mut glyphs,
    );

    // Floating Liquid Glass header toolbar
    let content_w = (width - 308.0).max(400.0);
    push_rect(
        &mut instances,
        RectF::new(288.0, 16.0, content_w, 66.0),
        state.corner_radius,
        glass_bg,
        hero_mat,
        rim_ior,
    );
    let tab_title = NAV_TABS
        .get(state.active_tab)
        .copied()
        .unwrap_or("Overview");
    let header = format!("{tab_title} - Fluent 2 & Liquid Glass");
    emit_text_glyphs(
        &header,
        312.0,
        center_text_y(16.0, 66.0, 1.35),
        1.35,
        text_primary,
        &mut glyphs,
    );

    // Row of 4 material showcase cards
    let card_gap = 16.0_f32;
    let card_w = ((content_w - card_gap * 3.0) / 4.0).max(120.0);
    let cards: [(&str, &str, [f32; 4], u32); 4] = [
        (
            "Accent Solid",
            "Early-Z Opaque",
            [theme.accent.r, theme.accent.g, theme.accent.b, 1.0],
            0,
        ),
        (
            "Liquid Glass",
            "Refractive Rim",
            [
                glass_bg[0],
                glass_bg[1],
                glass_bg[2],
                state.tint_opacity.min(0.32),
            ],
            hero_mat,
        ),
        ("Acrylic Panel", "4-Layer Tint", [0.16, 0.19, 0.26, 0.58], 1),
        (
            "Mica Surface",
            "Base Elevation",
            [card_bg[0], card_bg[1], card_bg[2], 0.88],
            0,
        ),
    ];
    for (i, (title, sub, tint, mat)) in cards.iter().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let cx = 288.0 + (i as f32) * (card_w + card_gap);
        push_rect(
            &mut instances,
            RectF::new(cx, 102.0, card_w, 164.0),
            state.corner_radius,
            *tint,
            *mat,
            rim_ior,
        );
        let tc = if i == 0 { COLOR_WHITE } else { text_primary };
        let sc = if i == 0 { 0xFFE0_F0FF } else { text_muted };
        emit_text_glyphs(title, cx + 18.0, 116.0, 1.1, tc, &mut glyphs);
        emit_text_glyphs(sub, cx + 18.0, 140.0, 0.85, sc, &mut glyphs);
        let radius_str = format!("R: {:.0}px", state.corner_radius);
        emit_text_glyphs(&radius_str, cx + 18.0, 232.0, 0.8, sc, &mut glyphs);
    }

    // Interactive Controls Card
    push_rect(
        &mut instances,
        RectF::new(288.0, 286.0, content_w, 290.0),
        state.corner_radius,
        card_bg,
        0,
        1.0,
    );
    emit_text_glyphs(
        "Interactive Controls",
        320.0,
        296.0,
        1.0,
        text_primary,
        &mut glyphs,
    );

    // 4 Buttons: Primary, Standard, Subtle, Glass
    let buttons: [(usize, &str, u32, [f32; 4], u32); 4] = [
        (
            10,
            "Primary",
            state.primary_clicks,
            [theme.accent.r, theme.accent.g, theme.accent.b, 1.0],
            0,
        ),
        (
            11,
            "Standard",
            state.standard_clicks,
            [0.24, 0.27, 0.34, 1.0],
            0,
        ),
        (
            12,
            "Subtle",
            state.subtle_clicks,
            [0.18, 0.20, 0.25, 0.55],
            0,
        ),
        (13, "Glass", state.glass_clicks, glass_bg, 2),
    ];
    for (idx, (id, name, clicks, base_tint, mat)) in buttons.iter().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let bx = 320.0 + (idx as f32) * 166.0;
        let hovered = state.hovered_id == Some(*id);
        let mut tint = *base_tint;
        if hovered {
            tint[0] = (tint[0] + 0.08).min(1.0);
            tint[1] = (tint[1] + 0.08).min(1.0);
            tint[2] = (tint[2] + 0.08).min(1.0);
        }
        push_rect(
            &mut instances,
            RectF::new(bx, 326.0, 152.0, 40.0),
            8.0,
            tint,
            *mat,
            rim_ior,
        );
        let caption = format!("{name} ({clicks})");
        let caption_x = bx + ((152.0 - measure_text_width(&caption, 0.9)) * 0.5).max(10.0);
        emit_text_glyphs(
            &caption,
            caption_x,
            center_text_y(326.0, 40.0, 0.9),
            0.9,
            COLOR_WHITE,
            &mut glyphs,
        );
    }

    // Toggles & Checkbox
    let toggles: [(f32, bool, &str); 3] = [
        (320.0, state.liquid_glass, "Liquid Glass"),
        (540.0, state.dark_theme, "Dark Theme"),
        (760.0, state.show_specular_rim, "Specular Rim"),
    ];
    for (tx, on, label) in toggles {
        push_rect(
            &mut instances,
            RectF::new(tx, 406.0, 48.0, 26.0),
            13.0,
            if on {
                [theme.accent.r, theme.accent.g, theme.accent.b, 1.0]
            } else {
                [0.32, 0.35, 0.42, 1.0]
            },
            0,
            1.0,
        );
        let knob_x = if on { tx + 25.0 } else { tx + 4.0 };
        push_rect(
            &mut instances,
            RectF::new(knob_x, 409.0, 20.0, 20.0),
            10.0,
            [1.0, 1.0, 1.0, 1.0],
            0,
            1.0,
        );
        emit_text_glyphs(
            label,
            tx + 58.0,
            center_text_y(406.0, 26.0, 0.9),
            0.9,
            text_primary,
            &mut glyphs,
        );
    }

    // Sliders: Corner Radius & Tint Opacity
    let sliders: [(f32, f32, String); 2] = [
        (
            476.0,
            (state.corner_radius / 28.0).clamp(0.0, 1.0),
            format!("Corner Radius: {:.0} px", state.corner_radius),
        ),
        (
            532.0,
            ((state.tint_opacity - 0.15) / 0.80).clamp(0.0, 1.0),
            format!("Tint Opacity: {:.0}%", state.tint_opacity * 100.0),
        ),
    ];
    for (sy, t, label) in sliders {
        emit_text_glyphs(&label, 320.0, sy - 24.0, 0.85, text_muted, &mut glyphs);
        push_rect(
            &mut instances,
            RectF::new(320.0, sy, 240.0, 6.0),
            3.0,
            [0.28, 0.31, 0.38, 1.0],
            0,
            1.0,
        );
        push_rect(
            &mut instances,
            RectF::new(320.0, sy, (240.0 * t).max(6.0), 6.0),
            3.0,
            [theme.accent.r, theme.accent.g, theme.accent.b, 1.0],
            0,
            1.0,
        );
        push_rect(
            &mut instances,
            RectF::new(320.0 + 240.0 * t - 8.0, sy - 5.0, 16.0, 16.0),
            8.0,
            [1.0, 1.0, 1.0, 1.0],
            0,
            1.0,
        );
    }

    // Text Input Field with focus border & caret
    let input_tint = if state.text_focused {
        [0.10, 0.12, 0.18, 1.0]
    } else {
        [0.09, 0.11, 0.15, 0.92]
    };
    push_rect(
        &mut instances,
        RectF::new(600.0, 472.0, 360.0, 40.0),
        8.0,
        input_tint,
        if state.text_focused { 2 } else { 1 },
        rim_ior,
    );
    emit_text_glyphs("Text Input", 600.0, 450.0, 0.85, text_muted, &mut glyphs);
    let shown = if state.text_input.is_empty() {
        "Type here..."
    } else {
        state.text_input.as_str()
    };
    let shown_color = if state.text_input.is_empty() {
        text_muted
    } else {
        COLOR_WHITE
    };
    emit_text_glyphs(
        shown,
        614.0,
        center_text_y(472.0, 40.0, 0.9),
        0.9,
        shown_color,
        &mut glyphs,
    );
    if ((state.frame_count / 30) & 1) == 0 {
        let caret_x = 614.0 + measure_text_width(shown, 0.9);
        push_rect(
            &mut instances,
            RectF::new(caret_x, 482.0, 2.0, 20.0),
            1.0,
            [theme.accent.r, theme.accent.g, theme.accent.b, 1.0],
            0,
            1.0,
        );
    }

    (instances, glyphs)
}

fn main() -> Result<(), DiamUiError> {
    let app = diam_ui::App::new("diam-ui Fluent 2 + Liquid Glass Showcase")
        .backdrop(BackdropMode::Auto)
        .theme(ThemeMode::Dark)
        .size(1280, 720);

    if std::env::args().any(|a| a == "--headless") {
        let state = ShowcaseState::default();
        let (scene, glyphs) = build_showcase_scene(&state, 1280.0, 720.0, "Software");
        let emitted_glyphs = glyphs.len();
        let rec = app.run_headless_scene(3, &scene, &glyphs)?;
        let mut gpu = GpuContext::new(1280, 720, true)?;
        let packet = FramePacket {
            width: 1280,
            height: 720,
            swapchain_image: 0,
            instances: scene,
            glyphs,
        };
        let frame_stats = gpu.render_frame(&packet)?;
        let rgba = gpu
            .software_rgba8()
            .ok_or(DiamUiError::PlatformInitFailed)?;
        let mut distinct = std::collections::HashSet::new();
        for chunk in rgba.as_chunks::<4>().0 {
            distinct.insert(*chunk);
        }
        let non_clear = distinct.len() > 1;
        println!("{}", app.doctor().to_json());
        println!(
            "recorded_frames={} dirty_tiles={} distinct_colors={} emitted_glyphs={} non_blank={non_clear}",
            rec.total_recorded(),
            frame_stats.dirty_tiles,
            distinct.len(),
            emitted_glyphs
        );
        if !non_clear || emitted_glyphs == 0 {
            return Err(DiamUiError::PlatformInitFailed);
        }
        return Ok(());
    }

    let mut state = ShowcaseState::default();
    let rec = app.run_interactive(|events, w, h, frame_idx, last_stats, backend_name| {
        for ev in events {
            match *ev {
                diam_ui_hal::InputEvent::PointerMove { x, y, .. } => {
                    let _ = state.on_pointer_move(x, y);
                }
                diam_ui_hal::InputEvent::PointerButton {
                    button: 0,
                    pressed: true,
                    x,
                    y,
                } => {
                    let _ = state.on_pointer_down(x, y);
                }
                diam_ui_hal::InputEvent::PointerButton {
                    button: 0,
                    pressed: false,
                    ..
                } => {
                    state.on_pointer_up();
                }
                diam_ui_hal::InputEvent::Key {
                    key_code,
                    pressed: true,
                } => match key_code {
                    0x08 => {
                        let _ = state.on_backspace();
                    }
                    0x09 => {
                        state.on_tab(false);
                    }
                    0x20..=0x7E => {
                        if let Some(ch) = char::from_u32(key_code) {
                            let _ = state.on_char(ch);
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        state.frame_count = frame_idx;
        if last_stats.frame_ms > 0.01 {
            state.frame_ms = last_stats.frame_ms;
        }
        state.dirty_tiles = last_stats.dirty_tiles;
        #[allow(clippy::cast_precision_loss)]
        build_showcase_scene(&state, w as f32, h as f32, backend_name)
    })?;
    println!("closed_after_frames={}", rec.total_recorded());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{ShowcaseState, build_showcase_scene};

    #[test]
    fn pointer_click_increments_button_counter() {
        let mut state = ShowcaseState::default();
        assert_eq!(state.primary_clicks, 0);
        assert!(state.on_pointer_down(340.0, 340.0));
        state.on_pointer_up();
        assert_eq!(state.primary_clicks, 1);
    }

    #[test]
    fn toggle_switch_flips_state() {
        let mut state = ShowcaseState::default();
        assert!(state.liquid_glass);
        assert!(state.on_pointer_down(330.0, 418.0));
        assert!(!state.liquid_glass);
    }

    #[test]
    fn slider_drag_updates_value() {
        let mut state = ShowcaseState::default();
        assert!(state.on_pointer_down(320.0, 480.0));
        assert!(state.on_pointer_move(560.0, 480.0));
        state.on_pointer_up();
        assert!((state.corner_radius - 28.0).abs() < 0.01);
    }

    #[test]
    fn keyboard_text_input_edits_buffer() {
        let mut state = ShowcaseState::default();
        assert!(state.on_pointer_down(640.0, 490.0));
        assert!(state.text_focused);
        assert!(state.on_backspace());
        assert!(state.on_char('3'));
        assert!(state.text_input.ends_with('3'));
    }

    #[test]
    fn showcase_emits_nonzero_glyphs_and_instances() {
        let state = ShowcaseState::default();
        let (instances, glyphs) = build_showcase_scene(&state, 1280.0, 720.0, "Software");
        assert!(instances.len() >= 15);
        assert!(glyphs.len() > 100);
    }
}