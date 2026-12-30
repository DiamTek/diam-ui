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
use diam_ui_core::gpu_types::{
    GlyphInstance, MATERIAL_ACRYLIC, MATERIAL_FLAG_ELEVATION_SHADOW, MATERIAL_LIQUID_GLASS,
    MATERIAL_MICA, MATERIAL_SOLID, UiInstance,
};
use diam_ui_core::sensitive::SensitiveBuffer;
use diam_ui_fluent::ThemeMode;
use diam_ui_gpu::{FramePacket, GpuContext, RenderBackend};
use diam_ui_hal::{BackdropMode, WindowAction};
use diam_ui_text::{center_text_y, emit_caption_icon_glyph, emit_text_glyphs, measure_text_width};

const NAV_TABS: [&str; 4] = ["Overview", "Materials", "Controls", "Telemetry"];
const TITLEBAR_HEIGHT: f32 = 44.0;
const CAPTION_BTN_W: f32 = 62.0;
const EMA_ALPHA: f32 = 0.12;

const fn pack_rgba8(r: u8, g: u8, b: u8, a: u8) -> u32 {
    u32::from_le_bytes([r, g, b, a])
}

const COLOR_WHITE: u32 = pack_rgba8(0xFF, 0xFF, 0xFF, 0xFF);
const COLOR_MUTED: u32 = pack_rgba8(0x9C, 0xA6, 0xB8, 0xFF);
const COLOR_DARK_TEXT: u32 = pack_rgba8(0x1A, 0x1F, 0x26, 0xFF);
const COLOR_ACCENT_SUB: u32 = pack_rgba8(0xDA, 0xEB, 0xFF, 0xF5);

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

#[derive(Clone, Copy, Debug)]
struct ShowcaseLayout {
    rail_w: f32,
    x_start: f32,
    content_w: f32,
    nav_rects: [RectF; 4],
    card_rects: [RectF; 4],
    controls_label_y: f32,
    button_rects: [RectF; 4],
    toggle_rects: [RectF; 3],
    slider_label_y: [f32; 2],
    slider_tracks: [RectF; 2],
    slider_hits: [RectF; 2],
    input_label_pos: (f32, f32),
    input_rect: RectF,
    caption_rects: [RectF; 3],
}

impl ShowcaseLayout {
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn compute(width: f32, height: f32) -> Self {
        let w = width.max(400.0);
        let _ = height;
        let narrow = w < 860.0;
        let rail_w = if narrow { 176.0 } else { 240.0 };
        let pad_x = if narrow { 20.0 } else { 44.0 };
        let x_start = rail_w + pad_x;
        let content_w = (w - x_start - pad_x).max(200.0);

        let nav_w = (rail_w - 28.0).max(100.0);
        let nav_rects = [
            RectF::new(14.0, 136.0, nav_w, 36.0),
            RectF::new(14.0, 178.0, nav_w, 36.0),
            RectF::new(14.0, 220.0, nav_w, 36.0),
            RectF::new(14.0, 262.0, nav_w, 36.0),
        ];

        let (card_rects, cards_bottom) = if content_w >= 620.0 {
            let gap = 20.0;
            let cw = (content_w - gap * 3.0) / 4.0;
            let cy = 136.0;
            let ch = 216.0;
            (
                [
                    RectF::new(x_start, cy, cw, ch),
                    RectF::new(x_start + (cw + gap), cy, cw, ch),
                    RectF::new(x_start + (cw + gap) * 2.0, cy, cw, ch),
                    RectF::new(x_start + (cw + gap) * 3.0, cy, cw, ch),
                ],
                cy + ch,
            )
        } else {
            let gap = 12.0;
            let cw = (content_w - gap) * 0.5;
            let cy = 112.0;
            let ch = 114.0;
            (
                [
                    RectF::new(x_start, cy, cw, ch),
                    RectF::new(x_start + cw + gap, cy, cw, ch),
                    RectF::new(x_start, cy + ch + gap, cw, ch),
                    RectF::new(x_start + cw + gap, cy + ch + gap, cw, ch),
                ],
                cy + ch * 2.0 + gap,
            )
        };

        let controls_label_y = cards_bottom + 32.0;
        let btn_y = controls_label_y + 34.0;
        let btn_h = 36.0;
        let btn_gap = if narrow { 8.0 } else { 14.0 };
        let btn_w = ((content_w - btn_gap * 3.0) / 4.0).clamp(76.0, 118.0);
        let button_rects = [
            RectF::new(x_start, btn_y, btn_w, btn_h),
            RectF::new(x_start + (btn_w + btn_gap), btn_y, btn_w, btn_h),
            RectF::new(x_start + (btn_w + btn_gap) * 2.0, btn_y, btn_w, btn_h),
            RectF::new(x_start + (btn_w + btn_gap) * 3.0, btn_y, btn_w, btn_h),
        ];

        let toggle_y = btn_y + btn_h + 28.0;
        let (toggle_rects, toggles_bottom) = if content_w >= 460.0 {
            let step = (content_w / 3.0).min(176.0);
            (
                [
                    RectF::new(x_start, toggle_y, step - 8.0, 26.0),
                    RectF::new(x_start + step, toggle_y, step - 8.0, 26.0),
                    RectF::new(x_start + step * 2.0, toggle_y, step - 8.0, 26.0),
                ],
                toggle_y + 26.0,
            )
        } else {
            let half = content_w * 0.5;
            (
                [
                    RectF::new(x_start, toggle_y, half - 6.0, 26.0),
                    RectF::new(x_start + half, toggle_y, half - 6.0, 26.0),
                    RectF::new(x_start, toggle_y + 32.0, half, 26.0),
                ],
                toggle_y + 58.0,
            )
        };

        let bottom_y = toggles_bottom + 30.0;
        let (slider_label_y, slider_tracks, slider_hits, input_label_pos, input_rect) =
            if content_w >= 620.0 {
                let gap = 24.0;
                let col_w = (content_w - gap * 2.0) / 3.0;
                let tr_y = bottom_y + 32.0;
                (
                    [bottom_y, bottom_y],
                    [
                        RectF::new(x_start, tr_y, col_w, 3.5),
                        RectF::new(x_start + col_w + gap, tr_y, col_w, 3.5),
                    ],
                    [
                        RectF::new(x_start, tr_y - 18.0, col_w, 40.0),
                        RectF::new(x_start + col_w + gap, tr_y - 18.0, col_w, 40.0),
                    ],
                    (x_start + (col_w + gap) * 2.0, bottom_y),
                    RectF::new(x_start + (col_w + gap) * 2.0, bottom_y + 18.0, col_w, 34.0),
                )
            } else {
                let gap = 16.0;
                let col_w = (content_w - gap) * 0.5;
                let tr_y = bottom_y + 28.0;
                let in_label_y = tr_y + 24.0;
                (
                    [bottom_y, bottom_y],
                    [
                        RectF::new(x_start, tr_y, col_w, 3.5),
                        RectF::new(x_start + col_w + gap, tr_y, col_w, 3.5),
                    ],
                    [
                        RectF::new(x_start, tr_y - 18.0, col_w, 40.0),
                        RectF::new(x_start + col_w + gap, tr_y - 18.0, col_w, 40.0),
                    ],
                    (x_start, in_label_y),
                    RectF::new(x_start, in_label_y + 22.0, content_w, 34.0),
                )
            };

        let btns_left = w - CAPTION_BTN_W * 3.0;
        let caption_rects = [
            RectF::new(btns_left, 0.0, CAPTION_BTN_W, TITLEBAR_HEIGHT),
            RectF::new(
                btns_left + CAPTION_BTN_W,
                0.0,
                CAPTION_BTN_W,
                TITLEBAR_HEIGHT,
            ),
            RectF::new(
                btns_left + CAPTION_BTN_W * 2.0,
                0.0,
                CAPTION_BTN_W,
                TITLEBAR_HEIGHT,
            ),
        ];

        Self {
            rail_w,
            x_start,
            content_w,
            nav_rects,
            card_rects,
            controls_label_y,
            button_rects,
            toggle_rects,
            slider_label_y,
            slider_tracks,
            slider_hits,
            input_label_pos,
            input_rect,
            caption_rects,
        }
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
    /// Currently pressed caption button ID (if any).
    pub pressed_id: Option<usize>,
    /// Currently dragged slider ID (`0` = corner radius, `1` = tint opacity).
    pub dragging_slider: Option<usize>,
    /// Current logical viewport size `(width, height)`.
    pub viewport_size: (f32, f32),
    /// `true` when the native window is currently maximized.
    pub window_maximized: bool,
    /// `true` when the blinking `|` text caret should be rendered.
    pub caret_visible: bool,
    /// Optional native window caption action emitted on pointer release.
    pub pending_window_action: Option<WindowAction>,
    /// Last pointer position.
    pub pointer_xy: (f32, f32),
    /// Focus index for `Tab` traversal.
    pub focus_index: usize,
    /// Frame counter shown in telemetry.
    pub frame_count: u64,
    /// Last smoothed frame duration in milliseconds shown in telemetry.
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
            pressed_id: None,
            dragging_slider: None,
            viewport_size: (1280.0, 720.0),
            window_maximized: false,
            caret_visible: true,
            pending_window_action: None,
            pointer_xy: (0.0, 0.0),
            focus_index: 0,
            frame_count: 0,
            frame_ms: 16.6,
            dirty_tiles: 0,
        }
    }
}

impl ShowcaseState {
    /// Updates the EMA-smoothed frame duration in milliseconds shown in telemetry.
    pub fn record_frame_sample(&mut self, render_ms: f32, wall_delta_ms: Option<f32>) {
        let sample_ms = match wall_delta_ms {
            Some(dt) if dt.is_finite() && (4.16..=50.0).contains(&dt) => dt,
            _ => {
                if render_ms.is_finite() {
                    render_ms.clamp(16.6, 50.0)
                } else {
                    16.6
                }
            }
        };
        let prev = if self.frame_ms.is_finite() && self.frame_ms > 0.1 {
            self.frame_ms
        } else {
            16.6
        };
        self.frame_ms = prev * (1.0 - EMA_ALPHA) + sample_ms * EMA_ALPHA;
    }

    /// Handles a pointer move event and updates hover / active slider dragging.
    pub fn on_pointer_move(&mut self, x: f32, y: f32) -> bool {
        self.pointer_xy = (x, y);
        if let Some(slider_id) = self.dragging_slider {
            self.update_slider(slider_id, x);
            return true;
        }
        let prev = self.hovered_id;
        self.hovered_id = self.hit_test(x, y);
        prev != self.hovered_id
    }

    /// Handles a pointer button press at `(x, y)`.
    pub fn on_pointer_down(&mut self, x: f32, y: f32) -> bool {
        self.pointer_xy = (x, y);
        self.text_focused = false;
        self.pressed_id = None;
        let Some(id) = self.hit_test(x, y) else {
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
            50..=52 => self.pressed_id = Some(id),
            _ => return false,
        }
        true
    }

    /// Handles a pointer button release, triggering any caption button action when released inside.
    pub fn on_pointer_up(&mut self) {
        self.dragging_slider = None;
        if let Some(pressed) = self.pressed_id.take()
            && self.hit_test(self.pointer_xy.0, self.pointer_xy.1) == Some(pressed)
        {
            self.pending_window_action = match pressed {
                50 => Some(WindowAction::Minimize),
                51 => Some(WindowAction::ToggleMaximize),
                52 => Some(WindowAction::Close),
                _ => None,
            };
        }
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
        let layout = ShowcaseLayout::compute(self.viewport_size.0, self.viewport_size.1);
        let Some(track) = layout.slider_tracks.get(slider_id) else {
            return;
        };
        let t = ((x - track.x) / track.w.max(1.0)).clamp(0.0, 1.0);
        if slider_id == 0 {
            self.corner_radius = (t * 28.0).round();
        } else if slider_id == 1 {
            self.tint_opacity = 0.15 + t * 0.80;
        }
    }

    fn hit_test(&self, x: f32, y: f32) -> Option<usize> {
        let layout = ShowcaseLayout::compute(self.viewport_size.0, self.viewport_size.1);
        for (i, r) in layout.caption_rects.iter().enumerate() {
            if r.contains(x, y) {
                return Some(50 + i);
            }
        }
        if (0.0..TITLEBAR_HEIGHT).contains(&y) {
            return None;
        }
        for (i, r) in layout.nav_rects.iter().enumerate() {
            if r.contains(x, y) {
                return Some(i);
            }
        }
        if matches!(self.active_tab, 0 | 2) {
            for (i, r) in layout.button_rects.iter().enumerate() {
                if r.contains(x, y) {
                    return Some(10 + i);
                }
            }
        }
        if matches!(self.active_tab, 0..=2) {
            for (i, r) in layout.toggle_rects.iter().enumerate() {
                if r.contains(x, y) {
                    return Some(20 + i);
                }
            }
            for (i, r) in layout.slider_hits.iter().enumerate() {
                if r.contains(x, y) {
                    return Some(30 + i);
                }
            }
        }
        if matches!(self.active_tab, 0 | 2) && layout.input_rect.contains(x, y) {
            return Some(40);
        }
        None
    }
}

fn fit_text_to_width(text: &str, max_width: f32, scale: f32) -> &str {
    let limit = max_width.max(0.0);
    if measure_text_width(text, scale) <= limit {
        return text;
    }
    let mut best_end = 0_usize;
    for (idx, ch) in text.char_indices() {
        let end = idx + ch.len_utf8();
        let Some(candidate) = text.get(..end) else {
            break;
        };
        if measure_text_width(candidate, scale) <= limit {
            best_end = end;
        } else {
            break;
        }
    }
    text.get(..best_end).unwrap_or("")
}

fn fit_tail_to_width(text: &str, max_width: f32, scale: f32) -> &str {
    let limit = max_width.max(0.0);
    if measure_text_width(text, scale) <= limit {
        return text;
    }
    let mut best_start = text.len();
    for (idx, _) in text.char_indices().rev() {
        let Some(candidate) = text.get(idx..) else {
            break;
        };
        if measure_text_width(candidate, scale) <= limit {
            best_start = idx;
        } else {
            break;
        }
    }
    text.get(best_start..).unwrap_or("")
}

fn push_rect_styled(
    instances: &mut Vec<UiInstance>,
    r: RectF,
    radius: f32,
    tint: [f32; 4],
    border: [f32; 4],
    material_kind: u32,
    refraction_ior: f32,
) {
    instances.push(UiInstance {
        bounds: [r.x, r.y, r.w, r.h],
        corner_radii: [radius, radius, radius, radius],
        tint_rgba: tint,
        border_rgba: border,
        refraction_ior,
        material_flags: UiInstance::pack_material_flags(material_kind),
        ..UiInstance::default()
    });
}

fn push_rect(
    instances: &mut Vec<UiInstance>,
    r: RectF,
    radius: f32,
    tint: [f32; 4],
    material_kind: u32,
    refraction_ior: f32,
) {
    push_rect_styled(
        instances,
        r,
        radius,
        tint,
        [0.0, 0.0, 0.0, 0.0],
        material_kind,
        refraction_ior,
    );
}

#[allow(clippy::too_many_lines)]
fn build_showcase_scene(
    state: &ShowcaseState,
    width: f32,
    height: f32,
    backend_name: &str,
) -> (Vec<UiInstance>, Vec<GlyphInstance>) {
    type CardSpec<'a> = (&'a str, &'a str, [f32; 4], [f32; 4], u32);
    type ButtonSpec<'a> = (usize, &'a str, u32, [f32; 4], [f32; 4], u32);
    let mut instances = Vec::new();
    let mut glyphs = Vec::with_capacity(4096);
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
        pack_rgba8(0x44, 0x4E, 0x5C, 0xFF)
    };
    let layout = ShowcaseLayout::compute(width, height);
    let rail_bg = if state.dark_theme {
        [0.02, 0.03, 0.05, 0.42]
    } else {
        [0.86, 0.89, 0.94, 0.42]
    };
    let canvas_bg = if state.dark_theme {
        [0.05, 0.06, 0.10, 0.06]
    } else {
        [0.96, 0.97, 1.0, 0.14]
    };
    let divider_color = if state.dark_theme {
        [1.0, 1.0, 1.0, 0.05]
    } else {
        [0.08, 0.10, 0.14, 0.08]
    };
    let acrylic_panel_bg = if state.dark_theme {
        [0.14, 0.16, 0.21, state.tint_opacity]
    } else {
        [0.92, 0.94, 0.98, state.tint_opacity]
    };
    let glass_bg = if state.dark_theme {
        [0.16, 0.21, 0.31, state.tint_opacity]
    } else {
        [0.88, 0.93, 0.99, state.tint_opacity]
    };
    let card_surface_bg = if state.dark_theme {
        [0.14, 0.15, 0.18, 0.88]
    } else {
        [0.94, 0.95, 0.98, 0.92]
    };
    let hero_mat = if state.liquid_glass {
        MATERIAL_LIQUID_GLASS
    } else {
        MATERIAL_ACRYLIC
    };
    let rim_ior = if state.show_specular_rim { 1.45 } else { 1.0 };
    let rim_alpha = if state.show_specular_rim { 0.28 } else { 0.14 };
    let acrylic_border = if state.dark_theme {
        [1.0, 1.0, 1.0, rim_alpha]
    } else {
        [0.12, 0.16, 0.24, rim_alpha]
    };
    let glass_border = if state.dark_theme {
        [
            0.92,
            0.97,
            1.0,
            if state.show_specular_rim { 0.42 } else { 0.14 },
        ]
    } else {
        [
            0.12,
            0.32,
            0.62,
            if state.show_specular_rim { 0.38 } else { 0.12 },
        ]
    };
    let mica_border = if state.dark_theme {
        [
            1.0,
            1.0,
            1.0,
            if state.show_specular_rim { 0.16 } else { 0.10 },
        ]
    } else {
        [
            0.08,
            0.10,
            0.14,
            if state.show_specular_rim { 0.14 } else { 0.09 },
        ]
    };

    // Soft multi-ring radial ambient bloom behind the Liquid Glass & Acrylic cards
    // (explicit zero-alpha border prevents `SdfInstance` from drawing wireframe outlines).
    let glass_card = layout.card_rects[1];
    let bloom_x = glass_card.x + glass_card.w * 0.65;
    let bloom_y = glass_card.y + glass_card.h * 0.65;
    for (r, alpha) in [(220.0_f32, 0.016_f32), (150.0, 0.022), (90.0, 0.026)] {
        push_rect_styled(
            &mut instances,
            RectF::new(bloom_x - r, bloom_y - r, r * 2.0, r * 2.0),
            r,
            [0.14, 0.46, 0.96, alpha],
            [0.14, 0.46, 0.96, 0.0],
            MATERIAL_SOLID,
            1.0,
        );
    }

    // Single continuous full-window deep dark Acrylic shell (extended 2 px past edges for zero
    // AA seams) with a clearly lighter, borderless rounded top-left inner content pane on top.
    let _ = (rail_bg, divider_color);
    let shell_dark = if state.dark_theme {
        [0.012, 0.016, 0.028, 0.66]
    } else {
        [0.86, 0.89, 0.94, 0.44]
    };
    push_rect_styled(
        &mut instances,
        RectF::new(-2.0, -2.0, width + 4.0, height + 4.0),
        0.0,
        shell_dark,
        [0.012, 0.016, 0.028, 0.0],
        MATERIAL_SOLID,
        1.0,
    );
    push_rect_styled(
        &mut instances,
        RectF::new(
            layout.rail_w,
            TITLEBAR_HEIGHT,
            (width - layout.rail_w + 12.0).max(200.0),
            (height - TITLEBAR_HEIGHT + 12.0).max(200.0),
        ),
        10.0,
        if state.dark_theme {
            [0.24, 0.26, 0.32, 0.14]
        } else {
            canvas_bg
        },
        [0.24, 0.26, 0.32, 0.0],
        MATERIAL_SOLID,
        1.0,
    );

    // Proportional 18 px `diam-ui` emblem + 16 px crisp title text centered in the 44 px titlebar.
    push_rect_styled(
        &mut instances,
        RectF::new(16.0, 13.0, 18.0, 18.0),
        5.0,
        [0.24, 0.56, 0.98, 1.0],
        [0.78, 0.90, 1.0, 0.55],
        MATERIAL_SOLID,
        1.0,
    );
    push_rect(
        &mut instances,
        RectF::new(20.5, 17.5, 9.0, 9.0),
        2.5,
        [1.0, 1.0, 1.0, 1.0],
        MATERIAL_SOLID,
        1.0,
    );
    let title_max_w = (width - CAPTION_BTN_W * 3.0 - 60.0).max(60.0);
    emit_text_glyphs(
        fit_text_to_width("diam-ui Fluent 2 + Liquid Glass Showcase", title_max_w, 1.0),
        44.0,
        center_text_y(0.0, TITLEBAR_HEIGHT, 1.0),
        1.0,
        text_primary,
        &mut glyphs,
    );

    // Crisp File Explorer-style Minimize, Maximize/Restore, and Close caption buttons rendered
    // cleanly above `shell_dark` (flush to the top-right edge, exact `#C42B1C` red on Close).
    for (idx, (id, rect)) in [
        (50_usize, layout.caption_rects[0]),
        (51_usize, layout.caption_rects[1]),
        (52_usize, layout.caption_rects[2]),
    ]
    .into_iter()
    .enumerate()
    {
        let hovered = state.hovered_id == Some(id);
        let pressed = state.pressed_id == Some(id);
        if hovered || pressed {
            let bg = if id == 52 {
                if pressed {
                    [0.64, 0.14, 0.09, 1.0]
                } else {
                    [0.769, 0.169, 0.110, 1.0]
                }
            } else if state.dark_theme {
                [1.0, 1.0, 1.0, if pressed { 0.05 } else { 0.09 }]
            } else {
                [0.0, 0.0, 0.0, if pressed { 0.04 } else { 0.06 }]
            };
            let fill_rect = RectF::new(
                rect.x,
                rect.y - 2.0,
                if id == 52 { rect.w + 2.0 } else { rect.w },
                rect.h + 3.5,
            );
            push_rect_styled(
                &mut instances,
                fill_rect,
                0.0,
                bg,
                [bg[0], bg[1], bg[2], 0.0],
                MATERIAL_SOLID,
                1.0,
            );
        }
        let icon_u32 = if ((hovered || pressed) && id == 52) || state.dark_theme {
            COLOR_WHITE
        } else {
            COLOR_DARK_TEXT
        };
        let cx = rect.x + rect.w * 0.5;
        let cy = rect.y + rect.h * 0.5;
        let icon_idx = match idx {
            0 => 0_u8,
            1 => {
                if state.window_maximized {
                    2
                } else {
                    1
                }
            }
            _ => 3,
        };
        emit_caption_icon_glyph(icon_idx, cx, cy, icon_u32, &mut glyphs);
    }

    // Sidebar branding aligned to the same top baseline (64 px) as the main page header.
    let rail_text_w = (layout.rail_w - 40.0).max(80.0);
    emit_text_glyphs(
        fit_text_to_width("diam-ui Showcase", rail_text_w, 1.0),
        24.0,
        64.0,
        1.0,
        text_primary,
        &mut glyphs,
    );
    emit_text_glyphs(
        fit_text_to_width("Fluent 2 + Glass", rail_text_w, 0.75),
        24.0,
        90.0,
        0.75,
        text_muted,
        &mut glyphs,
    );

    // Sleek flat translucent navigation rail items with thin 3 px accent bar.
    for ((i, label), nr) in NAV_TABS.iter().enumerate().zip(layout.nav_rects) {
        let selected = state.active_tab == i;
        let hovered = state.hovered_id == Some(i);
        if selected {
            let pill_bg = if state.dark_theme {
                [1.0, 1.0, 1.0, 0.08]
            } else {
                [0.0, 0.0, 0.0, 0.07]
            };
            push_rect_styled(
                &mut instances,
                nr,
                6.0,
                pill_bg,
                [1.0, 1.0, 1.0, 0.0],
                MATERIAL_SOLID,
                1.0,
            );
            push_rect(
                &mut instances,
                RectF::new(nr.x + 2.0, nr.y + 9.0, 3.0, 16.0),
                1.5,
                [0.32, 0.66, 1.0, 1.0],
                MATERIAL_SOLID,
                1.0,
            );
        } else if hovered {
            let hover_bg = if state.dark_theme {
                [1.0, 1.0, 1.0, 0.05]
            } else {
                [0.0, 0.0, 0.0, 0.05]
            };
            push_rect_styled(
                &mut instances,
                nr,
                6.0,
                hover_bg,
                [1.0, 1.0, 1.0, 0.0],
                MATERIAL_SOLID,
                1.0,
            );
        }
        let tc = if selected || hovered {
            text_primary
        } else {
            text_muted
        };
        emit_text_glyphs(
            label,
            nr.x + 16.0,
            center_text_y(nr.y, nr.h, 1.0),
            1.0,
            tc,
            &mut glyphs,
        );
    }

    // Subtle rounded bottom-left Telemetry card anchored 16 px from the sidebar edges.
    let metrics_y = (height - 88.0).max(330.0);
    let telemetry_card = RectF::new(
        14.0,
        metrics_y - 14.0,
        (layout.rail_w - 28.0).max(120.0),
        86.0,
    );
    push_rect_styled(
        &mut instances,
        telemetry_card,
        12.0,
        if state.dark_theme {
            [1.0, 1.0, 1.0, 0.03]
        } else {
            [0.0, 0.0, 0.0, 0.03]
        },
        if state.dark_theme {
            [1.0, 1.0, 1.0, 0.08]
        } else {
            [0.0, 0.0, 0.0, 0.08]
        },
        MATERIAL_SOLID,
        1.0,
    );
    let backend_line = format!("Backend: {backend_name}");
    let fps = if state.frame_ms > 0.1 {
        (1000.0 / state.frame_ms).min(240.0)
    } else {
        60.0
    };
    let frame_line = format!(
        "Frame: {} | {:.1} ms ({:.0} FPS)",
        state.frame_count, state.frame_ms, fps
    );
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let total_tiles =
        ((width.max(1.0) as u32).div_ceil(32)) * ((height.max(1.0) as u32).div_ceil(32));
    let tiles_line = format!(
        "Tiles: {} / {} ({width:.0}x{height:.0})",
        state.dirty_tiles, total_tiles
    );
    let telemetry_w = (telemetry_card.w - 28.0).max(100.0);
    emit_text_glyphs(
        fit_text_to_width(&backend_line, telemetry_w, 0.75),
        telemetry_card.x + 14.0,
        metrics_y,
        0.75,
        text_primary,
        &mut glyphs,
    );
    emit_text_glyphs(
        fit_text_to_width(&frame_line, telemetry_w, 0.75),
        telemetry_card.x + 14.0,
        metrics_y + 20.0,
        0.75,
        text_muted,
        &mut glyphs,
    );
    emit_text_glyphs(
        fit_text_to_width(&tiles_line, telemetry_w, 0.75),
        telemetry_card.x + 14.0,
        metrics_y + 40.0,
        0.75,
        text_muted,
        &mut glyphs,
    );

    // Unboxed top page header directly on canvas, aligned to the sidebar branding baseline (64 px).
    let x_start = layout.x_start;
    let tab_title = NAV_TABS
        .get(state.active_tab)
        .copied()
        .unwrap_or("Overview");
    let header = format!("{tab_title} - Fluent 2 & Liquid Glass");
    let header_scale = if layout.content_w < 520.0 { 1.0 } else { 1.35 };
    emit_text_glyphs(
        fit_text_to_width(&header, layout.content_w, header_scale),
        x_start,
        64.0,
        header_scale,
        text_primary,
        &mut glyphs,
    );

    // Responsive 4-column (wide) or 2x2 (narrow) material showcase cards.
    let accent_card_bg = [0.17, 0.47, 0.91, 1.0];
    let cards: [CardSpec<'_>; 4] = [
        (
            "Accent Solid",
            "Early-Z Opaque",
            accent_card_bg,
            [0.55, 0.78, 1.0, 0.24],
            MATERIAL_SOLID,
        ),
        (
            "Liquid Glass",
            "Refractive Rim",
            glass_bg,
            glass_border,
            hero_mat,
        ),
        (
            "Acrylic Panel",
            "4-Layer Tint",
            acrylic_panel_bg,
            acrylic_border,
            MATERIAL_ACRYLIC,
        ),
        (
            "Mica Surface",
            "Base Elevation",
            card_surface_bg,
            mica_border,
            MATERIAL_MICA,
        ),
    ];
    for ((i, (title, sub, tint, border, mat)), cr) in
        cards.iter().enumerate().zip(layout.card_rects)
    {
        let card_ior = if *mat == MATERIAL_MICA { 1.0 } else { rim_ior };
        push_rect_styled(
            &mut instances,
            cr,
            state.corner_radius,
            *tint,
            *border,
            *mat,
            card_ior,
        );
        if let Some(card_inst) = instances.last_mut() {
            card_inst.material_flags |= MATERIAL_FLAG_ELEVATION_SHADOW;
        }
        let tc = if i == 0 { COLOR_WHITE } else { text_primary };
        let sc = if i == 0 { COLOR_ACCENT_SUB } else { text_muted };
        let inner_w = (cr.w - 44.0).max(40.0);
        emit_text_glyphs(
            fit_text_to_width(title, inner_w, 1.0),
            cr.x + 22.0,
            cr.y + 22.0,
            1.0,
            tc,
            &mut glyphs,
        );
        emit_text_glyphs(
            fit_text_to_width(sub, inner_w, 0.75),
            cr.x + 22.0,
            cr.y + 50.0,
            0.75,
            sc,
            &mut glyphs,
        );
        let radius_str = format!("R: {:.0}px", state.corner_radius);
        emit_text_glyphs(
            &radius_str,
            cr.x + 22.0,
            cr.y + cr.h - 32.0,
            0.75,
            sc,
            &mut glyphs,
        );
    }

    // Unboxed Interactive Controls section directly on canvas.
    emit_text_glyphs(
        "Interactive Controls",
        x_start,
        layout.controls_label_y,
        1.0,
        text_primary,
        &mut glyphs,
    );

    // 4 Buttons: Primary, Standard, Subtle, Glass.
    let std_btn_bg = if state.dark_theme {
        [0.19, 0.21, 0.26, 0.90]
    } else {
        [0.82, 0.85, 0.90, 0.96]
    };
    let subtle_btn_bg = if state.dark_theme {
        [0.14, 0.16, 0.20, 0.56]
    } else {
        [0.88, 0.90, 0.94, 0.65]
    };
    let glass_btn_border = if state.dark_theme {
        [
            1.28,
            1.34,
            1.42,
            if state.show_specular_rim { 0.64 } else { 0.14 },
        ]
    } else {
        [
            0.18,
            0.42,
            0.78,
            if state.show_specular_rim { 0.56 } else { 0.12 },
        ]
    };
    let buttons: [ButtonSpec<'_>; 4] = [
        (
            10,
            "Primary",
            state.primary_clicks,
            [0.23, 0.53, 0.96, 1.0],
            [0.58, 0.80, 1.0, 0.28],
            MATERIAL_SOLID,
        ),
        (
            11,
            "Standard",
            state.standard_clicks,
            std_btn_bg,
            acrylic_border,
            MATERIAL_SOLID,
        ),
        (
            12,
            "Subtle",
            state.subtle_clicks,
            subtle_btn_bg,
            mica_border,
            MATERIAL_MICA,
        ),
        (
            13,
            "Glass",
            state.glass_clicks,
            glass_bg,
            glass_btn_border,
            MATERIAL_LIQUID_GLASS,
        ),
    ];
    for ((idx, (id, name, clicks, base_tint, border, mat)), br) in
        buttons.iter().enumerate().zip(layout.button_rects)
    {
        let hovered = state.hovered_id == Some(*id);
        let mut tint = *base_tint;
        if hovered {
            tint[0] = (tint[0] + 0.08).min(1.0);
            tint[1] = (tint[1] + 0.08).min(1.0);
            tint[2] = (tint[2] + 0.08).min(1.0);
        }
        let btn_ior = if *mat == MATERIAL_LIQUID_GLASS {
            rim_ior
        } else {
            1.0
        };
        push_rect_styled(&mut instances, br, 8.0, tint, *border, *mat, btn_ior);
        if *id == 13 && state.show_specular_rim {
            let boost_tint = if state.dark_theme {
                [0.52, 0.72, 1.0, 0.15]
            } else {
                [1.0, 1.0, 1.0, 0.18]
            };
            push_rect_styled(
                &mut instances,
                br,
                8.0,
                boost_tint,
                [1.35, 1.40, 1.45, 0.64],
                MATERIAL_LIQUID_GLASS,
                rim_ior,
            );
        }
        let caption = format!("{name} ({clicks})");
        let shown_cap = fit_text_to_width(&caption, (br.w - 12.0).max(20.0), 0.75);
        let caption_x = br.x + ((br.w - measure_text_width(shown_cap, 0.75)) * 0.5).max(6.0);
        let caption_color = if idx == 0 || state.dark_theme {
            COLOR_WHITE
        } else {
            COLOR_DARK_TEXT
        };
        emit_text_glyphs(
            shown_cap,
            caption_x,
            center_text_y(br.y, br.h, 0.75),
            0.75,
            caption_color,
            &mut glyphs,
        );
    }

    // Sleek 38x20 WinUI 3 toggles.
    let toggles: [(bool, &str); 3] = [
        (state.liquid_glass, "Liquid Glass"),
        (state.dark_theme, "Dark Theme"),
        (state.show_specular_rim, "Specular Rim"),
    ];
    for ((on, label), tr) in toggles.into_iter().zip(layout.toggle_rects) {
        let pill_y = tr.y + 3.0;
        push_rect(
            &mut instances,
            RectF::new(tr.x, pill_y, 38.0, 20.0),
            10.0,
            if on {
                [0.24, 0.55, 0.98, 1.0]
            } else if state.dark_theme {
                [0.26, 0.29, 0.36, 1.0]
            } else {
                [0.64, 0.68, 0.74, 1.0]
            },
            MATERIAL_SOLID,
            1.0,
        );
        let knob_x = if on { tr.x + 21.0 } else { tr.x + 3.0 };
        push_rect(
            &mut instances,
            RectF::new(knob_x, pill_y + 3.0, 14.0, 14.0),
            7.0,
            [1.0, 1.0, 1.0, 1.0],
            MATERIAL_SOLID,
            1.0,
        );
        emit_text_glyphs(
            fit_text_to_width(label, (tr.w - 48.0).max(40.0), 0.75),
            tr.x + 48.0,
            center_text_y(pill_y, 20.0, 0.75),
            0.75,
            text_primary,
            &mut glyphs,
        );
    }

    // Responsive sliders + Text Input row.
    let slider_vals: [(f32, String); 2] = [
        (
            (state.corner_radius / 28.0).clamp(0.0, 1.0),
            format!("Corner Radius: {:.0} px", state.corner_radius),
        ),
        (
            ((state.tint_opacity - 0.15) / 0.80).clamp(0.0, 1.0),
            format!("Tint Opacity: {:.0}%", state.tint_opacity * 100.0),
        ),
    ];
    for (((t, label), track), label_y) in slider_vals
        .into_iter()
        .zip(layout.slider_tracks)
        .zip(layout.slider_label_y)
    {
        emit_text_glyphs(
            fit_text_to_width(&label, track.w, 0.75),
            track.x,
            label_y,
            0.75,
            text_primary,
            &mut glyphs,
        );
        push_rect(
            &mut instances,
            track,
            1.75,
            if state.dark_theme {
                [0.22, 0.25, 0.32, 1.0]
            } else {
                [0.72, 0.76, 0.82, 1.0]
            },
            MATERIAL_SOLID,
            1.0,
        );
        push_rect(
            &mut instances,
            RectF::new(track.x, track.y, (track.w * t).max(6.0), track.h),
            1.75,
            [0.38, 0.66, 1.0, 1.0],
            MATERIAL_SOLID,
            1.0,
        );
        let thumb_x = track.x + track.w * t;
        let thumb_y = track.y + track.h * 0.5;
        push_rect_styled(
            &mut instances,
            RectF::new(thumb_x - 9.0, thumb_y - 9.0, 18.0, 18.0),
            9.0,
            if state.dark_theme {
                [0.23, 0.24, 0.27, 1.0]
            } else {
                [0.98, 0.99, 1.0, 1.0]
            },
            if state.dark_theme {
                [1.0, 1.0, 1.0, 0.14]
            } else {
                [0.0, 0.0, 0.0, 0.14]
            },
            MATERIAL_SOLID,
            1.0,
        );
        push_rect(
            &mut instances,
            RectF::new(thumb_x - 5.0, thumb_y - 5.0, 10.0, 10.0),
            5.0,
            [0.38, 0.66, 1.0, 1.0],
            MATERIAL_SOLID,
            1.0,
        );
    }

    // Text Input Field with focus border & blinking `|` glyph caret above Pass 2.
    let ir = layout.input_rect;
    let input_tint = if state.text_focused {
        if state.dark_theme {
            [0.11, 0.13, 0.18, 0.92]
        } else {
            [1.0, 1.0, 1.0, 0.98]
        }
    } else if state.dark_theme {
        [0.10, 0.12, 0.16, 0.84]
    } else {
        [0.97, 0.98, 1.0, 0.94]
    };
    push_rect_styled(
        &mut instances,
        ir,
        7.0,
        input_tint,
        if state.text_focused {
            glass_border
        } else {
            acrylic_border
        },
        if state.text_focused {
            MATERIAL_LIQUID_GLASS
        } else {
            MATERIAL_ACRYLIC
        },
        rim_ior,
    );
    emit_text_glyphs(
        "Text Input",
        layout.input_label_pos.0,
        layout.input_label_pos.1,
        0.75,
        text_primary,
        &mut glyphs,
    );
    let shown = if state.text_input.is_empty() {
        "Type here..."
    } else {
        fit_tail_to_width(state.text_input.as_str(), (ir.w - 24.0).max(40.0), 0.75)
    };
    let shown_color = if state.text_input.is_empty() {
        text_muted
    } else {
        text_primary
    };
    emit_text_glyphs(
        shown,
        ir.x + 12.0,
        center_text_y(ir.y, ir.h, 0.75),
        0.75,
        shown_color,
        &mut glyphs,
    );
    if state.caret_visible {
        let caret_x = (ir.x + 12.0 + measure_text_width(shown, 0.75) + 1.5).min(ir.x + ir.w - 10.0);
        let caret_color = if state.dark_theme {
            pack_rgba8(0x52, 0xA8, 0xFF, 0xFF)
        } else {
            pack_rgba8(0x14, 0x62, 0xD4, 0xFF)
        };
        emit_text_glyphs(
            "|",
            caret_x,
            center_text_y(ir.y, ir.h, 0.75),
            0.75,
            caret_color,
            &mut glyphs,
        );
    }

    (instances, glyphs)
}

#[allow(clippy::too_many_lines)]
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
    let mut blink_origin = std::time::Instant::now();
    let mut last_present_at: Option<std::time::Instant> = None;
    let rec = app.run_interactive_window(
        |events, w, h, frame_idx, last_stats, backend_name, win_ctrl| {
            #[allow(clippy::cast_precision_loss)]
            {
                state.viewport_size = (w as f32, h as f32);
            }
            state.window_maximized = win_ctrl.maximized;
            win_ctrl.redraw_after_ms = Some(530);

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
                        if state.on_pointer_down(x, y) && state.text_focused {
                            blink_origin = std::time::Instant::now();
                        }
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
                            if state.on_backspace() {
                                blink_origin = std::time::Instant::now();
                            }
                        }
                        0x09 => {
                            state.on_tab(false);
                        }
                        0x20..=0x7E => {
                            if let Some(ch) = char::from_u32(key_code)
                                && state.on_char(ch)
                            {
                                blink_origin = std::time::Instant::now();
                            }
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
            win_ctrl.theme = if state.dark_theme {
                ThemeMode::Dark
            } else {
                ThemeMode::Light
            };
            win_ctrl.pending_action = state.pending_window_action.take();
            let now = std::time::Instant::now();
            let wall_delta_ms =
                last_present_at.map(|prev| now.duration_since(prev).as_secs_f32() * 1000.0);
            last_present_at = Some(now);
            state.frame_count = frame_idx;
            state.record_frame_sample(last_stats.frame_ms, wall_delta_ms);
            state.caret_visible = ((blink_origin.elapsed().as_millis() / 530) & 1) == 0;
            state.dirty_tiles = last_stats.dirty_tiles;
            #[allow(clippy::cast_precision_loss)]
            build_showcase_scene(&state, w as f32, h as f32, backend_name)
        },
    )?;
    println!("closed_after_frames={}", rec.total_recorded());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{ShowcaseState, build_showcase_scene};

    #[test]
    fn pointer_click_increments_button_counter() {
        let mut state = ShowcaseState::default();
        let layout = super::ShowcaseLayout::compute(1280.0, 720.0);
        let b = layout.button_rects[0];
        assert_eq!(state.primary_clicks, 0);
        assert!(state.on_pointer_down(b.x + 10.0, b.y + 10.0));
        state.on_pointer_up();
        assert_eq!(state.primary_clicks, 1);
    }

    #[test]
    fn toggle_switch_flips_state() {
        let mut state = ShowcaseState::default();
        let layout = super::ShowcaseLayout::compute(1280.0, 720.0);
        let t = layout.toggle_rects[0];
        assert!(state.liquid_glass);
        assert!(state.on_pointer_down(t.x + 10.0, t.y + 10.0));
        assert!(!state.liquid_glass);
    }

    #[test]
    fn caption_buttons_trigger_window_actions() {
        use diam_ui_hal::WindowAction;
        let mut state = ShowcaseState::default();
        let layout = super::ShowcaseLayout::compute(1280.0, 720.0);
        let c0 = layout.caption_rects[0];
        assert!(state.on_pointer_down(c0.x + c0.w * 0.5, c0.y + c0.h * 0.5));
        state.on_pointer_up();
        assert_eq!(state.pending_window_action, Some(WindowAction::Minimize));

        let c1 = layout.caption_rects[1];
        assert!(state.on_pointer_down(c1.x + c1.w * 0.5, c1.y + c1.h * 0.5));
        state.on_pointer_up();
        assert_eq!(
            state.pending_window_action,
            Some(WindowAction::ToggleMaximize)
        );

        let c2 = layout.caption_rects[2];
        assert!(state.on_pointer_down(c2.x + c2.w * 0.5, c2.y + c2.h * 0.5));
        state.on_pointer_up();
        assert_eq!(state.pending_window_action, Some(WindowAction::Close));
    }

    #[test]
    fn frame_time_ema_prevents_999_fps_spikes() {
        let mut state = ShowcaseState::default();
        for _ in 0..20 {
            state.record_frame_sample(0.7, Some(0.7));
        }
        assert!(state.frame_ms >= 16.0 && state.frame_ms <= 17.5);
        state.record_frame_sample(20.0, Some(33.3));
        assert!(state.frame_ms > 17.0 && state.frame_ms < 22.0);
    }

    #[test]
    fn glass_button_rim_boost_and_glyph_caret_emit() {
        use diam_ui_core::gpu_types::MATERIAL_LIQUID_GLASS;
        let state = ShowcaseState {
            caret_visible: true,
            ..ShowcaseState::default()
        };
        let layout = super::ShowcaseLayout::compute(1280.0, 720.0);
        let gb = layout.button_rects[3];
        let (insts_on, glyphs_on) = build_showcase_scene(&state, 1280.0, 720.0, "Vulkan 1.3");
        let glass_btn_count = insts_on
            .iter()
            .filter(|i| {
                i.material_kind() == MATERIAL_LIQUID_GLASS
                    && (i.bounds[0] - gb.x).abs() < 0.5
                    && (i.bounds[1] - gb.y).abs() < 0.5
            })
            .count();
        assert_eq!(glass_btn_count, 2);

        let state_off = ShowcaseState {
            caret_visible: false,
            ..state
        };
        let (_, glyphs_off) = build_showcase_scene(&state_off, 1280.0, 720.0, "Vulkan 1.3");
        assert_eq!(glyphs_on.len(), glyphs_off.len() + 1);
    }

    #[test]
    fn slider_drag_updates_value() {
        let mut state = ShowcaseState::default();
        let layout = super::ShowcaseLayout::compute(1280.0, 720.0);
        let s0 = layout.slider_tracks[0];
        let s1 = layout.slider_tracks[1];
        assert!(state.on_pointer_down(s0.x + 2.0, s0.y));
        assert!(state.on_pointer_move(s0.x + s0.w, s0.y));
        state.on_pointer_up();
        assert!((state.corner_radius - 28.0).abs() < 0.01);

        assert!(state.on_pointer_down(s1.x + 2.0, s1.y));
        assert!(state.on_pointer_move(s1.x + s1.w, s1.y));
        state.on_pointer_up();
        assert!((state.tint_opacity - 0.95).abs() < 0.01);
    }

    #[test]
    fn keyboard_text_input_edits_buffer() {
        let mut state = ShowcaseState::default();
        let layout = super::ShowcaseLayout::compute(1280.0, 720.0);
        let ir = layout.input_rect;
        assert!(state.on_pointer_down(ir.x + 12.0, ir.y + 12.0));
        assert!(state.text_focused);
        assert!(state.on_backspace());
        assert!(state.on_char('3'));
        assert!(state.text_input.ends_with('3'));
    }

    #[test]
    fn narrow_half_screen_layout_fits_all_controls_without_clipping() {
        let layout = super::ShowcaseLayout::compute(640.0, 752.0);
        for r in layout.card_rects {
            assert!(r.x + r.w <= 640.0);
        }
        for r in layout.button_rects {
            assert!(r.x + r.w <= 640.0);
        }
        for r in layout.slider_tracks {
            assert!(r.x + r.w <= 640.0);
        }
        assert!(layout.input_rect.x + layout.input_rect.w <= 640.0);
    }

    #[test]
    fn telemetry_lines_fit_without_truncation() {
        let max_w = 216.0_f32;
        for line in [
            "Backend: Vulkan 1.3",
            "Frame: 1248 | 16.6 ms (60 FPS)",
            "Tiles: 14 / 920 (1280x720)",
        ] {
            assert_eq!(
                super::fit_text_to_width(line, max_w, 0.80),
                line,
                "telemetry line truncated: {line}"
            );
        }
    }

    #[test]
    fn showcase_emits_nonzero_glyphs_and_instances() {
        let state = ShowcaseState::default();
        let (instances, glyphs) = build_showcase_scene(&state, 1280.0, 720.0, "Software");
        assert!(instances.len() >= 15);
        assert!(glyphs.len() > 100);
    }

    #[test]
    fn showcase_emits_all_four_canonical_materials_and_responds_to_controls() {
        use diam_ui_core::gpu_types::{
            MATERIAL_ACRYLIC, MATERIAL_LIQUID_GLASS, MATERIAL_MICA, MATERIAL_SOLID,
        };
        let mut state = ShowcaseState::default();
        let (base_insts, _) = build_showcase_scene(&state, 1280.0, 720.0, "Vulkan");
        for kind in [
            MATERIAL_SOLID,
            MATERIAL_LIQUID_GLASS,
            MATERIAL_ACRYLIC,
            MATERIAL_MICA,
        ] {
            assert!(
                base_insts.iter().any(|i| i.material_kind() == kind),
                "missing canonical material {kind} in showcase scene"
            );
        }

        state.tint_opacity = 0.80;
        state.corner_radius = 24.0;
        state.show_specular_rim = false;
        let (mod_insts, _) = build_showcase_scene(&state, 1280.0, 720.0, "Vulkan");
        assert!(
            mod_insts
                .iter()
                .any(|i| i.material_kind() == MATERIAL_ACRYLIC
                    && (i.tint_rgba[3] - 0.80).abs() < 1e-4)
        );
        assert!(
            mod_insts
                .iter()
                .any(|i| (i.corner_radii[0] - 24.0).abs() < 1e-4)
        );
        assert!(
            mod_insts
                .iter()
                .filter(|i| i.material_kind() == MATERIAL_LIQUID_GLASS)
                .all(|i| (i.refraction_ior - 1.0).abs() < 1e-4)
        );

        for tab in 0..4 {
            for dark in [true, false] {
                let s = ShowcaseState {
                    active_tab: tab,
                    dark_theme: dark,
                    ..ShowcaseState::default()
                };
                let (insts, glyphs) = build_showcase_scene(&s, 1280.0, 720.0, "Software");
                assert!(insts.len() >= 15);
                assert!(glyphs.len() > 100);
            }
        }
    }
}