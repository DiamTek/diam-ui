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

//! Security audit tests (`SEC-FONT-01`, `SEC-THEME-01`, `SEC-SHADER-01`,
//! `SEC-PASS-01`, destructive dialog focus guard) and deterministic
//! `Xoshiro256++` 10,000-iteration property fuzzing over layout and culling.

use diam_ui::core::arena::NodeId;
use diam_ui::core::cull::{OccluderList, TileGrid};
use diam_ui::core::error::DiamUiError;
use diam_ui::core::geometry::{Constraints, Rect, Size};
use diam_ui::core::integrity::{
    SHADER_BUNDLE_MAGIC, SHADER_BUNDLE_VERSION, SHADER_ENTRY_SIZE, SHADER_HEADER_SIZE, ShaderStage,
    ShaderTarget, parse_and_verify_shader_bundle, sha256,
};
use diam_ui::core::sensitive::SensitiveBuffer;
use diam_ui::core::tree::NodeTree;
use diam_ui::fluent::{
    ConfirmDialog, DUITHEME_MAX_BYTES, DUITHEME_MAX_DEPTH, DialogFocusTarget, parse_duitheme_json,
};
use diam_ui::hal::a11y::{A11yNode, A11yRole};
use diam_ui::layout::{
    DockPanel, Grid, MeasureCache, Orientation, StackPanel, TrackSize, WrapPanel, run_measure,
};
use diam_ui::text::FontFace;

struct Xoshiro256PlusPlus {
    s: [u64; 4],
}

impl Xoshiro256PlusPlus {
    const fn new(seed: u64) -> Self {
        Self {
            s: [
                seed ^ 0x9E37_79B9_7F4A_7C15,
                seed.wrapping_mul(0xBF58_476D_1CE4_E5B9),
                seed.wrapping_add(0x94D0_49BB_1331_11EB),
                seed.rotate_left(17) ^ 0x517C_C1B7_2722_0A95,
            ],
        }
    }

    fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[allow(clippy::cast_precision_loss)]
    fn next_unit_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1_u32 << 24) as f32)
    }
}

#[test]
fn sec_font_01_malformed_and_truncated_ttf_rejected() {
    assert!(FontFace::parse(&[]).is_err());
    assert!(FontFace::parse(&[0x00, 0x01, 0x00, 0x00]).is_err());

    let mut bogus_header = [0_u8; 16];
    bogus_header[0..4].copy_from_slice(&[0x00, 0x01, 0x00, 0x00]);
    bogus_header[4..6].copy_from_slice(&u16::MAX.to_be_bytes());
    assert!(FontFace::parse(&bogus_header).is_err());

    let mut rng = Xoshiro256PlusPlus::new(0xF017_2026);
    for _ in 0..64 {
        let len = usize::try_from(rng.next_u64() % 128).unwrap_or(0);
        let mut buf = Vec::with_capacity(len);
        for _ in 0..len {
            buf.push(u8::try_from(rng.next_u64() & 0xFF).unwrap_or(0));
        }
        assert!(FontFace::parse(&buf).is_err());
    }
}

#[test]
fn sec_theme_01_duitheme_depth_and_size_caps() {
    let deep = "{".repeat(DUITHEME_MAX_DEPTH + 4) + &"}".repeat(DUITHEME_MAX_DEPTH + 4);
    assert!(parse_duitheme_json(deep.as_bytes()).is_err());

    let oversized = " ".repeat(DUITHEME_MAX_BYTES + 1);
    assert!(parse_duitheme_json(oversized.as_bytes()).is_err());
}

#[test]
fn sec_shader_01_tampered_duishader_sha256_rejected() {
    let payload = b"diam-ui-test-wgsl-payload";
    let entry_offset = u64::try_from(SHADER_HEADER_SIZE + SHADER_ENTRY_SIZE).unwrap_or(0);
    let entry_len = u64::try_from(payload.len()).unwrap_or(0);

    let mut body = Vec::with_capacity(SHADER_ENTRY_SIZE + payload.len());
    body.extend_from_slice(&1_u32.to_le_bytes()); // shader_id
    body.extend_from_slice(&(ShaderTarget::Wgsl10 as u16).to_le_bytes());
    body.extend_from_slice(&(ShaderStage::Fragment as u16).to_le_bytes());
    body.extend_from_slice(&entry_offset.to_le_bytes());
    body.extend_from_slice(&entry_len.to_le_bytes());
    body.extend_from_slice(payload);

    let total_len = u64::try_from(SHADER_HEADER_SIZE + body.len()).unwrap_or(0);
    let digest = sha256(&body);

    let mut bundle = Vec::with_capacity(SHADER_HEADER_SIZE + body.len());
    bundle.extend_from_slice(&SHADER_BUNDLE_MAGIC);
    bundle.extend_from_slice(&SHADER_BUNDLE_VERSION.to_le_bytes());
    bundle.extend_from_slice(&1_u16.to_le_bytes()); // entry_count
    bundle.extend_from_slice(&total_len.to_le_bytes());
    bundle.extend_from_slice(&digest);
    bundle.extend_from_slice(&body);

    assert!(parse_and_verify_shader_bundle(&bundle).is_ok());

    if let Some(last) = bundle.last_mut() {
        *last ^= 0x01;
    }
    let err = parse_and_verify_shader_bundle(&bundle).err();
    assert_eq!(err, Some(DiamUiError::InvalidShaderBundle));
}

#[test]
fn sec_pass_01_sensitive_buffer_and_a11y_password_redaction() {
    let mut secret = SensitiveBuffer::new();
    assert!(secret.push_slice(b"hunter2").is_ok());
    assert_eq!(format!("{secret:?}"), "[REDACTED]");
    secret.clear();
    assert!(secret.is_empty());
    assert_eq!(secret.as_bytes(), &[] as &[u8]);

    let mut pw_node = A11yNode::new(
        NodeId::new(1, 1),
        A11yRole::PasswordInput,
        String::from("Password"),
        Rect::new(0.0, 0.0, 200.0, 32.0),
    );
    pw_node.set_value(Some(String::from("s3cr3t")));
    assert_eq!(pw_node.value(), None);

    let destructive = ConfirmDialog::new(String::from("Delete workspace?"), true);
    assert_eq!(destructive.initial_focus, DialogFocusTarget::Cancel);
}

#[test]
fn fuzz_layout_and_cull_10k_iterations_xoshiro256pp() {
    let mut rng = Xoshiro256PlusPlus::new(0xD1A7_0100_2026);
    let Ok(mut grid) = TileGrid::new(256, 256, 2) else {
        return;
    };
    let mut occluders = OccluderList::new();
    let mut dirty = Vec::new();
    let mut cache = MeasureCache::new();

    for iter in 0..10_000_u64 {
        let min_w = rng.next_unit_f32() * 120.0;
        let max_w = min_w + rng.next_unit_f32() * 400.0;
        let min_h = rng.next_unit_f32() * 80.0;
        let max_h = min_h + rng.next_unit_f32() * 300.0;
        let constraints = Constraints::new(min_w, max_w, min_h, max_h);

        let mut tree = NodeTree::new();
        let Ok(root) = tree.create_node() else {
            break;
        };
        tree.set_root(Some(root));
        let child_count = usize::try_from(rng.next_u64() % 5).unwrap_or(0);
        for _ in 0..child_count {
            if let Ok(child) = tree.create_node() {
                let _ = tree.append_child(root, child);
            }
        }

        let measured = match iter % 4 {
            0 => {
                let solver = StackPanel {
                    orientation: if iter % 8 == 0 {
                        Orientation::Horizontal
                    } else {
                        Orientation::Vertical
                    },
                    spacing: rng.next_unit_f32() * 16.0,
                    child_default_size: Size::new(
                        rng.next_unit_f32() * 64.0,
                        rng.next_unit_f32() * 48.0,
                    ),
                };
                run_measure(&solver, &mut tree, &mut cache, root, constraints)
            }
            1 => {
                let solver = Grid {
                    cols: vec![TrackSize::Px(40.0), TrackSize::Star(1.0)],
                    rows: vec![TrackSize::Auto, TrackSize::Star(1.0)],
                    placements: Vec::new(),
                    auto_size: Size::new(32.0, 24.0),
                };
                run_measure(&solver, &mut tree, &mut cache, root, constraints)
            }
            2 => {
                let solver = DockPanel::default();
                run_measure(&solver, &mut tree, &mut cache, root, constraints)
            }
            _ => {
                let solver = WrapPanel {
                    orientation: Orientation::Horizontal,
                    spacing: rng.next_unit_f32() * 8.0,
                    item_size: Size::new(
                        10.0 + rng.next_unit_f32() * 40.0,
                        10.0 + rng.next_unit_f32() * 30.0,
                    ),
                };
                run_measure(&solver, &mut tree, &mut cache, root, constraints)
            }
        };

        assert!(measured.width.is_finite() && measured.height.is_finite());
        assert!(measured.width >= constraints.min_width && measured.width <= constraints.max_width);
        assert!(
            measured.height >= constraints.min_height && measured.height <= constraints.max_height
        );

        let rx = rng.next_unit_f32() * 256.0;
        let ry = rng.next_unit_f32() * 256.0;
        let rw = rng.next_unit_f32() * 128.0;
        let rh = rng.next_unit_f32() * 128.0;
        let rect = Rect::new(rx, ry, rw, rh);

        occluders.clear();
        occluders.push(rect);
        let _ = occluders.is_occluded(Rect::new(rx + 1.0, ry + 1.0, rw * 0.5, rh * 0.5));

        grid.begin_frame();
        grid.record_instance(rect, rng.next_u64());
        let img = usize::try_from(iter % 2).unwrap_or(0);
        if grid.diff_dirty_tiles(img, &mut dirty).is_ok() {
            for coord in &dirty {
                assert!(coord.x < grid.tiles_x());
                assert!(coord.y < grid.tiles_y());
            }
        }
    }
}