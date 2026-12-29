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

//! Offline `.duishader` bundle builder and SHA-256 verifier.

#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;

use diam_ui_core::error::DiamUiError;
use diam_ui_core::integrity::{
    SHADER_BUNDLE_MAGIC, SHADER_BUNDLE_VERSION, SHADER_ENTRY_SIZE, SHADER_HEADER_SIZE,
    ShaderBundle, ShaderStage, ShaderTarget, parse_and_verify_shader_bundle, sha256,
};

pub mod spirv;

/// Builds the default embedded `.duishader` bundle containing valid SPIR-V 1.6
/// vertex and fragment stages for all 5 `diam-ui` material pipelines.
///
/// # Errors
///
/// Returns [`DiamUiError`] if bundle serialization or SHA-256 verification fails.
pub fn build_default_bundle() -> Result<Vec<u8>, DiamUiError> {
    let inputs = [
        (1_u32, ShaderStage::Vertex, "vs_kawase_blur"),
        (2_u32, ShaderStage::Fragment, "fs_kawase_blur"),
        (3_u32, ShaderStage::Vertex, "vs_opaque_solid"),
        (4_u32, ShaderStage::Fragment, "fs_opaque_solid"),
        (5_u32, ShaderStage::Vertex, "vs_acrylic_flat"),
        (6_u32, ShaderStage::Fragment, "fs_acrylic_flat"),
        (7_u32, ShaderStage::Vertex, "vs_liquid_glass_rim"),
        (8_u32, ShaderStage::Fragment, "fs_liquid_glass_rim"),
        (9_u32, ShaderStage::Vertex, "vs_glyphs"),
        (10_u32, ShaderStage::Fragment, "fs_glyphs"),
    ];
    let shader_inputs: Vec<ShaderInput> = inputs
        .into_iter()
        .map(|(shader_id, stage, entry)| ShaderInput {
            shader_id,
            target: ShaderTarget::SpirV16,
            stage,
            bytes: spirv::emit_spirv_1_6_module(stage, entry),
        })
        .collect();
    build_bundle(&shader_inputs)
}

/// Input shader entry to be packaged into a `.duishader` bundle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderInput {
    /// Numeric shader identifier.
    pub shader_id: u32,
    /// Target bytecode or source format.
    pub target: ShaderTarget,
    /// Pipeline stage.
    pub stage: ShaderStage,
    /// Raw shader bytes.
    pub bytes: Vec<u8>,
}

/// Encodes `inputs` into a SHA-256-sealed `.duishader` binary bundle and round-trip verifies it.
///
/// # Errors
///
/// Returns [`DiamUiError::CapacityExceeded`] if the entry count exceeds `u16::MAX`, or
/// [`DiamUiError::InvalidShaderBundle`] if round-trip verification fails.
pub fn build_bundle(inputs: &[ShaderInput]) -> Result<Vec<u8>, DiamUiError> {
    let entry_count = u16::try_from(inputs.len()).map_err(|_| DiamUiError::CapacityExceeded)?;
    let table_len = inputs
        .len()
        .checked_mul(SHADER_ENTRY_SIZE)
        .ok_or(DiamUiError::CapacityExceeded)?;
    let data_start = SHADER_HEADER_SIZE
        .checked_add(table_len)
        .ok_or(DiamUiError::CapacityExceeded)?;

    let mut payload = Vec::new();
    let mut table = Vec::with_capacity(table_len);
    let mut cursor = data_start;

    for input in inputs {
        let len = input.bytes.len();
        let offset_u64 = u64::try_from(cursor).map_err(|_| DiamUiError::CapacityExceeded)?;
        let len_u64 = u64::try_from(len).map_err(|_| DiamUiError::CapacityExceeded)?;
        table.extend_from_slice(&input.shader_id.to_le_bytes());
        table.extend_from_slice(&(input.target as u16).to_le_bytes());
        table.extend_from_slice(&(input.stage as u16).to_le_bytes());
        table.extend_from_slice(&offset_u64.to_le_bytes());
        table.extend_from_slice(&len_u64.to_le_bytes());
        payload.extend_from_slice(&input.bytes);
        cursor = cursor
            .checked_add(len)
            .ok_or(DiamUiError::CapacityExceeded)?;
    }

    let mut body = Vec::with_capacity(table.len().saturating_add(payload.len()));
    body.extend_from_slice(&table);
    body.extend_from_slice(&payload);

    let digest = sha256(&body);
    let total_len = u64::try_from(SHADER_HEADER_SIZE.saturating_add(body.len()))
        .map_err(|_| DiamUiError::CapacityExceeded)?;

    let mut out = Vec::with_capacity(SHADER_HEADER_SIZE.saturating_add(body.len()));
    out.extend_from_slice(&SHADER_BUNDLE_MAGIC);
    out.extend_from_slice(&SHADER_BUNDLE_VERSION.to_le_bytes());
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&total_len.to_le_bytes());
    out.extend_from_slice(&digest);
    out.extend_from_slice(&body);

    // Fail-closed round-trip verification via the runtime parser.
    let _ = parse_and_verify_shader_bundle(&out)?;
    Ok(out)
}

/// Verifies a `.duishader` bundle byte slice using the runtime integrity parser.
///
/// # Errors
///
/// Returns [`DiamUiError::InvalidShaderBundle`] if header, bounds, or SHA-256 checks fail.
pub fn verify_bundle(bytes: &[u8]) -> Result<ShaderBundle<'_>, DiamUiError> {
    parse_and_verify_shader_bundle(bytes)
}

/// Collects shader source/bytecode files from `dir` in deterministic filename order.
///
/// # Errors
///
/// Returns an `std::io::Error` if the directory or any file cannot be read.
pub fn collect_shaders_from_dir(dir: &Path) -> std::io::Result<Vec<ShaderInput>> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() {
            paths.push(path);
        }
    }
    paths.sort();

    let mut inputs = Vec::new();
    for (idx, path) in paths.into_iter().enumerate() {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let target = match ext.as_str() {
            "spv" => ShaderTarget::SpirV16,
            "msl" | "metal" => ShaderTarget::Msl40,
            "wgsl" => ShaderTarget::Wgsl10,
            "glsl" | "frag" | "vert" => ShaderTarget::GlslEs300,
            _ => continue,
        };
        let stage = match ext.as_str() {
            "vert" => ShaderStage::Vertex,
            "comp" => ShaderStage::Compute,
            _ => ShaderStage::Fragment,
        };
        let bytes = fs::read(&path)?;
        let shader_id = u32::try_from(idx.saturating_add(1)).unwrap_or(u32::MAX);
        inputs.push(ShaderInput {
            shader_id,
            target,
            stage,
            bytes,
        });
    }
    Ok(inputs)
}

/// Formats a 32-byte digest as lowercase hexadecimal.
#[must_use]
pub fn hex_encode(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::{ShaderInput, build_bundle, verify_bundle};
    use diam_ui_core::integrity::{ShaderStage, ShaderTarget};

    #[test]
    fn round_trip_pack_and_verify() {
        let inputs = vec![
            ShaderInput {
                shader_id: 1,
                target: ShaderTarget::Wgsl10,
                stage: ShaderStage::Fragment,
                bytes: b"@fragment fn main() -> @location(0) vec4<f32> { return vec4(1.0); }"
                    .to_vec(),
            },
            ShaderInput {
                shader_id: 2,
                target: ShaderTarget::SpirV16,
                stage: ShaderStage::Vertex,
                bytes: vec![0x03, 0x02, 0x23, 0x07],
            },
        ];
        let bundle = build_bundle(&inputs).unwrap();
        let parsed = verify_bundle(&bundle).unwrap();
        assert_eq!(parsed.entries.len(), 2);
        assert_eq!(
            parsed.entry_bytes(&parsed.entries[0]),
            Some(inputs[0].bytes.as_slice())
        );
    }

    #[test]
    fn corrupt_payload_fails_verification() {
        let inputs = vec![ShaderInput {
            shader_id: 1,
            target: ShaderTarget::Wgsl10,
            stage: ShaderStage::Fragment,
            bytes: b"fn main() {}".to_vec(),
        }];
        let mut bundle = build_bundle(&inputs).unwrap();
        let last = bundle.len() - 1;
        bundle[last] ^= 0xFF;
        assert!(verify_bundle(&bundle).is_err());
    }

    #[test]
    fn embedded_default_duishader_matches_builder() {
        let built = super::build_default_bundle().unwrap();
        let embedded = include_bytes!("../../diam-ui-gpu/assets/default.duishader");
        assert_eq!(built.as_slice(), embedded.as_slice());
    }
}