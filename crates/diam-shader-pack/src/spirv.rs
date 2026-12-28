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

//! Deterministic pure-Rust SPIR-V 1.6 bytecode emitter for `diam-ui` shaders.

#![forbid(unsafe_code)]

use diam_ui_core::integrity::ShaderStage;

/// SPIR-V binary magic number (`0x0723_0203`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
/// SPIR-V 1.6 version word (`1 << 16 | 6 << 8`).
pub const SPIRV_VERSION_1_6: u32 = 0x0001_0600;

const OP_CAPABILITY: u16 = 17;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;

const CAP_SHADER: u32 = 1;
const ADDRESSING_LOGICAL: u32 = 0;
const MEMORY_GLSL450: u32 = 1;
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;

fn push_word(out: &mut Vec<u8>, word: u32) {
    out.extend_from_slice(&word.to_le_bytes());
}

fn push_op(out: &mut Vec<u8>, opcode: u16, operands: &[u32]) {
    let word_count = u32::try_from(operands.len().saturating_add(1)).unwrap_or(1);
    push_word(out, (word_count << 16) | u32::from(opcode));
    for &op in operands {
        push_word(out, op);
    }
}

fn encode_name_words(name: &str) -> Vec<u32> {
    let bytes = name.as_bytes();
    let padded_len = (bytes.len() + 1).div_ceil(4) * 4;
    let mut padded = vec![0_u8; padded_len];
    for (dst, &src) in padded.iter_mut().zip(bytes.iter()) {
        *dst = src;
    }
    let mut words = Vec::with_capacity(padded_len / 4);
    for chunk in padded.as_chunks::<4>().0 {
        words.push(u32::from_le_bytes(*chunk));
    }
    words
}

/// Emits a valid, self-contained SPIR-V 1.6 module for the given `stage` and `entry_name`.
#[must_use]
pub fn emit_spirv_1_6_module(stage: ShaderStage, entry_name: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(128);
    // 5-word SPIR-V header: magic, version, generator, bound, schema.
    push_word(&mut out, SPIRV_MAGIC);
    push_word(&mut out, SPIRV_VERSION_1_6);
    push_word(&mut out, 0x0044_5455); // DiamTek generator ID
    push_word(&mut out, 5); // ID bound (1..=4)
    push_word(&mut out, 0); // schema

    // OpCapability Shader
    push_op(&mut out, OP_CAPABILITY, &[CAP_SHADER]);
    // OpMemoryModel Logical GLSL450
    push_op(
        &mut out,
        OP_MEMORY_MODEL,
        &[ADDRESSING_LOGICAL, MEMORY_GLSL450],
    );

    // OpEntryPoint <Model> %main "<entry_name>"
    let exec_model = match stage {
        ShaderStage::Vertex => EXEC_MODEL_VERTEX,
        ShaderStage::Fragment => EXEC_MODEL_FRAGMENT,
        ShaderStage::Compute => EXEC_MODEL_GL_COMPUTE,
    };
    let mut ep_ops = Vec::with_capacity(6);
    ep_ops.push(exec_model);
    ep_ops.push(1); // %main ID
    ep_ops.extend(encode_name_words(entry_name));
    push_op(&mut out, OP_ENTRY_POINT, &ep_ops);

    if stage == ShaderStage::Fragment {
        push_op(
            &mut out,
            OP_EXECUTION_MODE,
            &[1, EXEC_MODE_ORIGIN_UPPER_LEFT],
        );
    }

    // %void = OpTypeVoid (id 2)
    push_op(&mut out, OP_TYPE_VOID, &[2]);
    // %fn_void = OpTypeFunction %void (id 3)
    push_op(&mut out, OP_TYPE_FUNCTION, &[3, 2]);
    // %main = OpFunction %void None %fn_void (id 1)
    push_op(&mut out, OP_FUNCTION, &[2, 1, 0, 3]);
    // %entry = OpLabel (id 4)
    push_op(&mut out, OP_LABEL, &[4]);
    // OpReturn
    push_op(&mut out, OP_RETURN, &[]);
    // OpFunctionEnd
    push_op(&mut out, OP_FUNCTION_END, &[]);
    out
}

#[cfg(test)]
mod tests {
    use super::{SPIRV_MAGIC, SPIRV_VERSION_1_6, emit_spirv_1_6_module};
    use diam_ui_core::integrity::ShaderStage;

    #[test]
    fn emitted_spirv_has_valid_header_and_alignment() {
        let bytes = emit_spirv_1_6_module(ShaderStage::Fragment, "main");
        assert_eq!(bytes.len() % 4, 0);
        let magic = bytes
            .get(0..4)
            .and_then(|s| <[u8; 4]>::try_from(s).ok())
            .map(u32::from_le_bytes);
        let version = bytes
            .get(4..8)
            .and_then(|s| <[u8; 4]>::try_from(s).ok())
            .map(u32::from_le_bytes);
        assert_eq!(magic, Some(SPIRV_MAGIC));
        assert_eq!(version, Some(SPIRV_VERSION_1_6));
    }
}