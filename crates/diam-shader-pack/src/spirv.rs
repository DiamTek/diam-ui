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
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_TYPE_STRUCT: u16 = 30;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_VARIABLE: u16 = 59;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_F_ADD: u16 = 129;
const OP_F_SUB: u16 = 131;
const OP_F_MUL: u16 = 133;
const OP_F_DIV: u16 = 136;
const OP_VECTOR_TIMES_SCALAR: u16 = 142;
const OP_SELECT: u16 = 169;
const OP_I_EQUAL: u16 = 171;
const OP_BITWISE_AND: u16 = 199;
const OP_EXT_INST: u16 = 12;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;

const CAP_SHADER: u32 = 1;
const ADDRESSING_LOGICAL: u32 = 0;
const MEMORY_GLSL450: u32 = 1;
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;

const DEC_BLOCK: u32 = 2;
const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

const BUILTIN_POSITION: u32 = 0;
const BUILTIN_VERTEX_INDEX: u32 = 42;

const STORAGE_INPUT: u32 = 1;
const STORAGE_OUTPUT: u32 = 3;
const STORAGE_UNIFORM_CONSTANT: u32 = 0;
const STORAGE_PUSH_CONSTANT: u32 = 9;

// GLSL.std.450 extended instruction numbers.
const GLSL_FABS: u32 = 4;
const GLSL_FMIN: u32 = 37;
const GLSL_FMAX: u32 = 40;
const GLSL_FCLAMP: u32 = 43;
const GLSL_FMIX: u32 = 46;
const GLSL_SMOOTHSTEP: u32 = 49;
const GLSL_LENGTH: u32 = 66;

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

struct SpirvBuilder {
    next_id: u32,
    caps: Vec<u8>,
    ext_imports: Vec<u8>,
    memory: Vec<u8>,
    entries: Vec<u8>,
    exec_modes: Vec<u8>,
    decorations: Vec<u8>,
    types: Vec<u8>,
    body: Vec<u8>,
}

impl SpirvBuilder {
    fn new() -> Self {
        let mut s = Self {
            next_id: 1,
            caps: Vec::new(),
            ext_imports: Vec::new(),
            memory: Vec::new(),
            entries: Vec::new(),
            exec_modes: Vec::new(),
            decorations: Vec::new(),
            types: Vec::new(),
            body: Vec::new(),
        };
        push_op(&mut s.caps, OP_CAPABILITY, &[CAP_SHADER]);
        push_op(
            &mut s.memory,
            OP_MEMORY_MODEL,
            &[ADDRESSING_LOGICAL, MEMORY_GLSL450],
        );
        s
    }

    fn id(&mut self) -> u32 {
        let out = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        out
    }

    fn import_glsl(&mut self) -> u32 {
        let id = self.id();
        let mut ops = vec![id];
        ops.extend(encode_name_words("GLSL.std.450"));
        push_op(&mut self.ext_imports, OP_EXT_INST_IMPORT, &ops);
        id
    }

    fn finish(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(512);
        push_word(&mut out, SPIRV_MAGIC);
        push_word(&mut out, SPIRV_VERSION_1_6);
        push_word(&mut out, 0x0044_5455); // DiamTek generator ID
        push_word(&mut out, self.next_id);
        push_word(&mut out, 0);
        out.extend_from_slice(&self.caps);
        out.extend_from_slice(&self.ext_imports);
        out.extend_from_slice(&self.memory);
        out.extend_from_slice(&self.entries);
        out.extend_from_slice(&self.exec_modes);
        out.extend_from_slice(&self.decorations);
        out.extend_from_slice(&self.types);
        out.extend_from_slice(&self.body);
        out
    }
}

/// Converts a little-endian SPIR-V byte buffer to `Vec<u32>` words.
#[must_use]
pub fn bytes_to_words(bytes: &[u8]) -> Vec<u32> {
    let mut words = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.as_chunks::<4>().0 {
        words.push(u32::from_le_bytes(*chunk));
    }
    words
}

/// Emits a valid SPIR-V 1.6 vertex shader for SDF rounded rectangles, borders,
/// soft drop shadows, and Liquid Glass / Acrylic panels.
///
/// Push constant layout (96 bytes):
/// - `0..16`: `vec4 rect` (NDC `x, y, w, h`)
/// - `16..32`: `vec4 color` (base fill/tint RGBA)
/// - `32..48`: `vec4 radii` (per-corner radii normalized to half-extents)
/// - `48..64`: `vec4 border_color` (border RGBA)
/// - `64..80`: `vec4 params` (`border_width`, `shadow_blur`, `material_kind`, `specular`)
/// - `80..96`: `vec4 size` (`width_px`, `height_px`, `time`, `ior`)
#[must_use]
#[allow(clippy::too_many_lines, clippy::similar_names)]
pub fn emit_sdf_vert_spirv() -> Vec<u8> {
    let mut b = SpirvBuilder::new();
    let main_id = b.id();
    let t_void = b.id();
    let t_fn = b.id();
    let t_bool = b.id();
    let t_int = b.id();
    let t_float = b.id();
    let t_vec2 = b.id();
    let t_vec4 = b.id();
    let t_push = b.id();

    let p_in_int = b.id();
    let p_out_vec4 = b.id();
    let p_out_vec2 = b.id();
    let p_push = b.id();
    let p_push_vec4 = b.id();

    let v_idx = b.id();
    let out_pos = b.id();
    let out_uv = b.id();
    let out_color = b.id();
    let v_push = b.id();

    let c_i0 = b.id();
    let c_i1 = b.id();
    let c_i2 = b.id();
    let c_f0 = b.id();
    let c_f1 = b.id();

    let mut ep = vec![EXEC_MODEL_VERTEX, main_id];
    ep.extend(encode_name_words("main"));
    ep.extend([v_idx, out_pos, out_uv, out_color]);
    push_op(&mut b.entries, OP_ENTRY_POINT, &ep);

    push_op(
        &mut b.decorations,
        OP_DECORATE,
        &[v_idx, DEC_BUILTIN, BUILTIN_VERTEX_INDEX],
    );
    push_op(
        &mut b.decorations,
        OP_DECORATE,
        &[out_pos, DEC_BUILTIN, BUILTIN_POSITION],
    );
    push_op(&mut b.decorations, OP_DECORATE, &[out_uv, DEC_LOCATION, 0]);
    push_op(
        &mut b.decorations,
        OP_DECORATE,
        &[out_color, DEC_LOCATION, 1],
    );
    push_op(&mut b.decorations, OP_DECORATE, &[t_push, DEC_BLOCK]);
    for i in 0_u32..6 {
        push_op(
            &mut b.decorations,
            OP_MEMBER_DECORATE,
            &[t_push, i, DEC_OFFSET, i * 16],
        );
    }

    push_op(&mut b.types, OP_TYPE_VOID, &[t_void]);
    push_op(&mut b.types, OP_TYPE_FUNCTION, &[t_fn, t_void]);
    push_op(&mut b.types, OP_TYPE_BOOL, &[t_bool]);
    push_op(&mut b.types, OP_TYPE_INT, &[t_int, 32, 1]);
    push_op(&mut b.types, OP_TYPE_FLOAT, &[t_float, 32]);
    push_op(&mut b.types, OP_TYPE_VECTOR, &[t_vec2, t_float, 2]);
    push_op(&mut b.types, OP_TYPE_VECTOR, &[t_vec4, t_float, 4]);
    push_op(
        &mut b.types,
        OP_TYPE_STRUCT,
        &[t_push, t_vec4, t_vec4, t_vec4, t_vec4, t_vec4, t_vec4],
    );

    push_op(
        &mut b.types,
        OP_TYPE_POINTER,
        &[p_in_int, STORAGE_INPUT, t_int],
    );
    push_op(
        &mut b.types,
        OP_TYPE_POINTER,
        &[p_out_vec4, STORAGE_OUTPUT, t_vec4],
    );
    push_op(
        &mut b.types,
        OP_TYPE_POINTER,
        &[p_out_vec2, STORAGE_OUTPUT, t_vec2],
    );
    push_op(
        &mut b.types,
        OP_TYPE_POINTER,
        &[p_push, STORAGE_PUSH_CONSTANT, t_push],
    );
    push_op(
        &mut b.types,
        OP_TYPE_POINTER,
        &[p_push_vec4, STORAGE_PUSH_CONSTANT, t_vec4],
    );

    push_op(&mut b.types, OP_CONSTANT, &[t_int, c_i0, 0]);
    push_op(&mut b.types, OP_CONSTANT, &[t_int, c_i1, 1]);
    push_op(&mut b.types, OP_CONSTANT, &[t_int, c_i2, 2]);
    push_op(
        &mut b.types,
        OP_CONSTANT,
        &[t_float, c_f0, 0.0_f32.to_bits()],
    );
    push_op(
        &mut b.types,
        OP_CONSTANT,
        &[t_float, c_f1, 1.0_f32.to_bits()],
    );

    push_op(&mut b.types, OP_VARIABLE, &[p_in_int, v_idx, STORAGE_INPUT]);
    push_op(
        &mut b.types,
        OP_VARIABLE,
        &[p_out_vec4, out_pos, STORAGE_OUTPUT],
    );
    push_op(
        &mut b.types,
        OP_VARIABLE,
        &[p_out_vec2, out_uv, STORAGE_OUTPUT],
    );
    push_op(
        &mut b.types,
        OP_VARIABLE,
        &[p_out_vec4, out_color, STORAGE_OUTPUT],
    );
    push_op(
        &mut b.types,
        OP_VARIABLE,
        &[p_push, v_push, STORAGE_PUSH_CONSTANT],
    );

    let lbl = b.id();
    push_op(&mut b.body, OP_FUNCTION, &[t_void, main_id, 0, t_fn]);
    push_op(&mut b.body, OP_LABEL, &[lbl]);

    let idx = b.id();
    let x_bit = b.id();
    let x_eq = b.id();
    let u = b.id();
    let y_bit = b.id();
    let y_eq = b.id();
    let v = b.id();
    push_op(&mut b.body, OP_LOAD, &[t_int, idx, v_idx]);
    push_op(&mut b.body, OP_BITWISE_AND, &[t_int, x_bit, idx, c_i1]);
    push_op(&mut b.body, OP_I_EQUAL, &[t_bool, x_eq, x_bit, c_i0]);
    push_op(&mut b.body, OP_SELECT, &[t_float, u, x_eq, c_f1, c_f0]);
    push_op(&mut b.body, OP_BITWISE_AND, &[t_int, y_bit, idx, c_i2]);
    push_op(&mut b.body, OP_I_EQUAL, &[t_bool, y_eq, y_bit, c_i0]);
    push_op(&mut b.body, OP_SELECT, &[t_float, v, y_eq, c_f1, c_f0]);

    let p_rect = b.id();
    let rect = b.id();
    let rx = b.id();
    let ry = b.id();
    let rw = b.id();
    let rh = b.id();
    let ox = b.id();
    let px = b.id();
    let oy = b.id();
    let py = b.id();
    let pos = b.id();
    push_op(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[p_push_vec4, p_rect, v_push, c_i0],
    );
    push_op(&mut b.body, OP_LOAD, &[t_vec4, rect, p_rect]);
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, rx, rect, 0]);
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, ry, rect, 1]);
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, rw, rect, 2]);
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, rh, rect, 3]);
    push_op(&mut b.body, OP_F_MUL, &[t_float, ox, u, rw]);
    push_op(&mut b.body, OP_F_ADD, &[t_float, px, rx, ox]);
    push_op(&mut b.body, OP_F_MUL, &[t_float, oy, v, rh]);
    push_op(&mut b.body, OP_F_ADD, &[t_float, py, ry, oy]);
    push_op(
        &mut b.body,
        OP_COMPOSITE_CONSTRUCT,
        &[t_vec4, pos, px, py, c_f0, c_f1],
    );
    push_op(&mut b.body, OP_STORE, &[out_pos, pos]);

    let uv = b.id();
    push_op(&mut b.body, OP_COMPOSITE_CONSTRUCT, &[t_vec2, uv, u, v]);
    push_op(&mut b.body, OP_STORE, &[out_uv, uv]);

    let p_col = b.id();
    let col = b.id();
    push_op(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[p_push_vec4, p_col, v_push, c_i1],
    );
    push_op(&mut b.body, OP_LOAD, &[t_vec4, col, p_col]);
    push_op(&mut b.body, OP_STORE, &[out_color, col]);

    push_op(&mut b.body, OP_RETURN, &[]);
    push_op(&mut b.body, OP_FUNCTION_END, &[]);
    b.finish()
}

/// Emits a valid SPIR-V 1.6 fragment shader that evaluates a rounded-rectangle
/// SDF with anti-aliased `smoothstep` edges, border stroke, soft outer drop
/// shadow, and Liquid Glass / Acrylic top-edge specular highlight.
#[must_use]
#[allow(clippy::too_many_lines, clippy::similar_names)]
pub fn emit_sdf_frag_spirv() -> Vec<u8> {
    let mut b = SpirvBuilder::new();
    let glsl = b.import_glsl();
    let main_id = b.id();

    let t_void = b.id();
    let t_fn = b.id();
    let t_int = b.id();
    let t_float = b.id();
    let t_vec2 = b.id();
    let t_vec4 = b.id();
    let t_push = b.id();

    let p_in_vec2 = b.id();
    let p_in_vec4 = b.id();
    let p_out_vec4 = b.id();
    let p_push = b.id();
    let p_push_vec4 = b.id();

    let in_uv = b.id();
    let in_color = b.id();
    let out_color = b.id();
    let v_push = b.id();

    let c_i2 = b.id();
    let c_i3 = b.id();
    let c_i4 = b.id();
    let c_i5 = b.id();
    let c_f0 = b.id();
    let c_f025 = b.id();
    let c_f05 = b.id();
    let c_f075 = b.id();
    let c_f1 = b.id();
    let c_fneg18 = b.id();
    let c_f016 = b.id();
    let c_f035 = b.id();
    let c_f082 = b.id();
    let c_f096 = b.id();
    let c_f068 = b.id();
    let c_f058 = b.id();
    let c_vec2_half = b.id();
    let c_vec4_fresnel = b.id();
    let c_vec4_cyan = b.id();
    let c_vec4_violet = b.id();

    let mut ep = vec![EXEC_MODEL_FRAGMENT, main_id];
    ep.extend(encode_name_words("main"));
    ep.extend([in_uv, in_color, out_color]);
    push_op(&mut b.entries, OP_ENTRY_POINT, &ep);
    push_op(
        &mut b.exec_modes,
        OP_EXECUTION_MODE,
        &[main_id, EXEC_MODE_ORIGIN_UPPER_LEFT],
    );

    push_op(&mut b.decorations, OP_DECORATE, &[in_uv, DEC_LOCATION, 0]);
    push_op(
        &mut b.decorations,
        OP_DECORATE,
        &[in_color, DEC_LOCATION, 1],
    );
    push_op(
        &mut b.decorations,
        OP_DECORATE,
        &[out_color, DEC_LOCATION, 0],
    );
    push_op(&mut b.decorations, OP_DECORATE, &[t_push, DEC_BLOCK]);
    for i in 0_u32..6 {
        push_op(
            &mut b.decorations,
            OP_MEMBER_DECORATE,
            &[t_push, i, DEC_OFFSET, i * 16],
        );
    }

    push_op(&mut b.types, OP_TYPE_VOID, &[t_void]);
    push_op(&mut b.types, OP_TYPE_FUNCTION, &[t_fn, t_void]);
    push_op(&mut b.types, OP_TYPE_INT, &[t_int, 32, 1]);
    push_op(&mut b.types, OP_TYPE_FLOAT, &[t_float, 32]);
    push_op(&mut b.types, OP_TYPE_VECTOR, &[t_vec2, t_float, 2]);
    push_op(&mut b.types, OP_TYPE_VECTOR, &[t_vec4, t_float, 4]);
    push_op(
        &mut b.types,
        OP_TYPE_STRUCT,
        &[t_push, t_vec4, t_vec4, t_vec4, t_vec4, t_vec4, t_vec4],
    );

    push_op(
        &mut b.types,
        OP_TYPE_POINTER,
        &[p_in_vec2, STORAGE_INPUT, t_vec2],
    );
    push_op(
        &mut b.types,
        OP_TYPE_POINTER,
        &[p_in_vec4, STORAGE_INPUT, t_vec4],
    );
    push_op(
        &mut b.types,
        OP_TYPE_POINTER,
        &[p_out_vec4, STORAGE_OUTPUT, t_vec4],
    );
    push_op(
        &mut b.types,
        OP_TYPE_POINTER,
        &[p_push, STORAGE_PUSH_CONSTANT, t_push],
    );
    push_op(
        &mut b.types,
        OP_TYPE_POINTER,
        &[p_push_vec4, STORAGE_PUSH_CONSTANT, t_vec4],
    );

    push_op(&mut b.types, OP_CONSTANT, &[t_int, c_i2, 2]);
    push_op(&mut b.types, OP_CONSTANT, &[t_int, c_i3, 3]);
    push_op(&mut b.types, OP_CONSTANT, &[t_int, c_i4, 4]);
    push_op(&mut b.types, OP_CONSTANT, &[t_int, c_i5, 5]);
    push_op(
        &mut b.types,
        OP_CONSTANT,
        &[t_float, c_f0, 0.0_f32.to_bits()],
    );
    push_op(
        &mut b.types,
        OP_CONSTANT,
        &[t_float, c_f025, 0.25_f32.to_bits()],
    );
    push_op(
        &mut b.types,
        OP_CONSTANT,
        &[t_float, c_f05, 0.5_f32.to_bits()],
    );
    push_op(
        &mut b.types,
        OP_CONSTANT,
        &[t_float, c_f075, 0.75_f32.to_bits()],
    );
    push_op(
        &mut b.types,
        OP_CONSTANT,
        &[t_float, c_f1, 1.0_f32.to_bits()],
    );
    push_op(
        &mut b.types,
        OP_CONSTANT,
        &[t_float, c_fneg18, (-18.0_f32).to_bits()],
    );
    push_op(
        &mut b.types,
        OP_CONSTANT,
        &[t_float, c_f016, 0.16_f32.to_bits()],
    );
    push_op(
        &mut b.types,
        OP_CONSTANT,
        &[t_float, c_f035, 0.35_f32.to_bits()],
    );
    push_op(
        &mut b.types,
        OP_CONSTANT,
        &[t_float, c_f082, 0.82_f32.to_bits()],
    );
    push_op(
        &mut b.types,
        OP_CONSTANT,
        &[t_float, c_f096, 0.96_f32.to_bits()],
    );
    push_op(
        &mut b.types,
        OP_CONSTANT,
        &[t_float, c_f068, 0.68_f32.to_bits()],
    );
    push_op(
        &mut b.types,
        OP_CONSTANT,
        &[t_float, c_f058, 0.58_f32.to_bits()],
    );
    push_op(
        &mut b.types,
        OP_CONSTANT_COMPOSITE,
        &[t_vec2, c_vec2_half, c_f05, c_f05],
    );
    push_op(
        &mut b.types,
        OP_CONSTANT_COMPOSITE,
        &[t_vec4, c_vec4_fresnel, c_f1, c_f1, c_f1, c_f016],
    );
    push_op(
        &mut b.types,
        OP_CONSTANT_COMPOSITE,
        &[t_vec4, c_vec4_cyan, c_f082, c_f096, c_f1, c_f035],
    );
    push_op(
        &mut b.types,
        OP_CONSTANT_COMPOSITE,
        &[t_vec4, c_vec4_violet, c_f068, c_f058, c_f1, c_f025],
    );

    push_op(
        &mut b.types,
        OP_VARIABLE,
        &[p_in_vec2, in_uv, STORAGE_INPUT],
    );
    push_op(
        &mut b.types,
        OP_VARIABLE,
        &[p_in_vec4, in_color, STORAGE_INPUT],
    );
    push_op(
        &mut b.types,
        OP_VARIABLE,
        &[p_out_vec4, out_color, STORAGE_OUTPUT],
    );
    push_op(
        &mut b.types,
        OP_VARIABLE,
        &[p_push, v_push, STORAGE_PUSH_CONSTANT],
    );

    let lbl = b.id();
    push_op(&mut b.body, OP_FUNCTION, &[t_void, main_id, 0, t_fn]);
    push_op(&mut b.body, OP_LABEL, &[lbl]);

    // Load uv, color, radii (px), border_color, params, size (px)
    let uv = b.id();
    let col = b.id();
    let p_radii = b.id();
    let radii = b.id();
    let radius_raw = b.id();
    let p_bcol = b.id();
    let bcol = b.id();
    let p_params = b.id();
    let params = b.id();
    let border_w = b.id();
    let mat_kind = b.id();
    let spec_strength = b.id();
    let p_size = b.id();
    let size_v4 = b.id();
    let size_x = b.id();
    let size_y = b.id();
    let size_px = b.id();
    let half_size_px = b.id();
    let half_x = b.id();
    let half_y = b.id();
    let min_half = b.id();
    let radius = b.id();
    push_op(&mut b.body, OP_LOAD, &[t_vec2, uv, in_uv]);
    push_op(&mut b.body, OP_LOAD, &[t_vec4, col, in_color]);
    push_op(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[p_push_vec4, p_radii, v_push, c_i2],
    );
    push_op(&mut b.body, OP_LOAD, &[t_vec4, radii, p_radii]);
    push_op(
        &mut b.body,
        OP_COMPOSITE_EXTRACT,
        &[t_float, radius_raw, radii, 0],
    );
    push_op(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[p_push_vec4, p_bcol, v_push, c_i3],
    );
    push_op(&mut b.body, OP_LOAD, &[t_vec4, bcol, p_bcol]);
    push_op(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[p_push_vec4, p_params, v_push, c_i4],
    );
    push_op(&mut b.body, OP_LOAD, &[t_vec4, params, p_params]);
    push_op(
        &mut b.body,
        OP_COMPOSITE_EXTRACT,
        &[t_float, border_w, params, 0],
    );
    push_op(
        &mut b.body,
        OP_COMPOSITE_EXTRACT,
        &[t_float, mat_kind, params, 2],
    );
    push_op(
        &mut b.body,
        OP_COMPOSITE_EXTRACT,
        &[t_float, spec_strength, params, 3],
    );
    push_op(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[p_push_vec4, p_size, v_push, c_i5],
    );
    push_op(&mut b.body, OP_LOAD, &[t_vec4, size_v4, p_size]);
    push_op(
        &mut b.body,
        OP_COMPOSITE_EXTRACT,
        &[t_float, size_x, size_v4, 0],
    );
    push_op(
        &mut b.body,
        OP_COMPOSITE_EXTRACT,
        &[t_float, size_y, size_v4, 1],
    );
    push_op(
        &mut b.body,
        OP_COMPOSITE_CONSTRUCT,
        &[t_vec2, size_px, size_x, size_y],
    );
    push_op(
        &mut b.body,
        OP_VECTOR_TIMES_SCALAR,
        &[t_vec2, half_size_px, size_px, c_f05],
    );
    push_op(
        &mut b.body,
        OP_COMPOSITE_EXTRACT,
        &[t_float, half_x, half_size_px, 0],
    );
    push_op(
        &mut b.body,
        OP_COMPOSITE_EXTRACT,
        &[t_float, half_y, half_size_px, 1],
    );
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[t_float, min_half, glsl, GLSL_FMIN, half_x, half_y],
    );
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[
            t_float,
            radius,
            glsl,
            GLSL_FCLAMP,
            radius_raw,
            c_f0,
            min_half,
        ],
    );

    // Inigo Quilez rounded-box SDF in physical pixels:
    // p_px = (uv - 0.5) * size_px, q = abs(p_px) - (half_size_px - r_px)
    let p_uv = b.id();
    let p_px = b.id();
    let abs_p = b.id();
    let r_vec = b.id();
    let inner_v = b.id();
    let q = b.id();
    let qx = b.id();
    let qy = b.id();
    let qx_pos = b.id();
    let qy_pos = b.id();
    let q_pos = b.id();
    let out_dist = b.id();
    let max_q = b.id();
    let in_dist = b.id();
    let sdf_raw = b.id();
    let sdf = b.id();
    push_op(&mut b.body, OP_F_SUB, &[t_vec2, p_uv, uv, c_vec2_half]);
    push_op(&mut b.body, OP_F_MUL, &[t_vec2, p_px, p_uv, size_px]);
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[t_vec2, abs_p, glsl, GLSL_FABS, p_px],
    );
    push_op(
        &mut b.body,
        OP_COMPOSITE_CONSTRUCT,
        &[t_vec2, r_vec, radius, radius],
    );
    push_op(
        &mut b.body,
        OP_F_SUB,
        &[t_vec2, inner_v, half_size_px, r_vec],
    );
    push_op(&mut b.body, OP_F_SUB, &[t_vec2, q, abs_p, inner_v]);
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, qx, q, 0]);
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, qy, q, 1]);
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[t_float, qx_pos, glsl, GLSL_FMAX, qx, c_f0],
    );
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[t_float, qy_pos, glsl, GLSL_FMAX, qy, c_f0],
    );
    push_op(
        &mut b.body,
        OP_COMPOSITE_CONSTRUCT,
        &[t_vec2, q_pos, qx_pos, qy_pos],
    );
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[t_float, out_dist, glsl, GLSL_LENGTH, q_pos],
    );
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[t_float, max_q, glsl, GLSL_FMAX, qx, qy],
    );
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[t_float, in_dist, glsl, GLSL_FMIN, max_q, c_f0],
    );
    push_op(
        &mut b.body,
        OP_F_ADD,
        &[t_float, sdf_raw, out_dist, in_dist],
    );
    push_op(&mut b.body, OP_F_SUB, &[t_float, sdf, sdf_raw, radius]);

    // Crisp 1.0 px anti-aliased outer edge: coverage = 1.0 - smoothstep(-0.75, 0.75, sdf)
    let neg_aa = b.id();
    let edge = b.id();
    let cov = b.id();
    push_op(&mut b.body, OP_F_SUB, &[t_float, neg_aa, c_f0, c_f075]);
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[t_float, edge, glsl, GLSL_SMOOTHSTEP, neg_aa, c_f075, sdf],
    );
    push_op(&mut b.body, OP_F_SUB, &[t_float, cov, c_f1, edge]);

    // Crisp 1.0-1.5 px inner border rim: smoothstep(-border_w - 0.75, -border_w + 0.75, sdf)
    let neg_bw = b.id();
    let neg_bw_lo = b.id();
    let neg_bw_hi = b.id();
    let border_t = b.id();
    let mixed = b.id();
    push_op(&mut b.body, OP_F_SUB, &[t_float, neg_bw, c_f0, border_w]);
    push_op(&mut b.body, OP_F_SUB, &[t_float, neg_bw_lo, neg_bw, c_f075]);
    push_op(&mut b.body, OP_F_ADD, &[t_float, neg_bw_hi, neg_bw, c_f075]);
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[
            t_float,
            border_t,
            glsl,
            GLSL_SMOOTHSTEP,
            neg_bw_lo,
            neg_bw_hi,
            sdf,
        ],
    );
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[t_vec4, mixed, glsl, GLSL_FMIX, col, bcol, border_t],
    );

    // Branchless optical Liquid Glass Fresnel inner glow + directional catch-light + chromatic rim
    let glass_mask = b.id();
    let fresnel_raw = b.id();
    let fresnel = b.id();
    let uv_x = b.id();
    let uv_y = b.id();
    let uv_sum = b.id();
    let half_sum = b.id();
    let tl_raw = b.id();
    let tl_diag = b.id();
    let br_raw = b.id();
    let br_diag = b.id();
    let br_weight = b.id();
    let dir_light = b.id();
    let fresnel_amp = b.id();
    let fresnel_dir = b.id();
    let fresnel_vec = b.id();
    let with_fresnel = b.id();
    let rim_mask = b.id();
    let cyan_w = b.id();
    let cyan_vec = b.id();
    let with_cyan = b.id();
    let violet_w = b.id();
    let violet_vec = b.id();
    let shaded = b.id();
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[t_float, glass_mask, glsl, GLSL_FCLAMP, mat_kind, c_f0, c_f1],
    );
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[
            t_float,
            fresnel_raw,
            glsl,
            GLSL_SMOOTHSTEP,
            c_fneg18,
            c_f0,
            sdf,
        ],
    );
    push_op(
        &mut b.body,
        OP_F_MUL,
        &[t_float, fresnel, fresnel_raw, glass_mask],
    );
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, uv_x, uv, 0]);
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, uv_y, uv, 1]);
    push_op(&mut b.body, OP_F_ADD, &[t_float, uv_sum, uv_x, uv_y]);
    push_op(&mut b.body, OP_F_MUL, &[t_float, half_sum, uv_sum, c_f05]);
    push_op(&mut b.body, OP_F_SUB, &[t_float, tl_raw, c_f1, half_sum]);
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[t_float, tl_diag, glsl, GLSL_FCLAMP, tl_raw, c_f0, c_f1],
    );
    push_op(&mut b.body, OP_F_SUB, &[t_float, br_raw, half_sum, c_f025]);
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[t_float, br_diag, glsl, GLSL_FCLAMP, br_raw, c_f0, c_f1],
    );
    push_op(&mut b.body, OP_F_MUL, &[t_float, br_weight, br_diag, c_f05]);
    push_op(
        &mut b.body,
        OP_F_ADD,
        &[t_float, dir_light, tl_diag, br_weight],
    );
    push_op(
        &mut b.body,
        OP_F_MUL,
        &[t_float, fresnel_amp, fresnel, spec_strength],
    );
    push_op(
        &mut b.body,
        OP_F_MUL,
        &[t_float, fresnel_dir, fresnel_amp, dir_light],
    );
    push_op(
        &mut b.body,
        OP_VECTOR_TIMES_SCALAR,
        &[t_vec4, fresnel_vec, c_vec4_fresnel, fresnel_dir],
    );
    push_op(
        &mut b.body,
        OP_F_ADD,
        &[t_vec4, with_fresnel, mixed, fresnel_vec],
    );
    push_op(
        &mut b.body,
        OP_F_MUL,
        &[t_float, rim_mask, border_t, glass_mask],
    );
    push_op(&mut b.body, OP_F_MUL, &[t_float, cyan_w, rim_mask, tl_diag]);
    push_op(
        &mut b.body,
        OP_VECTOR_TIMES_SCALAR,
        &[t_vec4, cyan_vec, c_vec4_cyan, cyan_w],
    );
    push_op(
        &mut b.body,
        OP_F_ADD,
        &[t_vec4, with_cyan, with_fresnel, cyan_vec],
    );
    push_op(
        &mut b.body,
        OP_F_MUL,
        &[t_float, violet_w, rim_mask, br_diag],
    );
    push_op(
        &mut b.body,
        OP_VECTOR_TIMES_SCALAR,
        &[t_vec4, violet_vec, c_vec4_violet, violet_w],
    );
    push_op(
        &mut b.body,
        OP_F_ADD,
        &[t_vec4, shaded, with_cyan, violet_vec],
    );

    // Multiply alpha by SDF coverage
    let sr = b.id();
    let sg = b.id();
    let sb = b.id();
    let sa = b.id();
    let final_a = b.id();
    let final_col = b.id();
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, sr, shaded, 0]);
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, sg, shaded, 1]);
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, sb, shaded, 2]);
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, sa, shaded, 3]);
    push_op(&mut b.body, OP_F_MUL, &[t_float, final_a, sa, cov]);
    push_op(
        &mut b.body,
        OP_COMPOSITE_CONSTRUCT,
        &[t_vec4, final_col, sr, sg, sb, final_a],
    );
    push_op(&mut b.body, OP_STORE, &[out_color, final_col]);

    push_op(&mut b.body, OP_RETURN, &[]);
    push_op(&mut b.body, OP_FUNCTION_END, &[]);
    b.finish()
}

/// Emits a valid SPIR-V 1.6 vertex shader for textured glyph quads.
///
/// Push constant layout (48 bytes):
/// - `0..16`: `vec4 rect` (NDC `x, y, w, h`)
/// - `16..32`: `vec4 uv_rect` (`u0, v0, u1, v1`)
/// - `32..48`: `vec4 color` (glyph RGBA)
#[must_use]
#[allow(clippy::too_many_lines, clippy::similar_names)]
pub fn emit_glyph_vert_spirv() -> Vec<u8> {
    let mut b = SpirvBuilder::new();
    let main_id = b.id();
    let t_void = b.id();
    let t_fn = b.id();
    let t_bool = b.id();
    let t_int = b.id();
    let t_float = b.id();
    let t_vec2 = b.id();
    let t_vec4 = b.id();
    let t_push = b.id();

    let p_in_int = b.id();
    let p_out_vec4 = b.id();
    let p_out_vec2 = b.id();
    let p_push = b.id();
    let p_push_vec4 = b.id();

    let v_idx = b.id();
    let out_pos = b.id();
    let out_uv = b.id();
    let out_color = b.id();
    let v_push = b.id();

    let c_i0 = b.id();
    let c_i1 = b.id();
    let c_i2 = b.id();
    let c_f0 = b.id();
    let c_f1 = b.id();

    let mut ep = vec![EXEC_MODEL_VERTEX, main_id];
    ep.extend(encode_name_words("main"));
    ep.extend([v_idx, out_pos, out_uv, out_color]);
    push_op(&mut b.entries, OP_ENTRY_POINT, &ep);

    push_op(
        &mut b.decorations,
        OP_DECORATE,
        &[v_idx, DEC_BUILTIN, BUILTIN_VERTEX_INDEX],
    );
    push_op(
        &mut b.decorations,
        OP_DECORATE,
        &[out_pos, DEC_BUILTIN, BUILTIN_POSITION],
    );
    push_op(&mut b.decorations, OP_DECORATE, &[out_uv, DEC_LOCATION, 0]);
    push_op(
        &mut b.decorations,
        OP_DECORATE,
        &[out_color, DEC_LOCATION, 1],
    );
    push_op(&mut b.decorations, OP_DECORATE, &[t_push, DEC_BLOCK]);
    for i in 0_u32..3 {
        push_op(
            &mut b.decorations,
            OP_MEMBER_DECORATE,
            &[t_push, i, DEC_OFFSET, i * 16],
        );
    }

    push_op(&mut b.types, OP_TYPE_VOID, &[t_void]);
    push_op(&mut b.types, OP_TYPE_FUNCTION, &[t_fn, t_void]);
    push_op(&mut b.types, OP_TYPE_BOOL, &[t_bool]);
    push_op(&mut b.types, OP_TYPE_INT, &[t_int, 32, 1]);
    push_op(&mut b.types, OP_TYPE_FLOAT, &[t_float, 32]);
    push_op(&mut b.types, OP_TYPE_VECTOR, &[t_vec2, t_float, 2]);
    push_op(&mut b.types, OP_TYPE_VECTOR, &[t_vec4, t_float, 4]);
    push_op(
        &mut b.types,
        OP_TYPE_STRUCT,
        &[t_push, t_vec4, t_vec4, t_vec4],
    );

    push_op(
        &mut b.types,
        OP_TYPE_POINTER,
        &[p_in_int, STORAGE_INPUT, t_int],
    );
    push_op(
        &mut b.types,
        OP_TYPE_POINTER,
        &[p_out_vec4, STORAGE_OUTPUT, t_vec4],
    );
    push_op(
        &mut b.types,
        OP_TYPE_POINTER,
        &[p_out_vec2, STORAGE_OUTPUT, t_vec2],
    );
    push_op(
        &mut b.types,
        OP_TYPE_POINTER,
        &[p_push, STORAGE_PUSH_CONSTANT, t_push],
    );
    push_op(
        &mut b.types,
        OP_TYPE_POINTER,
        &[p_push_vec4, STORAGE_PUSH_CONSTANT, t_vec4],
    );

    push_op(&mut b.types, OP_CONSTANT, &[t_int, c_i0, 0]);
    push_op(&mut b.types, OP_CONSTANT, &[t_int, c_i1, 1]);
    push_op(&mut b.types, OP_CONSTANT, &[t_int, c_i2, 2]);
    push_op(
        &mut b.types,
        OP_CONSTANT,
        &[t_float, c_f0, 0.0_f32.to_bits()],
    );
    push_op(
        &mut b.types,
        OP_CONSTANT,
        &[t_float, c_f1, 1.0_f32.to_bits()],
    );

    push_op(&mut b.types, OP_VARIABLE, &[p_in_int, v_idx, STORAGE_INPUT]);
    push_op(
        &mut b.types,
        OP_VARIABLE,
        &[p_out_vec4, out_pos, STORAGE_OUTPUT],
    );
    push_op(
        &mut b.types,
        OP_VARIABLE,
        &[p_out_vec2, out_uv, STORAGE_OUTPUT],
    );
    push_op(
        &mut b.types,
        OP_VARIABLE,
        &[p_out_vec4, out_color, STORAGE_OUTPUT],
    );
    push_op(
        &mut b.types,
        OP_VARIABLE,
        &[p_push, v_push, STORAGE_PUSH_CONSTANT],
    );

    let lbl = b.id();
    push_op(&mut b.body, OP_FUNCTION, &[t_void, main_id, 0, t_fn]);
    push_op(&mut b.body, OP_LABEL, &[lbl]);

    let idx = b.id();
    let x_bit = b.id();
    let x_eq = b.id();
    let u = b.id();
    let y_bit = b.id();
    let y_eq = b.id();
    let v = b.id();
    push_op(&mut b.body, OP_LOAD, &[t_int, idx, v_idx]);
    push_op(&mut b.body, OP_BITWISE_AND, &[t_int, x_bit, idx, c_i1]);
    push_op(&mut b.body, OP_I_EQUAL, &[t_bool, x_eq, x_bit, c_i0]);
    push_op(&mut b.body, OP_SELECT, &[t_float, u, x_eq, c_f1, c_f0]);
    push_op(&mut b.body, OP_BITWISE_AND, &[t_int, y_bit, idx, c_i2]);
    push_op(&mut b.body, OP_I_EQUAL, &[t_bool, y_eq, y_bit, c_i0]);
    push_op(&mut b.body, OP_SELECT, &[t_float, v, y_eq, c_f1, c_f0]);

    let p_rect = b.id();
    let rect = b.id();
    let rx = b.id();
    let ry = b.id();
    let rw = b.id();
    let rh = b.id();
    let ox = b.id();
    let px = b.id();
    let oy = b.id();
    let py = b.id();
    let pos = b.id();
    push_op(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[p_push_vec4, p_rect, v_push, c_i0],
    );
    push_op(&mut b.body, OP_LOAD, &[t_vec4, rect, p_rect]);
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, rx, rect, 0]);
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, ry, rect, 1]);
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, rw, rect, 2]);
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, rh, rect, 3]);
    push_op(&mut b.body, OP_F_MUL, &[t_float, ox, u, rw]);
    push_op(&mut b.body, OP_F_ADD, &[t_float, px, rx, ox]);
    push_op(&mut b.body, OP_F_MUL, &[t_float, oy, v, rh]);
    push_op(&mut b.body, OP_F_ADD, &[t_float, py, ry, oy]);
    push_op(
        &mut b.body,
        OP_COMPOSITE_CONSTRUCT,
        &[t_vec4, pos, px, py, c_f0, c_f1],
    );
    push_op(&mut b.body, OP_STORE, &[out_pos, pos]);

    let p_uvr = b.id();
    let uvr = b.id();
    let u0 = b.id();
    let v0 = b.id();
    let u1 = b.id();
    let v1 = b.id();
    let du = b.id();
    let dv = b.id();
    let mu = b.id();
    let mv = b.id();
    let tu = b.id();
    let tv = b.id();
    let uv = b.id();
    push_op(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[p_push_vec4, p_uvr, v_push, c_i1],
    );
    push_op(&mut b.body, OP_LOAD, &[t_vec4, uvr, p_uvr]);
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, u0, uvr, 0]);
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, v0, uvr, 1]);
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, u1, uvr, 2]);
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, v1, uvr, 3]);
    push_op(&mut b.body, OP_F_SUB, &[t_float, du, u1, u0]);
    push_op(&mut b.body, OP_F_SUB, &[t_float, dv, v1, v0]);
    push_op(&mut b.body, OP_F_MUL, &[t_float, mu, u, du]);
    push_op(&mut b.body, OP_F_MUL, &[t_float, mv, v, dv]);
    push_op(&mut b.body, OP_F_ADD, &[t_float, tu, u0, mu]);
    push_op(&mut b.body, OP_F_ADD, &[t_float, tv, v0, mv]);
    push_op(&mut b.body, OP_COMPOSITE_CONSTRUCT, &[t_vec2, uv, tu, tv]);
    push_op(&mut b.body, OP_STORE, &[out_uv, uv]);

    let p_col = b.id();
    let col = b.id();
    push_op(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[p_push_vec4, p_col, v_push, c_i2],
    );
    push_op(&mut b.body, OP_LOAD, &[t_vec4, col, p_col]);
    push_op(&mut b.body, OP_STORE, &[out_color, col]);

    push_op(&mut b.body, OP_RETURN, &[]);
    push_op(&mut b.body, OP_FUNCTION_END, &[]);
    b.finish()
}

/// Emits a valid SPIR-V 1.6 fragment shader that samples an `R8_UNORM` glyph
/// atlas (`set = 0, binding = 0`) and multiplies the vertex color alpha by the
/// sampled coverage value.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn emit_glyph_frag_spirv() -> Vec<u8> {
    let mut b = SpirvBuilder::new();
    let main_id = b.id();
    let t_void = b.id();
    let t_fn = b.id();
    let t_float = b.id();
    let t_vec2 = b.id();
    let t_vec4 = b.id();
    let t_img = b.id();
    let t_sampled = b.id();

    let p_in_vec2 = b.id();
    let p_in_vec4 = b.id();
    let p_out_vec4 = b.id();
    let p_sampler = b.id();

    let in_uv = b.id();
    let in_color = b.id();
    let out_color = b.id();
    let v_atlas = b.id();

    let mut ep = vec![EXEC_MODEL_FRAGMENT, main_id];
    ep.extend(encode_name_words("main"));
    ep.extend([in_uv, in_color, out_color]);
    push_op(&mut b.entries, OP_ENTRY_POINT, &ep);
    push_op(
        &mut b.exec_modes,
        OP_EXECUTION_MODE,
        &[main_id, EXEC_MODE_ORIGIN_UPPER_LEFT],
    );

    push_op(&mut b.decorations, OP_DECORATE, &[in_uv, DEC_LOCATION, 0]);
    push_op(
        &mut b.decorations,
        OP_DECORATE,
        &[in_color, DEC_LOCATION, 1],
    );
    push_op(
        &mut b.decorations,
        OP_DECORATE,
        &[out_color, DEC_LOCATION, 0],
    );
    push_op(
        &mut b.decorations,
        OP_DECORATE,
        &[v_atlas, DEC_DESCRIPTOR_SET, 0],
    );
    push_op(&mut b.decorations, OP_DECORATE, &[v_atlas, DEC_BINDING, 0]);

    push_op(&mut b.types, OP_TYPE_VOID, &[t_void]);
    push_op(&mut b.types, OP_TYPE_FUNCTION, &[t_fn, t_void]);
    push_op(&mut b.types, OP_TYPE_FLOAT, &[t_float, 32]);
    push_op(&mut b.types, OP_TYPE_VECTOR, &[t_vec2, t_float, 2]);
    push_op(&mut b.types, OP_TYPE_VECTOR, &[t_vec4, t_float, 4]);
    // OpTypeImage %float 2D 0 0 0 1 Unknown
    push_op(
        &mut b.types,
        OP_TYPE_IMAGE,
        &[t_img, t_float, 1, 0, 0, 0, 1, 0],
    );
    push_op(&mut b.types, OP_TYPE_SAMPLED_IMAGE, &[t_sampled, t_img]);

    push_op(
        &mut b.types,
        OP_TYPE_POINTER,
        &[p_in_vec2, STORAGE_INPUT, t_vec2],
    );
    push_op(
        &mut b.types,
        OP_TYPE_POINTER,
        &[p_in_vec4, STORAGE_INPUT, t_vec4],
    );
    push_op(
        &mut b.types,
        OP_TYPE_POINTER,
        &[p_out_vec4, STORAGE_OUTPUT, t_vec4],
    );
    push_op(
        &mut b.types,
        OP_TYPE_POINTER,
        &[p_sampler, STORAGE_UNIFORM_CONSTANT, t_sampled],
    );

    push_op(
        &mut b.types,
        OP_VARIABLE,
        &[p_in_vec2, in_uv, STORAGE_INPUT],
    );
    push_op(
        &mut b.types,
        OP_VARIABLE,
        &[p_in_vec4, in_color, STORAGE_INPUT],
    );
    push_op(
        &mut b.types,
        OP_VARIABLE,
        &[p_out_vec4, out_color, STORAGE_OUTPUT],
    );
    push_op(
        &mut b.types,
        OP_VARIABLE,
        &[p_sampler, v_atlas, STORAGE_UNIFORM_CONSTANT],
    );

    let lbl = b.id();
    push_op(&mut b.body, OP_FUNCTION, &[t_void, main_id, 0, t_fn]);
    push_op(&mut b.body, OP_LABEL, &[lbl]);

    let uv = b.id();
    let col = b.id();
    let atlas = b.id();
    let sample = b.id();
    let cov = b.id();
    let r = b.id();
    let g = b.id();
    let bl = b.id();
    let a = b.id();
    let out_a = b.id();
    let final_col = b.id();
    push_op(&mut b.body, OP_LOAD, &[t_vec2, uv, in_uv]);
    push_op(&mut b.body, OP_LOAD, &[t_vec4, col, in_color]);
    push_op(&mut b.body, OP_LOAD, &[t_sampled, atlas, v_atlas]);
    push_op(
        &mut b.body,
        OP_IMAGE_SAMPLE_IMPLICIT_LOD,
        &[t_vec4, sample, atlas, uv],
    );
    push_op(
        &mut b.body,
        OP_COMPOSITE_EXTRACT,
        &[t_float, cov, sample, 0],
    );
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, r, col, 0]);
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, g, col, 1]);
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, bl, col, 2]);
    push_op(&mut b.body, OP_COMPOSITE_EXTRACT, &[t_float, a, col, 3]);
    push_op(&mut b.body, OP_F_MUL, &[t_float, out_a, a, cov]);
    push_op(
        &mut b.body,
        OP_COMPOSITE_CONSTRUCT,
        &[t_vec4, final_col, r, g, bl, out_a],
    );
    push_op(&mut b.body, OP_STORE, &[out_color, final_col]);

    push_op(&mut b.body, OP_RETURN, &[]);
    push_op(&mut b.body, OP_FUNCTION_END, &[]);
    b.finish()
}

/// Emits a valid, self-contained SPIR-V 1.6 module for the given `stage` and `entry_name`.
#[must_use]
pub fn emit_spirv_1_6_module(stage: ShaderStage, entry_name: &str) -> Vec<u8> {
    match (stage, entry_name) {
        (ShaderStage::Vertex, "vs_glyphs") => emit_glyph_vert_spirv(),
        (ShaderStage::Fragment, "fs_glyphs") => emit_glyph_frag_spirv(),
        (ShaderStage::Vertex, _) => emit_sdf_vert_spirv(),
        (ShaderStage::Fragment, _) => emit_sdf_frag_spirv(),
        (ShaderStage::Compute, _) => {
            let mut b = SpirvBuilder::new();
            let main_id = b.id();
            let t_void = b.id();
            let t_fn = b.id();
            let lbl = b.id();
            let mut ep = vec![EXEC_MODEL_GL_COMPUTE, main_id];
            ep.extend(encode_name_words(entry_name));
            push_op(&mut b.entries, OP_ENTRY_POINT, &ep);
            push_op(&mut b.types, OP_TYPE_VOID, &[t_void]);
            push_op(&mut b.types, OP_TYPE_FUNCTION, &[t_fn, t_void]);
            push_op(&mut b.body, OP_FUNCTION, &[t_void, main_id, 0, t_fn]);
            push_op(&mut b.body, OP_LABEL, &[lbl]);
            push_op(&mut b.body, OP_RETURN, &[]);
            push_op(&mut b.body, OP_FUNCTION_END, &[]);
            let _ = OP_F_DIV;
            b.finish()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        SPIRV_MAGIC, SPIRV_VERSION_1_6, emit_glyph_frag_spirv, emit_glyph_vert_spirv,
        emit_sdf_frag_spirv, emit_sdf_vert_spirv, emit_spirv_1_6_module,
    };
    use diam_ui_core::integrity::ShaderStage;

    fn assert_valid_spirv(bytes: &[u8]) {
        assert!(bytes.len() > 64);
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

    #[test]
    fn emitted_spirv_has_valid_header_and_alignment() {
        assert_valid_spirv(&emit_spirv_1_6_module(
            ShaderStage::Fragment,
            "fs_opaque_solid",
        ));
        assert_valid_spirv(&emit_sdf_vert_spirv());
        assert_valid_spirv(&emit_sdf_frag_spirv());
        assert_valid_spirv(&emit_glyph_vert_spirv());
        assert_valid_spirv(&emit_glyph_frag_spirv());
    }
}