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
const OP_IMAGE: u16 = 100;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_F_ADD: u16 = 129;
const OP_F_SUB: u16 = 131;
const OP_F_MUL: u16 = 133;
const OP_F_DIV: u16 = 136;
const OP_VECTOR_TIMES_SCALAR: u16 = 142;
const OP_DOT: u16 = 148;
const OP_SELECT: u16 = 169;
const OP_I_EQUAL: u16 = 171;
const OP_BITWISE_AND: u16 = 199;
const OP_EXT_INST: u16 = 12;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;

const CAP_SHADER: u32 = 1;
const CAP_IMAGE_QUERY: u32 = 50;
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
const BUILTIN_FRAG_COORD: u32 = 15;
const BUILTIN_VERTEX_INDEX: u32 = 42;

const STORAGE_INPUT: u32 = 1;
const STORAGE_OUTPUT: u32 = 3;
const STORAGE_UNIFORM_CONSTANT: u32 = 0;
const STORAGE_PUSH_CONSTANT: u32 = 9;

// GLSL.std.450 extended instruction numbers.
const GLSL_FABS: u32 = 4;
const GLSL_FRACT: u32 = 10;
const GLSL_SIN: u32 = 13;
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

    fn const_int(&mut self, t_int: u32, val: u32) -> u32 {
        let id = self.id();
        push_op(&mut self.types, OP_CONSTANT, &[t_int, id, val]);
        id
    }

    fn const_f32(&mut self, t_float: u32, val: f32) -> u32 {
        let id = self.id();
        push_op(&mut self.types, OP_CONSTANT, &[t_float, id, val.to_bits()]);
        id
    }

    fn const_composite(&mut self, ty: u32, components: &[u32]) -> u32 {
        let id = self.id();
        let mut ops = Vec::with_capacity(components.len().saturating_add(2));
        ops.push(ty);
        ops.push(id);
        ops.extend_from_slice(components);
        push_op(&mut self.types, OP_CONSTANT_COMPOSITE, &ops);
        id
    }

    fn op1(&mut self, opcode: u16, res_ty: u32, a: u32) -> u32 {
        let id = self.id();
        push_op(&mut self.body, opcode, &[res_ty, id, a]);
        id
    }

    fn op2(&mut self, opcode: u16, res_ty: u32, a: u32, b: u32) -> u32 {
        let id = self.id();
        push_op(&mut self.body, opcode, &[res_ty, id, a, b]);
        id
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_backdrop_clamped(
        &mut self,
        glsl: u32,
        t_vec2: u32,
        t_vec4: u32,
        sampler: u32,
        uv: u32,
        uv_min: u32,
        uv_max: u32,
    ) -> u32 {
        let clamped_uv = self.ext3(glsl, GLSL_FCLAMP, t_vec2, uv, uv_min, uv_max);
        self.op2(OP_IMAGE_SAMPLE_IMPLICIT_LOD, t_vec4, sampler, clamped_uv)
    }

    fn ext1(&mut self, glsl: u32, inst: u32, res_ty: u32, a: u32) -> u32 {
        let id = self.id();
        push_op(&mut self.body, OP_EXT_INST, &[res_ty, id, glsl, inst, a]);
        id
    }

    fn ext2(&mut self, glsl: u32, inst: u32, res_ty: u32, a: u32, b: u32) -> u32 {
        let id = self.id();
        push_op(&mut self.body, OP_EXT_INST, &[res_ty, id, glsl, inst, a, b]);
        id
    }

    fn ext3(&mut self, glsl: u32, inst: u32, res_ty: u32, a: u32, b: u32, c: u32) -> u32 {
        let id = self.id();
        push_op(
            &mut self.body,
            OP_EXT_INST,
            &[res_ty, id, glsl, inst, a, b, c],
        );
        id
    }

    fn extract(&mut self, res_ty: u32, composite: u32, idx: u32) -> u32 {
        let id = self.id();
        push_op(
            &mut self.body,
            OP_COMPOSITE_EXTRACT,
            &[res_ty, id, composite, idx],
        );
        id
    }

    fn construct(&mut self, res_ty: u32, components: &[u32]) -> u32 {
        let id = self.id();
        let mut ops = Vec::with_capacity(components.len().saturating_add(2));
        ops.push(res_ty);
        ops.push(id);
        ops.extend_from_slice(components);
        push_op(&mut self.body, OP_COMPOSITE_CONSTRUCT, &ops);
        id
    }

    fn splat3(&mut self, t_vec3: u32, v: u32) -> u32 {
        self.construct(t_vec3, &[v, v, v])
    }

    fn splat4(&mut self, t_vec4: u32, v: u32) -> u32 {
        self.construct(t_vec4, &[v, v, v, v])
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
/// SDF with anti-aliased `smoothstep` edges, border stroke, and branchless
/// material shading for all four surface presets:
/// - `0`: Accent Solid (opaque/standard fill + border)
/// - `1`: 4-Layer Optical Liquid Glass (ambient elevation shadow, edge-curved
///   lens refraction with 5-tap softened sampling and chromatic R/G/B dispersion
///   from `set = 0, binding = 0`, internal absorption + caustic sheen, and a
///   1.25 px beveled Fresnel specular rim modulated by `border_rgba.a`)
/// - `2`: 4-Layer Frosted Acrylic (ambient elevation drop shadow, luminosity &
///   exclusion tint base, deterministic `gl_FragCoord.xy` micro-grain noise, and
///   1.0 px top-lit hairline border)
/// - `3`: Mica Surface (subtle vertical elevation sheen + soft border lift)
#[must_use]
#[allow(clippy::too_many_lines, clippy::similar_names)]
pub fn emit_sdf_frag_spirv() -> Vec<u8> {
    let mut b = SpirvBuilder::new();
    push_op(&mut b.caps, OP_CAPABILITY, &[CAP_IMAGE_QUERY]);
    let glsl = b.import_glsl();
    let main_id = b.id();

    let t_void = b.id();
    let t_fn = b.id();
    let t_int = b.id();
    let t_ivec2 = b.id();
    let t_float = b.id();
    let t_vec2 = b.id();
    let t_vec3 = b.id();
    let t_vec4 = b.id();
    let t_img = b.id();
    let t_sampled = b.id();
    let t_push = b.id();

    let p_in_vec2 = b.id();
    let p_in_vec4 = b.id();
    let p_out_vec4 = b.id();
    let p_sampler = b.id();
    let p_push = b.id();
    let p_push_vec4 = b.id();

    let in_frag_coord = b.id();
    let in_uv = b.id();
    let in_color = b.id();
    let out_color = b.id();
    let v_backdrop = b.id();
    let v_push = b.id();

    let mut ep = vec![EXEC_MODEL_FRAGMENT, main_id];
    ep.extend(encode_name_words("main"));
    ep.extend([
        in_frag_coord,
        in_uv,
        in_color,
        out_color,
        v_push,
        v_backdrop,
    ]);
    push_op(&mut b.entries, OP_ENTRY_POINT, &ep);
    push_op(
        &mut b.exec_modes,
        OP_EXECUTION_MODE,
        &[main_id, EXEC_MODE_ORIGIN_UPPER_LEFT],
    );

    push_op(
        &mut b.decorations,
        OP_DECORATE,
        &[in_frag_coord, DEC_BUILTIN, BUILTIN_FRAG_COORD],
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
        &[v_backdrop, DEC_DESCRIPTOR_SET, 0],
    );
    push_op(
        &mut b.decorations,
        OP_DECORATE,
        &[v_backdrop, DEC_BINDING, 0],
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
    push_op(&mut b.types, OP_TYPE_VECTOR, &[t_ivec2, t_int, 2]);
    push_op(&mut b.types, OP_TYPE_FLOAT, &[t_float, 32]);
    push_op(&mut b.types, OP_TYPE_VECTOR, &[t_vec2, t_float, 2]);
    push_op(&mut b.types, OP_TYPE_VECTOR, &[t_vec3, t_float, 3]);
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
        &[p_sampler, STORAGE_UNIFORM_CONSTANT, t_sampled],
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

    let c_i0 = b.const_int(t_int, 0);
    let c_i2 = b.const_int(t_int, 2);
    let c_i3 = b.const_int(t_int, 3);
    let c_i4 = b.const_int(t_int, 4);
    let c_i5 = b.const_int(t_int, 5);

    let c_f0 = b.const_f32(t_float, 0.0);
    let c_f00001 = b.const_f32(t_float, 0.0001);
    let c_f0002 = b.const_f32(t_float, 0.002);
    let c_f0003 = b.const_f32(t_float, 0.003);
    let c_f001 = b.const_f32(t_float, 0.01);
    let c_f0015 = b.const_f32(t_float, 0.015);
    let c_f002 = b.const_f32(t_float, 0.02);
    let c_f0022 = b.const_f32(t_float, 0.022);
    let c_f0025 = b.const_f32(t_float, 0.025);
    let c_f003 = b.const_f32(t_float, 0.03);
    let c_f0035 = b.const_f32(t_float, 0.035);
    let c_f004 = b.const_f32(t_float, 0.04);
    let c_f0045 = b.const_f32(t_float, 0.045);
    let c_f005 = b.const_f32(t_float, 0.05);
    let c_f006 = b.const_f32(t_float, 0.06);
    let c_f0065 = b.const_f32(t_float, 0.065);
    let c_f010 = b.const_f32(t_float, 0.10);
    let c_f012 = b.const_f32(t_float, 0.12);
    let c_f015 = b.const_f32(t_float, 0.15);
    let c_f016 = b.const_f32(t_float, 0.16);
    let c_f018 = b.const_f32(t_float, 0.18);
    let c_f023 = b.const_f32(t_float, 0.23);
    let c_f024 = b.const_f32(t_float, 0.24);
    let c_f025 = b.const_f32(t_float, 0.25);
    let c_f028 = b.const_f32(t_float, 0.28);
    let c_f032 = b.const_f32(t_float, 0.32);
    let c_f034 = b.const_f32(t_float, 0.34);
    let c_f035 = b.const_f32(t_float, 0.35);
    let c_f036 = b.const_f32(t_float, 0.36);
    let c_f045 = b.const_f32(t_float, 0.45);
    let c_f048 = b.const_f32(t_float, 0.48);
    let c_f05 = b.const_f32(t_float, 0.5);
    let c_f054 = b.const_f32(t_float, 0.54);
    let c_f055 = b.const_f32(t_float, 0.55);
    let c_f056 = b.const_f32(t_float, 0.56);
    let c_f060 = b.const_f32(t_float, 0.60);
    let c_f065 = b.const_f32(t_float, 0.65);
    let c_f072 = b.const_f32(t_float, 0.72);
    let c_f075 = b.const_f32(t_float, 0.75);
    let c_f076 = b.const_f32(t_float, 0.76);
    let c_f086 = b.const_f32(t_float, 0.86);
    let c_f088 = b.const_f32(t_float, 0.88);
    let c_f092 = b.const_f32(t_float, 0.92);
    let c_f094 = b.const_f32(t_float, 0.94);
    let c_f095 = b.const_f32(t_float, 0.95);
    let c_f097 = b.const_f32(t_float, 0.97);
    let c_f0998 = b.const_f32(t_float, 0.998);
    let c_f1 = b.const_f32(t_float, 1.0);
    let c_f108 = b.const_f32(t_float, 1.08);
    let c_f116 = b.const_f32(t_float, 1.16);
    let c_f14 = b.const_f32(t_float, 1.4);
    let c_f2 = b.const_f32(t_float, 2.0);
    let c_f3 = b.const_f32(t_float, 3.0);
    let c_f35 = b.const_f32(t_float, 3.5);
    let c_f10 = b.const_f32(t_float, 10.0);
    let c_f12 = b.const_f32(t_float, 12.0);
    let c_fneg008 = b.const_f32(t_float, -0.08);
    let c_fneg05 = b.const_f32(t_float, -0.5);
    let c_fneg1 = b.const_f32(t_float, -1.0);
    let c_fneg15 = b.const_f32(t_float, -1.5);
    let c_fneg20 = b.const_f32(t_float, -20.0);
    let c_f12_9898 = b.const_f32(t_float, 12.9898);
    let c_f78_233 = b.const_f32(t_float, 78.233);
    // 43758.5453 rounded to IEEE-754 f32
    let c_f43758_547 = b.const_f32(t_float, 43_758.547_f32);

    let c_vec2_half = b.const_composite(t_vec2, &[c_f05, c_f05]);
    let c_vec2_two = b.const_composite(t_vec2, &[c_f2, c_f2]);
    let c_vec2_blur = b.const_composite(t_vec2, &[c_f35, c_f35]);
    let c_vec2_uv_min = b.const_composite(t_vec2, &[c_f0002, c_f0002]);
    let c_vec2_uv_max = b.const_composite(t_vec2, &[c_f0998, c_f0998]);
    let c_vec2_noise = b.const_composite(t_vec2, &[c_f12_9898, c_f78_233]);
    let c_vec3_zero = b.const_composite(t_vec3, &[c_f0, c_f0, c_f0]);
    let c_vec3_one = b.const_composite(t_vec3, &[c_f1, c_f1, c_f1]);
    let c_vec3_shadow = b.const_composite(t_vec3, &[c_f001, c_f0015, c_f003]);
    let c_vec3_lum_bias = b.const_composite(t_vec3, &[c_f0025, c_f0025, c_f0025]);
    let c_vec3_excl_bias = b.const_composite(t_vec3, &[c_f0015, c_f0015, c_f0015]);
    let c_vec3_glass_ul_bias = b.const_composite(t_vec3, &[c_f002, c_f0035, c_f0065]);
    let c_vec3_glass_br_bias = b.const_composite(t_vec3, &[c_f016, c_f023, c_f034]);
    let c_vec3_caustic = b.const_composite(t_vec3, &[c_f076, c_f088, c_f1]);
    let c_vec3_rim_base = b.const_composite(t_vec3, &[c_f092, c_f097, c_f1]);
    let c_vec3_prism = b.const_composite(t_vec3, &[c_fneg008, c_f001, c_f010]);
    let c_vec3_corner_lift = b.const_composite(t_vec3, &[c_f002, c_f005, c_f010]);
    let c_vec4_mica = b.const_composite(t_vec4, &[c_f095, c_f097, c_f1, c_f0]);

    push_op(
        &mut b.types,
        OP_VARIABLE,
        &[p_in_vec4, in_frag_coord, STORAGE_INPUT],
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
        &[p_sampler, v_backdrop, STORAGE_UNIFORM_CONSTANT],
    );
    push_op(
        &mut b.types,
        OP_VARIABLE,
        &[p_push, v_push, STORAGE_PUSH_CONSTANT],
    );

    let lbl = b.id();
    push_op(&mut b.body, OP_FUNCTION, &[t_void, main_id, 0, t_fn]);
    push_op(&mut b.body, OP_LABEL, &[lbl]);

    // Load frag_coord, uv, color, radii (px), border_color, params, size (px), ior
    let frag_coord = b.id();
    let uv = b.id();
    let col = b.id();
    let p_radii = b.id();
    let radii = b.id();
    let p_bcol = b.id();
    let bcol = b.id();
    let p_params = b.id();
    let params = b.id();
    let p_size = b.id();
    let size_v4 = b.id();
    push_op(&mut b.body, OP_LOAD, &[t_vec4, frag_coord, in_frag_coord]);
    push_op(&mut b.body, OP_LOAD, &[t_vec2, uv, in_uv]);
    push_op(&mut b.body, OP_LOAD, &[t_vec4, col, in_color]);
    push_op(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[p_push_vec4, p_radii, v_push, c_i2],
    );
    push_op(&mut b.body, OP_LOAD, &[t_vec4, radii, p_radii]);
    let radius_raw = b.extract(t_float, radii, 0);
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
    let border_w = b.extract(t_float, params, 0);
    let shadow_blur_raw = b.extract(t_float, params, 1);
    let mat_kind = b.extract(t_float, params, 2);
    let spec_strength = b.extract(t_float, params, 3);
    push_op(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[p_push_vec4, p_size, v_push, c_i5],
    );
    push_op(&mut b.body, OP_LOAD, &[t_vec4, size_v4, p_size]);
    let size_x = b.extract(t_float, size_v4, 0);
    let size_y = b.extract(t_float, size_v4, 1);
    let ior = b.extract(t_float, size_v4, 3);
    let size_px = b.construct(t_vec2, &[size_x, size_y]);
    let half_size_px = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec2, size_px, c_f05);
    let half_x = b.extract(t_float, half_size_px, 0);
    let half_y = b.extract(t_float, half_size_px, 1);
    let min_half_raw = b.ext2(glsl, GLSL_FMIN, t_float, half_x, half_y);
    let max_shadow_pad = b.op2(OP_F_MUL, t_float, min_half_raw, c_f05);
    let shadow_pad = b.ext3(
        glsl,
        GLSL_FCLAMP,
        t_float,
        shadow_blur_raw,
        c_f0,
        max_shadow_pad,
    );
    let shadow_pad_v2 = b.construct(t_vec2, &[shadow_pad, shadow_pad]);
    let box_half = b.op2(OP_F_SUB, t_vec2, half_size_px, shadow_pad_v2);
    let box_half_x = b.extract(t_float, box_half, 0);
    let box_half_y = b.extract(t_float, box_half, 1);
    let min_half = b.ext2(glsl, GLSL_FMIN, t_float, box_half_x, box_half_y);
    let radius = b.ext3(glsl, GLSL_FCLAMP, t_float, radius_raw, c_f0, min_half);

    // Physical-pixel rounded-box SDF:
    // p_px = (uv - 0.5) * size_px, q = abs(p_px) - (box_half - r_px)
    let p_uv = b.op2(OP_F_SUB, t_vec2, uv, c_vec2_half);
    let p_px = b.op2(OP_F_MUL, t_vec2, p_uv, size_px);
    let abs_p = b.ext1(glsl, GLSL_FABS, t_vec2, p_px);
    let r_vec = b.construct(t_vec2, &[radius, radius]);
    let inner_v = b.op2(OP_F_SUB, t_vec2, box_half, r_vec);
    let q = b.op2(OP_F_SUB, t_vec2, abs_p, inner_v);
    let qx = b.extract(t_float, q, 0);
    let qy = b.extract(t_float, q, 1);
    let qx_pos = b.ext2(glsl, GLSL_FMAX, t_float, qx, c_f0);
    let qy_pos = b.ext2(glsl, GLSL_FMAX, t_float, qy, c_f0);
    let q_pos = b.construct(t_vec2, &[qx_pos, qy_pos]);
    let out_dist = b.ext1(glsl, GLSL_LENGTH, t_float, q_pos);
    let max_q = b.ext2(glsl, GLSL_FMAX, t_float, qx, qy);
    let in_dist = b.ext2(glsl, GLSL_FMIN, t_float, max_q, c_f0);
    let sdf_raw = b.op2(OP_F_ADD, t_float, out_dist, in_dist);
    let sdf = b.op2(OP_F_SUB, t_float, sdf_raw, radius);

    // Crisp 1.0 px anti-aliased outer edge: coverage = 1.0 - smoothstep(-0.75, 0.75, sdf)
    let neg_aa = b.op2(OP_F_SUB, t_float, c_f0, c_f075);
    let edge = b.ext3(glsl, GLSL_SMOOTHSTEP, t_float, neg_aa, c_f075, sdf);
    let cov = b.op2(OP_F_SUB, t_float, c_f1, edge);
    let outside_cov = b.op2(OP_F_SUB, t_float, c_f1, cov);

    // Crisp 1.0-1.5 px inner border rim: smoothstep(-border_w - 0.75, -border_w + 0.75, sdf)
    let neg_bw = b.op2(OP_F_SUB, t_float, c_f0, border_w);
    let neg_bw_lo = b.op2(OP_F_SUB, t_float, neg_bw, c_f075);
    let neg_bw_hi = b.op2(OP_F_ADD, t_float, neg_bw, c_f075);
    let border_t = b.ext3(glsl, GLSL_SMOOTHSTEP, t_float, neg_bw_lo, neg_bw_hi, sdf);
    let border_t_v4 = b.splat4(t_vec4, border_t);
    let mixed = b.ext3(glsl, GLSL_FMIX, t_vec4, col, bcol, border_t_v4);

    // Shared inputs for material layers.
    let frag_x = b.extract(t_float, frag_coord, 0);
    let frag_y = b.extract(t_float, frag_coord, 1);
    let frag_xy = b.construct(t_vec2, &[frag_x, frag_y]);
    let uv_x = b.extract(t_float, uv, 0);
    let uv_y = b.extract(t_float, uv, 1);
    let one_minus_uvy = b.op2(OP_F_SUB, t_float, c_f1, uv_y);
    let uv_sum = b.op2(OP_F_ADD, t_float, uv_x, uv_y);
    let half_sum = b.op2(OP_F_MUL, t_float, uv_sum, c_f05);
    let tl_raw = b.op2(OP_F_SUB, t_float, c_f1, half_sum);
    let tl_diag = b.ext3(glsl, GLSL_FCLAMP, t_float, tl_raw, c_f0, c_f1);
    let br_raw = b.op2(OP_F_SUB, t_float, half_sum, c_f015);
    let br_diag = b.ext3(glsl, GLSL_FCLAMP, t_float, br_raw, c_f0, c_f1);
    let col_r = b.extract(t_float, col, 0);
    let col_g = b.extract(t_float, col, 1);
    let col_b = b.extract(t_float, col, 2);
    let col_a = b.extract(t_float, col, 3);
    let col_rgb = b.construct(t_vec3, &[col_r, col_g, col_b]);
    let col_a_clamped = b.ext3(glsl, GLSL_FCLAMP, t_float, col_a, c_f0, c_f1);
    let bcol_r = b.extract(t_float, bcol, 0);
    let bcol_g = b.extract(t_float, bcol, 1);
    let bcol_b = b.extract(t_float, bcol, 2);
    let bcol_a = b.extract(t_float, bcol, 3);
    let bcol_rgb = b.construct(t_vec3, &[bcol_r, bcol_g, bcol_b]);
    let fade_gate = b.ext3(glsl, GLSL_SMOOTHSTEP, t_float, c_f0, c_f015, col_a);

    // Branchless material masks: 0 = Accent Solid, 1 = Liquid Glass, 2 = Acrylic, 3 = Mica
    let d_glass = b.op2(OP_F_SUB, t_float, mat_kind, c_f1);
    let abs_glass = b.ext1(glsl, GLSL_FABS, t_float, d_glass);
    let glass_raw = b.op2(OP_F_SUB, t_float, c_f1, abs_glass);
    let glass_mask = b.ext3(glsl, GLSL_FCLAMP, t_float, glass_raw, c_f0, c_f1);

    let d_acrylic = b.op2(OP_F_SUB, t_float, mat_kind, c_f2);
    let abs_acrylic = b.ext1(glsl, GLSL_FABS, t_float, d_acrylic);
    let acrylic_raw = b.op2(OP_F_SUB, t_float, c_f1, abs_acrylic);
    let acrylic_mask = b.ext3(glsl, GLSL_FCLAMP, t_float, acrylic_raw, c_f0, c_f1);

    let d_mica = b.op2(OP_F_SUB, t_float, mat_kind, c_f3);
    let abs_mica = b.ext1(glsl, GLSL_FABS, t_float, d_mica);
    let mica_raw = b.op2(OP_F_SUB, t_float, c_f1, abs_mica);
    let mica_mask = b.ext3(glsl, GLSL_FCLAMP, t_float, mica_raw, c_f0, c_f1);

    // Screen-space UV for the half-resolution backdrop texture at set=0, binding=0:
    // screen_uv = clamp(gl_FragCoord.xy / max(vec2(textureSize(backdrop_tex, 0)) * 2.0, vec2(2.0)), 0.002, 0.998)
    let backdrop_sampled = b.id();
    push_op(
        &mut b.body,
        OP_LOAD,
        &[t_sampled, backdrop_sampled, v_backdrop],
    );
    let backdrop_img = b.op1(OP_IMAGE, t_img, backdrop_sampled);
    let backdrop_size_i2 = b.op2(OP_IMAGE_QUERY_SIZE_LOD, t_ivec2, backdrop_img, c_i0);
    let backdrop_size_f2 = b.op1(OP_CONVERT_S_TO_F, t_vec2, backdrop_size_i2);
    let viewport_est_raw = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec2, backdrop_size_f2, c_f2);
    let viewport_est = b.ext2(glsl, GLSL_FMAX, t_vec2, viewport_est_raw, c_vec2_two);
    let screen_uv_raw = b.op2(OP_F_DIV, t_vec2, frag_xy, viewport_est);
    let screen_uv = b.ext3(
        glsl,
        GLSL_FCLAMP,
        t_vec2,
        screen_uv_raw,
        c_vec2_uv_min,
        c_vec2_uv_max,
    );

    // Accent Solid (0) and Mica Surface (3) path
    let abs_solid = b.ext1(glsl, GLSL_FABS, t_float, mat_kind);
    let solid_raw = b.op2(OP_F_SUB, t_float, c_f1, abs_solid);
    let solid_mask = b.ext3(glsl, GLSL_FCLAMP, t_float, solid_raw, c_f0, c_f1);
    let solid_centered = b.op2(OP_F_SUB, t_float, c_f05, uv_y);
    let solid_grad = b.op2(OP_F_MUL, t_float, solid_centered, c_f016);
    let solid_shift = b.op2(OP_F_MUL, t_float, solid_grad, solid_mask);
    let solid_mul = b.op2(OP_F_ADD, t_float, c_f1, solid_shift);

    let mica_sheen = b.op2(OP_F_MUL, t_float, one_minus_uvy, c_f0035);
    let mica_rim = b.op2(OP_F_MUL, t_float, border_t, c_f006);
    let mica_lift_raw = b.op2(OP_F_ADD, t_float, mica_sheen, mica_rim);
    let mica_lift = b.op2(OP_F_MUL, t_float, mica_lift_raw, mica_mask);
    let mica_vec = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec4, c_vec4_mica, mica_lift);
    let solid_mica = b.op2(OP_F_ADD, t_vec4, mixed, mica_vec);
    let sm_r = b.extract(t_float, solid_mica, 0);
    let sm_g = b.extract(t_float, solid_mica, 1);
    let sm_b = b.extract(t_float, solid_mica, 2);
    let sm_a_raw = b.extract(t_float, solid_mica, 3);
    let sm_rgb_base = b.construct(t_vec3, &[sm_r, sm_g, sm_b]);
    let sm_rgb_raw = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec3, sm_rgb_base, solid_mul);
    let solid_mica_rgb = b.ext3(
        glsl,
        GLSL_FCLAMP,
        t_vec3,
        sm_rgb_raw,
        c_vec3_zero,
        c_vec3_one,
    );
    // Shared downward-directional quadratic Fluent 2 elevation shadow (active only when shadow_pad > 0)
    let shadow_gate = b.ext3(glsl, GLSL_SMOOTHSTEP, t_float, c_f0, c_f05, shadow_pad);
    let down_mask = b.ext3(glsl, GLSL_SMOOTHSTEP, t_float, c_f035, c_f086, uv_y);
    let glass_sh_div = b.op2(OP_F_DIV, t_float, sdf, c_f12);
    let glass_sh_t = b.ext3(glsl, GLSL_FCLAMP, t_float, glass_sh_div, c_f0, c_f1);
    let glass_sh_lin = b.op2(OP_F_SUB, t_float, c_f1, glass_sh_t);
    let glass_sh_falloff = b.op2(OP_F_MUL, t_float, glass_sh_lin, glass_sh_lin);
    let glass_sh_w0 = b.op2(OP_F_MUL, t_float, glass_sh_falloff, c_f016);
    let glass_sh_w1 = b.op2(OP_F_MUL, t_float, glass_sh_w0, down_mask);
    let glass_sh_w2 = b.op2(OP_F_MUL, t_float, glass_sh_w1, outside_cov);
    let glass_sh_w3 = b.op2(OP_F_MUL, t_float, glass_sh_w2, fade_gate);
    let glass_a_sh = b.op2(OP_F_MUL, t_float, glass_sh_w3, shadow_gate);

    let sm_a_clamped = b.ext3(glsl, GLSL_FCLAMP, t_float, sm_a_raw, c_f0, c_f1);
    let sm_fg_a = b.op2(OP_F_MUL, t_float, sm_a_clamped, cov);
    let sm_total_a_raw = b.op2(OP_F_ADD, t_float, sm_fg_a, glass_a_sh);
    let solid_mica_a = b.ext3(glsl, GLSL_FCLAMP, t_float, sm_total_a_raw, c_f0, c_f1);
    let sm_fg_premul = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec3, solid_mica_rgb, sm_fg_a);
    let sm_sh_premul = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec3, c_vec3_shadow, glass_a_sh);
    let sm_premul = b.op2(OP_F_ADD, t_vec3, sm_fg_premul, sm_sh_premul);
    let sm_safe_a = b.ext2(glsl, GLSL_FMAX, t_float, solid_mica_a, c_f00001);
    let sm_inv_a = b.op2(OP_F_DIV, t_float, c_f1, sm_safe_a);
    let sm_straight_raw = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec3, sm_premul, sm_inv_a);
    let solid_mica_rgb = b.ext3(
        glsl,
        GLSL_FCLAMP,
        t_vec3,
        sm_straight_raw,
        c_vec3_zero,
        c_vec3_one,
    );

    // 4-Layer Optical Liquid Glass path (material_kind == 1)
    // Layer 1 uses the shared downward-directional quadratic shadow (`glass_a_sh`).

    // Layer 2: Smooth perimeter lens refraction, 5-tap softened kernel, and +-0.003 chromatic dispersion
    let p_uv_len_raw = b.ext1(glsl, GLSL_LENGTH, t_float, p_uv);
    let p_uv_len = b.ext2(glsl, GLSL_FMAX, t_float, p_uv_len_raw, c_f012);
    let inv_neg_len = b.op2(OP_F_DIV, t_float, c_fneg1, p_uv_len);
    let inward_dir = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec2, p_uv, inv_neg_len);
    let lens_edge = b.ext3(glsl, GLSL_SMOOTHSTEP, t_float, c_fneg20, c_fneg05, sdf);
    let ior_minus_one = b.op2(OP_F_SUB, t_float, ior, c_f1);
    let ior_excess = b.ext3(glsl, GLSL_FCLAMP, t_float, ior_minus_one, c_f0, c_f060);
    let refract_ior_term = b.op2(OP_F_MUL, t_float, ior_excess, c_f0015);
    let refract_amp = b.op2(OP_F_ADD, t_float, c_f002, refract_ior_term);
    let refract_scale = b.op2(OP_F_MUL, t_float, lens_edge, refract_amp);
    let refract_offset = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec2, inward_dir, refract_scale);
    let uv_base = b.op2(OP_F_ADD, t_vec2, screen_uv, refract_offset);

    let blur_step = b.op2(OP_F_DIV, t_vec2, c_vec2_blur, viewport_est);
    let step_x = b.extract(t_float, blur_step, 0);
    let step_y = b.extract(t_float, blur_step, 1);
    let neg_step_x = b.op2(OP_F_SUB, t_float, c_f0, step_x);
    let neg_step_y = b.op2(OP_F_SUB, t_float, c_f0, step_y);
    let diag_pp = b.construct(t_vec2, &[step_x, step_y]);
    let diag_np = b.construct(t_vec2, &[neg_step_x, step_y]);
    let diag_pn = b.construct(t_vec2, &[step_x, neg_step_y]);
    let diag_nn = b.construct(t_vec2, &[neg_step_x, neg_step_y]);

    let uv_tap1 = b.op2(OP_F_ADD, t_vec2, uv_base, diag_pp);
    let uv_tap2 = b.op2(OP_F_ADD, t_vec2, uv_base, diag_np);
    let uv_tap3 = b.op2(OP_F_ADD, t_vec2, uv_base, diag_pn);
    let uv_tap4 = b.op2(OP_F_ADD, t_vec2, uv_base, diag_nn);
    let tap0 = b.sample_backdrop_clamped(
        glsl,
        t_vec2,
        t_vec4,
        backdrop_sampled,
        uv_base,
        c_vec2_uv_min,
        c_vec2_uv_max,
    );
    let tap1 = b.sample_backdrop_clamped(
        glsl,
        t_vec2,
        t_vec4,
        backdrop_sampled,
        uv_tap1,
        c_vec2_uv_min,
        c_vec2_uv_max,
    );
    let tap2 = b.sample_backdrop_clamped(
        glsl,
        t_vec2,
        t_vec4,
        backdrop_sampled,
        uv_tap2,
        c_vec2_uv_min,
        c_vec2_uv_max,
    );
    let tap3 = b.sample_backdrop_clamped(
        glsl,
        t_vec2,
        t_vec4,
        backdrop_sampled,
        uv_tap3,
        c_vec2_uv_min,
        c_vec2_uv_max,
    );
    let tap4 = b.sample_backdrop_clamped(
        glsl,
        t_vec2,
        t_vec4,
        backdrop_sampled,
        uv_tap4,
        c_vec2_uv_min,
        c_vec2_uv_max,
    );
    let ring_sum_01 = b.op2(OP_F_ADD, t_vec4, tap1, tap2);
    let ring_sum_23 = b.op2(OP_F_ADD, t_vec4, tap3, tap4);
    let ring_sum = b.op2(OP_F_ADD, t_vec4, ring_sum_01, ring_sum_23);
    let ring_weighted = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec4, ring_sum, c_f016);
    let center_weighted = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec4, tap0, c_f036);
    let blur5 = b.op2(OP_F_ADD, t_vec4, center_weighted, ring_weighted);

    let disp_scale = b.op2(OP_F_MUL, t_float, lens_edge, c_f0003);
    let disp_vec = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec2, inward_dir, disp_scale);
    let uv_disp_r = b.op2(OP_F_ADD, t_vec2, uv_base, disp_vec);
    let uv_disp_b = b.op2(OP_F_SUB, t_vec2, uv_base, disp_vec);
    let tap_r = b.sample_backdrop_clamped(
        glsl,
        t_vec2,
        t_vec4,
        backdrop_sampled,
        uv_disp_r,
        c_vec2_uv_min,
        c_vec2_uv_max,
    );
    let tap_b = b.sample_backdrop_clamped(
        glsl,
        t_vec2,
        t_vec4,
        backdrop_sampled,
        uv_disp_b,
        c_vec2_uv_min,
        c_vec2_uv_max,
    );
    let tap0_r = b.extract(t_float, tap0, 0);
    let tap0_b = b.extract(t_float, tap0, 2);
    let tap_r_ch = b.extract(t_float, tap_r, 0);
    let tap_b_ch = b.extract(t_float, tap_b, 2);
    let blur5_r = b.extract(t_float, blur5, 0);
    let blur5_g = b.extract(t_float, blur5, 1);
    let blur5_b = b.extract(t_float, blur5, 2);
    let blur5_a = b.extract(t_float, blur5, 3);
    let disp_dr = b.op2(OP_F_SUB, t_float, tap_r_ch, tap0_r);
    let disp_db = b.op2(OP_F_SUB, t_float, tap_b_ch, tap0_b);
    let refr_r = b.op2(OP_F_ADD, t_float, blur5_r, disp_dr);
    let refr_b = b.op2(OP_F_ADD, t_float, blur5_b, disp_db);
    let refr_rgb_raw = b.construct(t_vec3, &[refr_r, blur5_g, refr_b]);
    let refr_rgb = b.ext3(
        glsl,
        GLSL_FCLAMP,
        t_vec3,
        refr_rgb_raw,
        c_vec3_zero,
        c_vec3_one,
    );
    let backdrop_valid = b.ext3(glsl, GLSL_SMOOTHSTEP, t_float, c_f001, c_f010, blur5_a);
    let backdrop_valid_v3 = b.splat3(t_vec3, backdrop_valid);

    // Layer 3: Diagonal internal caustic / luminance sweep (uv.x * 0.45 + uv.y * 0.55)
    // and low center opacity (~0.22-0.32 modulated by Tint Opacity)
    let caustic_x = b.op2(OP_F_MUL, t_float, uv_x, c_f045);
    let caustic_y = b.op2(OP_F_MUL, t_float, uv_y, c_f055);
    let diag_xy = b.op2(OP_F_ADD, t_float, caustic_x, caustic_y);
    let diag_sweep = b.ext3(glsl, GLSL_SMOOTHSTEP, t_float, c_f0, c_f1, diag_xy);
    let diag_sweep_v3 = b.splat3(t_vec3, diag_sweep);
    let glass_ul_scaled = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec3, col_rgb, c_f076);
    let glass_ul = b.op2(OP_F_ADD, t_vec3, glass_ul_scaled, c_vec3_glass_ul_bias);
    let glass_br_scaled = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec3, col_rgb, c_f116);
    let glass_br = b.op2(OP_F_ADD, t_vec3, glass_br_scaled, c_vec3_glass_br_bias);
    let sweep_tint = b.ext3(glsl, GLSL_FMIX, t_vec3, glass_ul, glass_br, diag_sweep_v3);
    let effective_backdrop = b.ext3(
        glsl,
        GLSL_FMIX,
        t_vec3,
        sweep_tint,
        refr_rgb,
        backdrop_valid_v3,
    );
    let tint_mix = b.ext3(glsl, GLSL_FMIX, t_float, c_f034, c_f054, col_a_clamped);
    let tint_mix_v3 = b.splat3(t_vec3, tint_mix);
    let absorbed_rgb = b.ext3(
        glsl,
        GLSL_FMIX,
        t_vec3,
        effective_backdrop,
        sweep_tint,
        tint_mix_v3,
    );
    let caustic_diag = b.op2(OP_F_MUL, t_float, diag_sweep, c_f010);
    let caustic_spec = b.op2(OP_F_MUL, t_float, spec_strength, c_f006);
    let caustic_edge_gain = b.op2(OP_F_ADD, t_float, c_f0045, caustic_spec);
    let caustic_edge_term = b.op2(OP_F_MUL, t_float, lens_edge, caustic_edge_gain);
    let caustic_amp = b.op2(OP_F_ADD, t_float, caustic_diag, caustic_edge_term);
    let caustic_vec = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec3, c_vec3_caustic, caustic_amp);
    let body_rgb_raw = b.op2(OP_F_ADD, t_vec3, absorbed_rgb, caustic_vec);
    let body_rgb = b.ext3(
        glsl,
        GLSL_FCLAMP,
        t_vec3,
        body_rgb_raw,
        c_vec3_zero,
        c_vec3_one,
    );
    let center_a = b.ext3(glsl, GLSL_FMIX, t_float, c_f018, c_f036, col_a_clamped);
    let edge_a_raw = b.op2(OP_F_MUL, t_float, lens_edge, c_f012);
    let edge_a = b.op2(OP_F_MUL, t_float, edge_a_raw, backdrop_valid);
    let glass_body_a_raw = b.op2(OP_F_ADD, t_float, center_a, edge_a);
    let glass_body_a = b.op2(OP_F_MUL, t_float, glass_body_a_raw, fade_gate);

    // Layer 4: Crisp 1.0-1.25 px beveled Fresnel specular rim with rounded-corner dispersion
    let bevel_band = b.ext3(glsl, GLSL_SMOOTHSTEP, t_float, c_fneg15, c_f0, sdf);
    let rim_sharp_term = b.op2(OP_F_MUL, t_float, bevel_band, c_f065);
    let rim_sharp = b.op2(OP_F_ADD, t_float, c_f035, rim_sharp_term);
    let rim_profile = b.op2(OP_F_MUL, t_float, bevel_band, rim_sharp);
    let glass_rim_gain = b.ext3(glsl, GLSL_SMOOTHSTEP, t_float, c_f004, c_f034, bcol_a);
    let bevel_rim = b.op2(OP_F_MUL, t_float, rim_profile, glass_rim_gain);
    let tl_env = b.op2(OP_F_MUL, t_float, tl_diag, c_f032);
    let br_env = b.op2(OP_F_MUL, t_float, br_diag, c_f024);
    let env_0 = b.op2(OP_F_ADD, t_float, c_f056, tl_env);
    let fresnel_env = b.op2(OP_F_ADD, t_float, env_0, br_env);

    let min_q_pos = b.ext2(glsl, GLSL_FMIN, t_float, qx_pos, qy_pos);
    let radius_safe = b.ext2(glsl, GLSL_FMAX, t_float, radius, c_f1);
    let corner_norm = b.op2(OP_F_DIV, t_float, min_q_pos, radius_safe);
    let corner_scaled = b.op2(OP_F_MUL, t_float, corner_norm, c_f14);
    let corner_t = b.ext3(glsl, GLSL_FCLAMP, t_float, corner_scaled, c_f0, c_f1);
    let uv_diff = b.op2(OP_F_SUB, t_float, uv_x, uv_y);
    let disp_prism = b.op2(OP_F_MUL, t_float, uv_diff, corner_t);
    let base_rim_mix = b.splat3(t_vec3, c_f035);
    let base_rim_rgb = b.ext3(
        glsl,
        GLSL_FMIX,
        t_vec3,
        c_vec3_rim_base,
        bcol_rgb,
        base_rim_mix,
    );
    let prism_vec = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec3, c_vec3_prism, disp_prism);
    let corner_vec = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec3, c_vec3_corner_lift, corner_t);
    let prism_shift = b.op2(OP_F_ADD, t_vec3, prism_vec, corner_vec);
    let rim_rgb_raw = b.op2(OP_F_ADD, t_vec3, base_rim_rgb, prism_shift);
    let rim_rgb = b.ext3(
        glsl,
        GLSL_FCLAMP,
        t_vec3,
        rim_rgb_raw,
        c_vec3_zero,
        c_vec3_one,
    );

    // Composite bright specular rim OVER translucent body in premultiplied space
    let rim_a_0 = b.op2(OP_F_MUL, t_float, bevel_rim, fresnel_env);
    let rim_a_raw = b.op2(OP_F_MUL, t_float, rim_a_0, c_f072);
    let rim_a_clamped = b.ext3(glsl, GLSL_FCLAMP, t_float, rim_a_raw, c_f0, c_f086);
    let rim_a = b.op2(OP_F_MUL, t_float, rim_a_clamped, fade_gate);
    let one_minus_rim_a = b.op2(OP_F_SUB, t_float, c_f1, rim_a);
    let body_through_a = b.op2(OP_F_MUL, t_float, glass_body_a, one_minus_rim_a);
    let glass_in_a_raw = b.op2(OP_F_ADD, t_float, rim_a, body_through_a);
    let glass_in_a = b.ext3(glsl, GLSL_FCLAMP, t_float, glass_in_a_raw, c_f0, c_f1);
    let rim_premul = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec3, rim_rgb, rim_a);
    let body_premul = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec3, body_rgb, body_through_a);
    let fg_inner_premul = b.op2(OP_F_ADD, t_vec3, rim_premul, body_premul);
    let glass_a_fg = b.op2(OP_F_MUL, t_float, glass_in_a, cov);
    let glass_fg_premul = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec3, fg_inner_premul, cov);
    let glass_total_a_raw = b.op2(OP_F_ADD, t_float, glass_a_fg, glass_a_sh);
    let glass_total_a = b.ext3(glsl, GLSL_FCLAMP, t_float, glass_total_a_raw, c_f0, c_f1);
    let glass_sh_premul = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec3, c_vec3_shadow, glass_a_sh);
    let glass_premul = b.op2(OP_F_ADD, t_vec3, glass_fg_premul, glass_sh_premul);
    let glass_safe_a = b.ext2(glsl, GLSL_FMAX, t_float, glass_total_a, c_f00001);
    let glass_inv_safe_a = b.op2(OP_F_DIV, t_float, c_f1, glass_safe_a);
    let glass_straight_raw = b.op2(
        OP_VECTOR_TIMES_SCALAR,
        t_vec3,
        glass_premul,
        glass_inv_safe_a,
    );
    let glass_straight_rgb = b.ext3(
        glsl,
        GLSL_FCLAMP,
        t_vec3,
        glass_straight_raw,
        c_vec3_zero,
        c_vec3_one,
    );

    // 4-Layer Fluent 2 Frosted Acrylic path (material_kind == 2)
    // Layer 1: Downward-directional quadratic elevation shadow (active only when shadow_pad > 0)
    let shadow_div = b.op2(OP_F_DIV, t_float, sdf, c_f10);
    let shadow_t = b.ext3(glsl, GLSL_FCLAMP, t_float, shadow_div, c_f0, c_f1);
    let shadow_lin = b.op2(OP_F_SUB, t_float, c_f1, shadow_t);
    let shadow_falloff = b.op2(OP_F_MUL, t_float, shadow_lin, shadow_lin);
    let sh_w0 = b.op2(OP_F_MUL, t_float, shadow_falloff, c_f016);
    let sh_w1 = b.op2(OP_F_MUL, t_float, sh_w0, down_mask);
    let sh_w2 = b.op2(OP_F_MUL, t_float, sh_w1, outside_cov);
    let sh_w3 = b.op2(OP_F_MUL, t_float, sh_w2, fade_gate);
    let a_sh = b.op2(OP_F_MUL, t_float, sh_w3, shadow_gate);

    // Layer 2: Luminosity & exclusion tint base with translucent alpha in [0.48, 0.56]
    let lum_lo = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec3, col_rgb, c_f094);
    let lum_hi_scaled = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec3, col_rgb, c_f108);
    let lum_hi = b.op2(OP_F_ADD, t_vec3, lum_hi_scaled, c_vec3_lum_bias);
    let one_minus_uvy_v3 = b.splat3(t_vec3, one_minus_uvy);
    let lum_grad = b.ext3(glsl, GLSL_FMIX, t_vec3, lum_lo, lum_hi, one_minus_uvy_v3);
    let lum_scaled = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec3, lum_grad, c_f097);
    let lum_base = b.op2(OP_F_ADD, t_vec3, lum_scaled, c_vec3_excl_bias);
    let acrylic_anchor_a = b.ext3(glsl, GLSL_FMIX, t_float, c_f048, c_f056, col_a_clamped);
    let acrylic_base_a_raw = b.ext3(
        glsl,
        GLSL_FMIX,
        t_float,
        col_a_clamped,
        acrylic_anchor_a,
        c_f025,
    );
    let acrylic_base_a = b.op2(OP_F_MUL, t_float, acrylic_base_a_raw, fade_gate);

    // Layer 3: Deterministic screen-space micro-grain noise inside the Acrylic interior
    let noise_dot = b.op2(OP_DOT, t_float, frag_xy, c_vec2_noise);
    let noise_sin = b.ext1(glsl, GLSL_SIN, t_float, noise_dot);
    let noise_mul = b.op2(OP_F_MUL, t_float, noise_sin, c_f43758_547);
    let noise_unit = b.ext1(glsl, GLSL_FRACT, t_float, noise_mul);
    let noise_signed = b.op2(OP_F_SUB, t_float, noise_unit, c_f05);
    let interior_step = b.ext3(glsl, GLSL_SMOOTHSTEP, t_float, c_fneg05, c_f0, sdf);
    let interior_mask = b.op2(OP_F_SUB, t_float, c_f1, interior_step);
    let grain_amp = b.op2(OP_F_MUL, t_float, noise_signed, c_f0022);
    let grain = b.op2(OP_F_MUL, t_float, grain_amp, interior_mask);
    let grain_v3 = b.splat3(t_vec3, grain);
    let with_grain = b.op2(OP_F_ADD, t_vec3, lum_base, grain_v3);

    // Layer 4: Crisp 1.0 px top-lit Acrylic hairline border modulated by border_color.a
    let rim_gain_raw = b.op2(OP_F_MUL, t_float, bcol_a, c_f3);
    let rim_gain = b.ext3(glsl, GLSL_FCLAMP, t_float, rim_gain_raw, c_f0, c_f1);
    let hairline_band = b.ext3(glsl, GLSL_SMOOTHSTEP, t_float, c_fneg15, c_f0, sdf);
    let uvy_lit = b.op2(OP_F_MUL, t_float, uv_y, c_f055);
    let top_lit = b.op2(OP_F_SUB, t_float, c_f1, uvy_lit);
    let hairline_dir_raw = b.op2(OP_F_MUL, t_float, hairline_band, top_lit);
    let hairline_dir = b.op2(OP_F_MUL, t_float, hairline_dir_raw, rim_gain);
    let hairline_rgb_w = b.op2(OP_F_MUL, t_float, hairline_dir, c_f028);
    let hairline_rgb = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec3, bcol_rgb, hairline_rgb_w);
    let acrylic_in_rgb_raw = b.op2(OP_F_ADD, t_vec3, with_grain, hairline_rgb);
    let acrylic_in_rgb = b.ext3(
        glsl,
        GLSL_FCLAMP,
        t_vec3,
        acrylic_in_rgb_raw,
        c_vec3_zero,
        c_vec3_one,
    );
    let hairline_a_raw = b.op2(OP_F_MUL, t_float, hairline_dir, c_f018);
    let hairline_a = b.op2(OP_F_MUL, t_float, hairline_a_raw, fade_gate);
    let acrylic_in_a_raw = b.op2(OP_F_ADD, t_float, acrylic_base_a, hairline_a);
    let acrylic_in_a = b.ext3(glsl, GLSL_FCLAMP, t_float, acrylic_in_a_raw, c_f0, c_f1);

    // Straight-alpha output for SRC_ALPHA, ONE_MINUS_SRC_ALPHA color blending
    let a_fg = b.op2(OP_F_MUL, t_float, acrylic_in_a, cov);
    let acrylic_total_a_raw = b.op2(OP_F_ADD, t_float, a_fg, a_sh);
    let acrylic_total_a = b.ext3(glsl, GLSL_FCLAMP, t_float, acrylic_total_a_raw, c_f0, c_f1);
    let fg_premul = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec3, acrylic_in_rgb, a_fg);
    let sh_premul = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec3, c_vec3_shadow, a_sh);
    let acrylic_premul = b.op2(OP_F_ADD, t_vec3, fg_premul, sh_premul);
    let safe_a = b.ext2(glsl, GLSL_FMAX, t_float, acrylic_total_a, c_f00001);
    let inv_safe_a = b.op2(OP_F_DIV, t_float, c_f1, safe_a);
    let acrylic_straight_raw = b.op2(OP_VECTOR_TIMES_SCALAR, t_vec3, acrylic_premul, inv_safe_a);
    let acrylic_straight_rgb = b.ext3(
        glsl,
        GLSL_FCLAMP,
        t_vec3,
        acrylic_straight_raw,
        c_vec3_zero,
        c_vec3_one,
    );

    let glass_mask_v3 = b.splat3(t_vec3, glass_mask);
    let non_acrylic_rgb = b.ext3(
        glsl,
        GLSL_FMIX,
        t_vec3,
        solid_mica_rgb,
        glass_straight_rgb,
        glass_mask_v3,
    );
    let non_acrylic_a = b.ext3(
        glsl,
        GLSL_FMIX,
        t_float,
        solid_mica_a,
        glass_total_a,
        glass_mask,
    );

    let acrylic_mask_v3 = b.splat3(t_vec3, acrylic_mask);
    let final_rgb = b.ext3(
        glsl,
        GLSL_FMIX,
        t_vec3,
        non_acrylic_rgb,
        acrylic_straight_rgb,
        acrylic_mask_v3,
    );
    let final_a = b.ext3(
        glsl,
        GLSL_FMIX,
        t_float,
        non_acrylic_a,
        acrylic_total_a,
        acrylic_mask,
    );
    let final_r = b.extract(t_float, final_rgb, 0);
    let final_g = b.extract(t_float, final_rgb, 1);
    let final_b = b.extract(t_float, final_rgb, 2);
    let final_col = b.construct(t_vec4, &[final_r, final_g, final_b, final_a]);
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
#[allow(clippy::indexing_slicing)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use super::{
        BUILTIN_FRAG_COORD, CAP_IMAGE_QUERY, DEC_BINDING, DEC_BUILTIN, DEC_DESCRIPTOR_SET,
        GLSL_FCLAMP, GLSL_FMIX, GLSL_FRACT, GLSL_SIN, GLSL_SMOOTHSTEP, OP_CAPABILITY, OP_CONSTANT,
        OP_CONVERT_S_TO_F, OP_DECORATE, OP_DOT, OP_ENTRY_POINT, OP_EXT_INST, OP_EXT_INST_IMPORT,
        OP_IMAGE, OP_IMAGE_QUERY_SIZE_LOD, OP_IMAGE_SAMPLE_IMPLICIT_LOD, OP_LOAD, OP_TYPE_FLOAT,
        OP_TYPE_IMAGE, OP_TYPE_INT, OP_TYPE_POINTER, OP_TYPE_SAMPLED_IMAGE, OP_TYPE_VECTOR,
        OP_VARIABLE, SPIRV_MAGIC, SPIRV_VERSION_1_6, STORAGE_PUSH_CONSTANT,
        STORAGE_UNIFORM_CONSTANT, bytes_to_words, emit_glyph_frag_spirv, emit_glyph_vert_spirv,
        emit_sdf_frag_spirv, emit_sdf_vert_spirv, emit_spirv_1_6_module,
    };
    use diam_ui_core::integrity::ShaderStage;

    struct ParsedInst {
        opcode: u16,
        operands: Vec<u32>,
    }

    fn parse_and_validate_spirv(bytes: &[u8]) -> (u32, Vec<ParsedInst>) {
        assert!(bytes.len() > 64);
        assert_eq!(bytes.len() % 4, 0);
        let words = bytes_to_words(bytes);
        assert_eq!(words[0], SPIRV_MAGIC);
        assert_eq!(words[1], SPIRV_VERSION_1_6);
        let bound = words[3];
        assert!(bound > 1);

        let mut cursor = 5_usize;
        let mut defined_ids = HashSet::new();
        let mut max_id = 0_u32;
        let mut insts = Vec::new();
        let mut float_type_id = None;
        let mut float_consts = HashMap::new();

        while cursor < words.len() {
            let header = words[cursor];
            let word_count = (header >> 16) as usize;
            let opcode = (header & 0xFFFF) as u16;
            assert!(word_count >= 1, "invalid word count 0 at word {cursor}");
            let next = cursor + word_count;
            assert!(
                next <= words.len(),
                "truncated instruction at word {cursor} (len={word_count})"
            );
            let operands = words[cursor + 1..next].to_vec();

            // Record result IDs for instructions that define an SSA result in operand 0 or 1.
            let result_id = match opcode {
                OP_TYPE_FLOAT => {
                    float_type_id = Some(operands[0]);
                    Some(operands[0])
                }
                11 | 19..=23 | 25 | 27 | 30 | 32 | 33 => Some(operands[0]),
                OP_CONSTANT => {
                    if Some(operands[0]) == float_type_id && operands.len() == 3 {
                        float_consts.insert(operands[1], f32::from_bits(operands[2]));
                    }
                    Some(operands[1])
                }
                12 | 44 | 54 | 59 | 61 | 65 | 80 | 81 | 87 | 100 | 103 | 111 | 129 | 131 | 133
                | 136 | 142 | 148 | 169 | 171 | 199 => Some(operands[1]),
                248 => Some(operands[0]),
                _ => None,
            };
            if let Some(rid) = result_id {
                assert!(rid >= 1 && rid < bound, "result id {rid} out of 1..{bound}");
                assert!(
                    defined_ids.insert(rid),
                    "duplicate SSA result id {rid} in opcode {opcode}"
                );
                max_id = max_id.max(rid);
            }
            for &op in &operands {
                if opcode == OP_DECORATE && operands.len() >= 2 && op == operands[0] {
                    assert!(op >= 1 && op < bound);
                }
            }

            insts.push(ParsedInst { opcode, operands });
            cursor = next;
        }

        assert_eq!(cursor, words.len());
        assert_eq!(bound, max_id + 1, "SPIR-V bound mismatch");
        assert!(float_type_id.is_none() || !float_consts.is_empty() || insts.len() > 4);
        (bound, insts)
    }

    #[test]
    fn emitted_spirv_has_valid_header_and_alignment() {
        let _ = parse_and_validate_spirv(&emit_spirv_1_6_module(
            ShaderStage::Fragment,
            "fs_opaque_solid",
        ));
        let _ = parse_and_validate_spirv(&emit_sdf_vert_spirv());
        let _ = parse_and_validate_spirv(&emit_sdf_frag_spirv());
        let _ = parse_and_validate_spirv(&emit_glyph_vert_spirv());
        let _ = parse_and_validate_spirv(&emit_glyph_frag_spirv());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn sdf_frag_spirv_validates_four_layer_acrylic_contract() {
        let bytes = emit_sdf_frag_spirv();
        let (_bound, insts) = parse_and_validate_spirv(&bytes);

        let mut glsl_import_id = None;
        let mut float_type_id = None;
        let mut result_types: HashMap<u32, u32> = HashMap::new();
        let mut float_consts: HashMap<u32, f32> = HashMap::new();
        let mut frag_coord_var_id = None;
        let mut entry_interface = Vec::new();
        let mut seen_dot = false;
        let mut seen_sin = false;
        let mut seen_fract = false;
        let mut seen_smoothstep = false;
        let mut seen_fmix = false;
        let mut seen_fclamp = false;

        for inst in &insts {
            match inst.opcode {
                OP_EXT_INST_IMPORT => {
                    glsl_import_id = Some(inst.operands[0]);
                }
                OP_TYPE_FLOAT => {
                    float_type_id = Some(inst.operands[0]);
                }
                OP_CONSTANT => {
                    result_types.insert(inst.operands[1], inst.operands[0]);
                    if Some(inst.operands[0]) == float_type_id && inst.operands.len() == 3 {
                        float_consts.insert(inst.operands[1], f32::from_bits(inst.operands[2]));
                    }
                }
                44 | 59 => {
                    result_types.insert(inst.operands[1], inst.operands[0]);
                }
                OP_EXT_INST | 61 | 65 | 80 | 81 | 87 | 100 | 103 | 111 | 129 | 131 | 133 | 136
                | 142 | 148 | 169 | 171 | 199 => {
                    result_types.insert(inst.operands[1], inst.operands[0]);
                    if inst.opcode == OP_DOT {
                        seen_dot = true;
                    }
                }
                OP_DECORATE => {
                    if inst.operands.len() == 3
                        && inst.operands[1] == DEC_BUILTIN
                        && inst.operands[2] == BUILTIN_FRAG_COORD
                    {
                        frag_coord_var_id = Some(inst.operands[0]);
                    }
                }
                OP_ENTRY_POINT => {
                    // Skip execution model, entry id, and null-terminated name words.
                    let mut idx = 2_usize;
                    while idx < inst.operands.len() {
                        let w = inst.operands[idx];
                        idx += 1;
                        if w.to_le_bytes().contains(&0) {
                            break;
                        }
                    }
                    entry_interface.extend_from_slice(&inst.operands[idx..]);
                }
                _ => {}
            }
        }

        // Verify OpExtInstImport and BuiltIn FragCoord interface wiring.
        assert!(glsl_import_id.is_some(), "missing GLSL.std.450 import");
        assert!(
            frag_coord_var_id.is_some(),
            "missing BuiltIn FragCoord decoration"
        );
        let (Some(glsl_id), Some(fc_id)) = (glsl_import_id, frag_coord_var_id) else {
            return;
        };
        assert!(
            entry_interface.contains(&fc_id),
            "FragCoord variable missing from OpEntryPoint interface"
        );

        // Verify GLSL.std.450 operand type agreement and smoothstep edge ordering.
        for inst in &insts {
            if inst.opcode != OP_EXT_INST {
                continue;
            }
            assert_eq!(inst.operands[2], glsl_id);
            let res_ty = inst.operands[0];
            let glsl_op = inst.operands[3];
            match glsl_op {
                GLSL_SIN => seen_sin = true,
                GLSL_FRACT => seen_fract = true,
                GLSL_FMIX => {
                    seen_fmix = true;
                    for &arg in &inst.operands[4..7] {
                        assert_eq!(
                            result_types.get(&arg).copied(),
                            Some(res_ty),
                            "GLSL FMix operand {arg} type mismatch"
                        );
                    }
                }
                GLSL_FCLAMP => {
                    seen_fclamp = true;
                    for &arg in &inst.operands[4..7] {
                        assert_eq!(
                            result_types.get(&arg).copied(),
                            Some(res_ty),
                            "GLSL FClamp operand {arg} type mismatch"
                        );
                    }
                }
                GLSL_SMOOTHSTEP => {
                    seen_smoothstep = true;
                    if let (Some(&e0), Some(&e1)) = (
                        float_consts.get(&inst.operands[4]),
                        float_consts.get(&inst.operands[5]),
                    ) {
                        assert!(e0 < e1, "smoothstep edge0 ({e0}) must be < edge1 ({e1})");
                    }
                }
                _ => {}
            }
        }

        assert!(seen_dot, "missing OpDot for micro-grain hash");
        assert!(seen_sin, "missing GLSL sin for micro-grain hash");
        assert!(seen_fract, "missing GLSL fract for micro-grain hash");
        assert!(seen_smoothstep, "missing GLSL smoothstep");
        assert!(seen_fmix, "missing GLSL mix");
        assert!(seen_fclamp, "missing GLSL clamp");

        let expected_consts = [
            12.9898_f32,
            78.233_f32,
            43_758.547_f32,
            0.022_f32,
            10.0_f32,
            -1.5_f32,
            0.55_f32,
            0.94_f32,
            1.08_f32,
            0.025_f32,
            0.48_f32,
            0.56_f32,
            2.0_f32,
            3.0_f32,
        ];
        let bits: HashSet<u32> = float_consts.values().map(|v| v.to_bits()).collect();
        for c in expected_consts {
            assert!(
                bits.contains(&c.to_bits()),
                "missing Acrylic constant {c} in SPIR-V module"
            );
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn sdf_frag_spirv_validates_optical_liquid_glass_contract() {
        let bytes = emit_sdf_frag_spirv();
        let (_bound, insts) = parse_and_validate_spirv(&bytes);

        let mut has_image_query_cap = false;
        let mut float_type_id = None;
        let mut int_type_id = None;
        let mut ivec2_type_id = None;
        let mut vec2_type_id = None;
        let mut vec4_type_id = None;
        let mut image_type_id = None;
        let mut sampled_image_type_id = None;
        let mut uniform_const_ptr_types = HashSet::new();
        let mut backdrop_var_id = None;
        let mut push_var_id = None;
        let mut int_consts: HashMap<u32, u32> = HashMap::new();
        let mut float_consts: HashMap<u32, f32> = HashMap::new();
        let mut result_types: HashMap<u32, u32> = HashMap::new();
        let mut decorations: Vec<(u32, u32, u32)> = Vec::new();
        let mut entry_interface = Vec::new();
        let mut loaded_samplers = HashSet::new();
        let mut image_results = HashSet::new();
        let mut size_query_results = HashSet::new();
        let mut seen_convert_stof = false;
        let mut sample_count = 0_usize;

        for inst in &insts {
            match inst.opcode {
                OP_CAPABILITY => {
                    if inst.operands.first().copied() == Some(CAP_IMAGE_QUERY) {
                        has_image_query_cap = true;
                    }
                }
                OP_TYPE_INT => {
                    int_type_id = Some(inst.operands[0]);
                }
                OP_TYPE_FLOAT => {
                    float_type_id = Some(inst.operands[0]);
                }
                OP_TYPE_VECTOR => {
                    if Some(inst.operands[1]) == int_type_id && inst.operands[2] == 2 {
                        ivec2_type_id = Some(inst.operands[0]);
                    } else if Some(inst.operands[1]) == float_type_id && inst.operands[2] == 2 {
                        vec2_type_id = Some(inst.operands[0]);
                    } else if Some(inst.operands[1]) == float_type_id && inst.operands[2] == 4 {
                        vec4_type_id = Some(inst.operands[0]);
                    }
                }
                OP_TYPE_IMAGE => {
                    assert_eq!(Some(inst.operands[1]), float_type_id);
                    assert_eq!(inst.operands[2], 1, "expected 2D image dimension");
                    assert_eq!(inst.operands[6], 1, "expected sampled=1 image");
                    image_type_id = Some(inst.operands[0]);
                }
                OP_TYPE_SAMPLED_IMAGE => {
                    assert_eq!(Some(inst.operands[1]), image_type_id);
                    sampled_image_type_id = Some(inst.operands[0]);
                }
                OP_TYPE_POINTER => {
                    if inst.operands[1] == STORAGE_UNIFORM_CONSTANT
                        && Some(inst.operands[2]) == sampled_image_type_id
                    {
                        uniform_const_ptr_types.insert(inst.operands[0]);
                    }
                }
                OP_VARIABLE => {
                    result_types.insert(inst.operands[1], inst.operands[0]);
                    if inst.operands[2] == STORAGE_UNIFORM_CONSTANT {
                        assert!(
                            uniform_const_ptr_types.contains(&inst.operands[0]),
                            "UniformConstant variable must point to OpTypeSampledImage"
                        );
                        backdrop_var_id = Some(inst.operands[1]);
                    } else if inst.operands[2] == STORAGE_PUSH_CONSTANT {
                        push_var_id = Some(inst.operands[1]);
                    }
                }
                OP_CONSTANT => {
                    result_types.insert(inst.operands[1], inst.operands[0]);
                    if Some(inst.operands[0]) == int_type_id && inst.operands.len() == 3 {
                        int_consts.insert(inst.operands[1], inst.operands[2]);
                    } else if Some(inst.operands[0]) == float_type_id && inst.operands.len() == 3 {
                        float_consts.insert(inst.operands[1], f32::from_bits(inst.operands[2]));
                    }
                }
                OP_DECORATE => {
                    if inst.operands.len() == 3 {
                        decorations.push((inst.operands[0], inst.operands[1], inst.operands[2]));
                    }
                }
                OP_ENTRY_POINT => {
                    let mut idx = 2_usize;
                    while idx < inst.operands.len() {
                        let w = inst.operands[idx];
                        idx += 1;
                        if w.to_le_bytes().contains(&0) {
                            break;
                        }
                    }
                    entry_interface.extend_from_slice(&inst.operands[idx..]);
                }
                OP_LOAD => {
                    result_types.insert(inst.operands[1], inst.operands[0]);
                    if Some(inst.operands[2]) == backdrop_var_id {
                        assert_eq!(Some(inst.operands[0]), sampled_image_type_id);
                        loaded_samplers.insert(inst.operands[1]);
                    }
                }
                OP_IMAGE => {
                    result_types.insert(inst.operands[1], inst.operands[0]);
                    assert_eq!(Some(inst.operands[0]), image_type_id);
                    assert!(loaded_samplers.contains(&inst.operands[2]));
                    image_results.insert(inst.operands[1]);
                }
                OP_IMAGE_QUERY_SIZE_LOD => {
                    result_types.insert(inst.operands[1], inst.operands[0]);
                    assert_eq!(Some(inst.operands[0]), ivec2_type_id);
                    assert!(image_results.contains(&inst.operands[2]));
                    assert_eq!(int_consts.get(&inst.operands[3]).copied(), Some(0));
                    size_query_results.insert(inst.operands[1]);
                }
                OP_CONVERT_S_TO_F => {
                    result_types.insert(inst.operands[1], inst.operands[0]);
                    if size_query_results.contains(&inst.operands[2]) {
                        assert_eq!(Some(inst.operands[0]), vec2_type_id);
                        seen_convert_stof = true;
                    }
                }
                OP_IMAGE_SAMPLE_IMPLICIT_LOD => {
                    result_types.insert(inst.operands[1], inst.operands[0]);
                    assert_eq!(Some(inst.operands[0]), vec4_type_id);
                    assert!(loaded_samplers.contains(&inst.operands[2]));
                    assert_eq!(result_types.get(&inst.operands[3]).copied(), vec2_type_id);
                    sample_count += 1;
                }
                12 | 44 | 65 | 80 | 81 | 129 | 131 | 133 | 136 | 142 | 148 | 169 | 171 | 199 => {
                    result_types.insert(inst.operands[1], inst.operands[0]);
                }
                _ => {}
            }
        }

        assert!(has_image_query_cap, "missing OpCapability ImageQuery");
        let Some(b_id) = backdrop_var_id else {
            assert!(
                backdrop_var_id.is_some(),
                "missing UniformConstant backdrop sampler"
            );
            return;
        };
        let Some(p_id) = push_var_id else {
            assert!(push_var_id.is_some(), "missing PushConstant variable");
            return;
        };
        assert!(
            decorations.contains(&(b_id, DEC_DESCRIPTOR_SET, 0)),
            "backdrop sampler missing DescriptorSet = 0"
        );
        assert!(
            decorations.contains(&(b_id, DEC_BINDING, 0)),
            "backdrop sampler missing Binding = 0"
        );
        assert!(
            entry_interface.contains(&b_id),
            "backdrop sampler missing from OpEntryPoint interface"
        );
        assert!(
            entry_interface.contains(&p_id),
            "push constant variable missing from OpEntryPoint interface"
        );
        assert!(!image_results.is_empty(), "missing OpImage");
        assert!(
            !size_query_results.is_empty(),
            "missing OpImageQuerySizeLod"
        );
        assert!(
            seen_convert_stof,
            "missing OpConvertSToF for textureSize result"
        );
        assert!(
            sample_count >= 5,
            "expected >= 5 OpImageSampleImplicitLod taps, got {sample_count}"
        );
        assert_eq!(sample_count, 7);

        let expected_glass_consts = [
            0.002_f32, 0.998_f32, 12.0_f32, -20.0_f32, -0.5_f32, 0.003_f32, 0.18_f32, 0.36_f32,
            0.45_f32, 0.55_f32, -1.5_f32,
        ];
        let bits: HashSet<u32> = float_consts.values().map(|v| v.to_bits()).collect();
        for c in expected_glass_consts {
            assert!(
                bits.contains(&c.to_bits()),
                "missing Liquid Glass constant {c} in SPIR-V module"
            );
        }
    }
}