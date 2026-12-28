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

//! Pure-Rust FIPS 180-4 SHA-256, CRC32C, and `.duishader` bundle parser/verifier.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::error::DiamUiError;

/// `.duishader` header magic bytes.
pub const SHADER_BUNDLE_MAGIC: [u8; 4] = *b"DUIS";

/// Supported `.duishader` format version.
pub const SHADER_BUNDLE_VERSION: u16 = 1;

/// Fixed byte length of `.duishader` header.
pub const SHADER_HEADER_SIZE: usize = 48;

/// Fixed byte length of each `.duishader` entry record.
pub const SHADER_ENTRY_SIZE: usize = 24;

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

#[allow(clippy::many_single_char_names)]
fn sha256_compress(state: &mut [u32; 8], block: &[u8]) {
    let mut w = [0_u32; 64];
    for (i, dst) in w.iter_mut().take(16).enumerate() {
        let off = i * 4;
        if let Some(chunk) = block.get(off..off + 4)
            && let Ok(arr) = <[u8; 4]>::try_from(chunk)
        {
            *dst = u32::from_be_bytes(arr);
        }
    }
    for i in 16..64 {
        let w15 = w.get(i - 15).copied().unwrap_or(0);
        let w2 = w.get(i - 2).copied().unwrap_or(0);
        let w16 = w.get(i - 16).copied().unwrap_or(0);
        let w7 = w.get(i - 7).copied().unwrap_or(0);
        let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
        let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
        if let Some(dst) = w.get_mut(i) {
            *dst = w16.wrapping_add(s0).wrapping_add(w7).wrapping_add(s1);
        }
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for (&wi, &ki) in w.iter().zip(SHA256_K.iter()) {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(ki)
            .wrapping_add(wi);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// Computes the FIPS 180-4 SHA-256 digest of `data`.
#[must_use]
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let full_blocks = data.len() / 64;
    for i in 0..full_blocks {
        if let Some(block) = data.get(i * 64..(i + 1) * 64) {
            sha256_compress(&mut state, block);
        }
    }

    let rem_start = full_blocks * 64;
    let rem = data.get(rem_start..).unwrap_or(&[]);
    let mut tail = [0_u8; 128];
    if let Some(dst) = tail.get_mut(..rem.len()) {
        dst.copy_from_slice(rem);
    }
    if let Some(pad) = tail.get_mut(rem.len()) {
        *pad = 0x80;
    }

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let total_tail_len = if rem.len() < 56 { 64 } else { 128 };
    if let Some(len_dst) = tail.get_mut(total_tail_len - 8..total_tail_len) {
        len_dst.copy_from_slice(&bit_len.to_be_bytes());
    }

    if let Some(first) = tail.get(..64) {
        sha256_compress(&mut state, first);
    }
    if total_tail_len == 128
        && let Some(second) = tail.get(64..128)
    {
        sha256_compress(&mut state, second);
    }

    let mut digest = [0_u8; 32];
    for (i, word) in state.iter().enumerate() {
        if let Some(dst) = digest.get_mut(i * 4..(i + 1) * 4) {
            dst.copy_from_slice(&word.to_be_bytes());
        }
    }
    digest
}

/// Computes the Castagnoli CRC32C checksum of `data`.
#[must_use]
pub fn crc32c(data: &[u8]) -> u32 {
    const POLY: u32 = 0x82F6_3B78;
    let mut crc = !0_u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (POLY & mask);
        }
    }
    !crc
}

/// Target shading bytecode format inside a `.duishader` bundle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum ShaderTarget {
    /// SPIR-V 1.6 for Vulkan 1.4/1.1.
    SpirV16 = 1,
    /// Metal Shading Language 4.0 for macOS.
    Msl40 = 2,
    /// WebGPU Shading Language 1.0.
    Wgsl10 = 3,
    /// GLSL ES 3.00 for WebGL2 fallback.
    GlslEs300 = 4,
}

impl ShaderTarget {
    /// Parses a target code from its little-endian wire value.
    #[must_use]
    pub const fn from_u16(value: u16) -> Option<Self> {
        match value {
            1 => Some(Self::SpirV16),
            2 => Some(Self::Msl40),
            3 => Some(Self::Wgsl10),
            4 => Some(Self::GlslEs300),
            _ => None,
        }
    }
}

/// Shader pipeline stage inside a `.duishader` bundle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum ShaderStage {
    /// Vertex stage.
    Vertex = 1,
    /// Fragment stage.
    Fragment = 2,
    /// Compute stage.
    Compute = 3,
}

impl ShaderStage {
    /// Parses a stage code from its little-endian wire value.
    #[must_use]
    pub const fn from_u16(value: u16) -> Option<Self> {
        match value {
            1 => Some(Self::Vertex),
            2 => Some(Self::Fragment),
            3 => Some(Self::Compute),
            _ => None,
        }
    }
}

/// Parsed 48-byte `.duishader` header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderBundleHeader {
    /// Format version (must be `1`).
    pub format_version: u16,
    /// Number of shader entries following the header.
    pub entry_count: u16,
    /// Total bundle byte length.
    pub total_len: u64,
    /// Expected SHA-256 digest of the bytes immediately following the header.
    pub sha256_payload: [u8; 32],
}

/// Parsed 24-byte `.duishader` entry record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderEntry {
    /// Numeric shader identifier.
    pub shader_id: u32,
    /// Target bytecode format.
    pub target: ShaderTarget,
    /// Pipeline stage.
    pub stage: ShaderStage,
    /// Byte offset from start of bundle.
    pub offset: u64,
    /// Byte length of the shader payload.
    pub length: u64,
}

/// Verified view over a `.duishader` binary bundle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderBundle<'a> {
    /// Verified header.
    pub header: ShaderBundleHeader,
    /// Verified entry table.
    pub entries: Vec<ShaderEntry>,
    raw: &'a [u8],
}

impl<'a> ShaderBundle<'a> {
    /// Returns the verified payload bytes for `entry`.
    #[must_use]
    pub fn entry_bytes(&self, entry: &ShaderEntry) -> Option<&'a [u8]> {
        let start = usize::try_from(entry.offset).ok()?;
        let len = usize::try_from(entry.length).ok()?;
        let end = start.checked_add(len)?;
        self.raw.get(start..end)
    }
}

fn read_u16_le(buf: &[u8], offset: usize) -> Option<u16> {
    let slice = buf.get(offset..offset + 2)?;
    <[u8; 2]>::try_from(slice).ok().map(u16::from_le_bytes)
}

fn read_u32_le(buf: &[u8], offset: usize) -> Option<u32> {
    let slice = buf.get(offset..offset + 4)?;
    <[u8; 4]>::try_from(slice).ok().map(u32::from_le_bytes)
}

fn read_u64_le(buf: &[u8], offset: usize) -> Option<u64> {
    let slice = buf.get(offset..offset + 8)?;
    <[u8; 8]>::try_from(slice).ok().map(u64::from_le_bytes)
}

/// Parses and cryptographically verifies a `.duishader` bundle (fail-closed).
///
/// # Errors
///
/// Returns [`DiamUiError::InvalidShaderBundle`] if the header, bounds, entry offsets,
/// or SHA-256 digest check fails.
pub fn parse_and_verify_shader_bundle(bytes: &[u8]) -> Result<ShaderBundle<'_>, DiamUiError> {
    if bytes.len() < SHADER_HEADER_SIZE {
        return Err(DiamUiError::InvalidShaderBundle);
    }
    if bytes.get(0..4) != Some(&SHADER_BUNDLE_MAGIC) {
        return Err(DiamUiError::InvalidShaderBundle);
    }
    let format_version = read_u16_le(bytes, 4).ok_or(DiamUiError::InvalidShaderBundle)?;
    if format_version != SHADER_BUNDLE_VERSION {
        return Err(DiamUiError::InvalidShaderBundle);
    }
    let entry_count = read_u16_le(bytes, 6).ok_or(DiamUiError::InvalidShaderBundle)?;
    let total_len = read_u64_le(bytes, 8).ok_or(DiamUiError::InvalidShaderBundle)?;
    if total_len != bytes.len() as u64 {
        return Err(DiamUiError::InvalidShaderBundle);
    }
    let expected_hash_slice = bytes.get(16..48).ok_or(DiamUiError::InvalidShaderBundle)?;
    let sha256_payload =
        <[u8; 32]>::try_from(expected_hash_slice).map_err(|_| DiamUiError::InvalidShaderBundle)?;

    let payload = bytes
        .get(SHADER_HEADER_SIZE..)
        .ok_or(DiamUiError::InvalidShaderBundle)?;
    if sha256(payload) != sha256_payload {
        return Err(DiamUiError::InvalidShaderBundle);
    }

    let table_bytes = (entry_count as usize)
        .checked_mul(SHADER_ENTRY_SIZE)
        .ok_or(DiamUiError::InvalidShaderBundle)?;
    let data_start = SHADER_HEADER_SIZE
        .checked_add(table_bytes)
        .ok_or(DiamUiError::InvalidShaderBundle)?;
    if data_start > bytes.len() {
        return Err(DiamUiError::InvalidShaderBundle);
    }

    let mut entries = Vec::with_capacity(entry_count as usize);
    for i in 0..usize::from(entry_count) {
        let base = SHADER_HEADER_SIZE + i * SHADER_ENTRY_SIZE;
        let shader_id = read_u32_le(bytes, base).ok_or(DiamUiError::InvalidShaderBundle)?;
        let target_raw = read_u16_le(bytes, base + 4).ok_or(DiamUiError::InvalidShaderBundle)?;
        let stage_raw = read_u16_le(bytes, base + 6).ok_or(DiamUiError::InvalidShaderBundle)?;
        let offset = read_u64_le(bytes, base + 8).ok_or(DiamUiError::InvalidShaderBundle)?;
        let length = read_u64_le(bytes, base + 16).ok_or(DiamUiError::InvalidShaderBundle)?;

        let target = ShaderTarget::from_u16(target_raw).ok_or(DiamUiError::InvalidShaderBundle)?;
        let stage = ShaderStage::from_u16(stage_raw).ok_or(DiamUiError::InvalidShaderBundle)?;

        let start = usize::try_from(offset).map_err(|_| DiamUiError::InvalidShaderBundle)?;
        let len = usize::try_from(length).map_err(|_| DiamUiError::InvalidShaderBundle)?;
        let end = start
            .checked_add(len)
            .ok_or(DiamUiError::InvalidShaderBundle)?;
        if start < data_start || end > bytes.len() {
            return Err(DiamUiError::InvalidShaderBundle);
        }

        entries.push(ShaderEntry {
            shader_id,
            target,
            stage,
            offset,
            length,
        });
    }

    Ok(ShaderBundle {
        header: ShaderBundleHeader {
            format_version,
            entry_count,
            total_len,
            sha256_payload,
        },
        entries,
        raw: bytes,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::{
        SHADER_BUNDLE_MAGIC, SHADER_BUNDLE_VERSION, SHADER_ENTRY_SIZE, SHADER_HEADER_SIZE,
        ShaderStage, ShaderTarget, crc32c, parse_and_verify_shader_bundle, sha256,
    };
    use crate::error::DiamUiError;
    use alloc::vec::Vec;

    fn to_hex(bytes: &[u8]) -> alloc::string::String {
        use core::fmt::Write;
        let mut s = alloc::string::String::new();
        for b in bytes {
            write!(&mut s, "{b:02x}").unwrap();
        }
        s
    }

    #[test]
    fn nist_sha256_vectors() {
        assert_eq!(
            to_hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            to_hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn crc32c_standard_vector() {
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
    }

    #[test]
    fn duishader_valid_and_corrupt_verification() {
        let code = b"SPIRV_TEST_PAYLOAD";
        let offset = (SHADER_HEADER_SIZE + SHADER_ENTRY_SIZE) as u64;
        let length = code.len() as u64;

        let mut payload = Vec::new();
        payload.extend_from_slice(&1_u32.to_le_bytes());
        payload.extend_from_slice(&(ShaderTarget::SpirV16 as u16).to_le_bytes());
        payload.extend_from_slice(&(ShaderStage::Fragment as u16).to_le_bytes());
        payload.extend_from_slice(&offset.to_le_bytes());
        payload.extend_from_slice(&length.to_le_bytes());
        payload.extend_from_slice(code);

        let digest = sha256(&payload);
        let total_len = (SHADER_HEADER_SIZE + payload.len()) as u64;

        let mut bundle = Vec::new();
        bundle.extend_from_slice(&SHADER_BUNDLE_MAGIC);
        bundle.extend_from_slice(&SHADER_BUNDLE_VERSION.to_le_bytes());
        bundle.extend_from_slice(&1_u16.to_le_bytes());
        bundle.extend_from_slice(&total_len.to_le_bytes());
        bundle.extend_from_slice(&digest);
        bundle.extend_from_slice(&payload);

        let parsed = parse_and_verify_shader_bundle(&bundle).unwrap();
        assert_eq!(parsed.entries.len(), 1);
        assert_eq!(
            parsed.entry_bytes(&parsed.entries[0]),
            Some(code.as_slice())
        );

        // Flip a payload byte and verify fail-closed rejection.
        let last = bundle.len() - 1;
        bundle[last] ^= 0xFF;
        assert_eq!(
            parse_and_verify_shader_bundle(&bundle).unwrap_err(),
            DiamUiError::InvalidShaderBundle
        );
    }
}