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

//! Browser graphics backend selection (`WebGPU` -> `WebGL2` -> `Canvas2dSoftware`),
//! `GPURenderBundle` static-layer caching, `.duishader` payload extraction for
//! `WGSL_1_0` / `GLSL_ES_300`, and `BackdropSource::InApp` parity enforcement.

use diam_ui_core::error::DiamUiError;
use diam_ui_core::integrity::{ShaderStage, ShaderTarget, parse_and_verify_shader_bundle};
use diam_ui_hal::wasm::BackdropSource;

/// Browser rendering backend tier ordered from fastest to universal fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BrowserBackend {
    /// WebGPU with `GPURenderBundle` static-layer replay and `WGSL_1_0` shaders.
    WebGpu,
    /// WebGL2 fallback with instanced VAOs and `GLSL_ES_300` shaders.
    WebGl2,
    /// CPU software rasterizer (`diam-ui-sw`) blitted onto a 2D `<canvas>`.
    Canvas2dSoftware,
}

/// Selects the best available browser backend (`WebGPU -> WebGL2 -> Canvas2dSoftware`).
#[must_use]
pub const fn select_browser_backend(has_webgpu: bool, has_webgl2: bool) -> BrowserBackend {
    if has_webgpu {
        BrowserBackend::WebGpu
    } else if has_webgl2 {
        BrowserBackend::WebGl2
    } else {
        BrowserBackend::Canvas2dSoftware
    }
}

/// Enforces the browser backdrop parity policy (always in-app canvas sampling or
/// optional CSS `backdrop-filter`, never OS wallpaper capture).
#[must_use]
pub const fn browser_backdrop_policy(css_backdrop_filter: bool) -> BackdropSource {
    if css_backdrop_filter {
        BackdropSource::CssBackdropFilter
    } else {
        BackdropSource::InApp
    }
}

/// Cached `GPURenderBundle` handle for a static UI layer keyed by paint generation hash
/// and surface geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderBundleCache {
    bundle_id: Option<u64>,
    layer_hash: u64,
    width: u32,
    height: u32,
    dpi_bits: u32,
}

impl Default for RenderBundleCache {
    fn default() -> Self {
        Self::new()
    }
}

impl RenderBundleCache {
    /// Creates an empty [`RenderBundleCache`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bundle_id: None,
            layer_hash: 0,
            width: 0,
            height: 0,
            dpi_bits: 0,
        }
    }

    /// Returns the cached `GPURenderBundle` identifier if the layer hash, dimensions,
    /// and DPI scale all match.
    #[must_use]
    pub const fn lookup(
        &self,
        layer_hash: u64,
        width: u32,
        height: u32,
        dpi_scale: f32,
    ) -> Option<u64> {
        let dpi_bits = dpi_scale.to_bits();
        if self.layer_hash == layer_hash
            && self.width == width
            && self.height == height
            && self.dpi_bits == dpi_bits
        {
            self.bundle_id
        } else {
            None
        }
    }

    /// Stores a newly recorded `GPURenderBundle` handle for the current layer state.
    pub const fn store(
        &mut self,
        bundle_id: u64,
        layer_hash: u64,
        width: u32,
        height: u32,
        dpi_scale: f32,
    ) {
        self.bundle_id = Some(bundle_id);
        self.layer_hash = layer_hash;
        self.width = width;
        self.height = height;
        self.dpi_bits = dpi_scale.to_bits();
    }

    /// Invalidates the cached bundle (e.g. on `DIRTY_PAINT`, resize, or device loss).
    pub const fn invalidate(&mut self) {
        self.bundle_id = None;
        self.layer_hash = 0;
        self.width = 0;
        self.height = 0;
        self.dpi_bits = 0;
    }
}

/// Extracts and SHA-256-verifies a `WGSL_1_0` shader stage payload from a `.duishader` bundle.
///
/// # Errors
///
/// Returns [`DiamUiError::InvalidShaderBundle`] if verification fails or the target stage is missing.
pub fn extract_wgsl_payload(bundle: &[u8], stage: ShaderStage) -> Result<&[u8], DiamUiError> {
    extract_target_payload(bundle, ShaderTarget::Wgsl10, stage)
}

/// Extracts and SHA-256-verifies a `GLSL_ES_300` shader stage payload from a `.duishader` bundle.
///
/// # Errors
///
/// Returns [`DiamUiError::InvalidShaderBundle`] if verification fails or the target stage is missing.
pub fn extract_glsl_es300_payload(bundle: &[u8], stage: ShaderStage) -> Result<&[u8], DiamUiError> {
    extract_target_payload(bundle, ShaderTarget::GlslEs300, stage)
}

fn extract_target_payload(
    bundle: &[u8],
    target: ShaderTarget,
    stage: ShaderStage,
) -> Result<&[u8], DiamUiError> {
    let parsed = parse_and_verify_shader_bundle(bundle)?;
    for entry in &parsed.entries {
        if entry.target == target && entry.stage == stage {
            return parsed
                .entry_bytes(entry)
                .ok_or(DiamUiError::InvalidShaderBundle);
        }
    }
    Err(DiamUiError::InvalidShaderBundle)
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation)]
mod tests {
    use super::{
        BrowserBackend, RenderBundleCache, browser_backdrop_policy, extract_glsl_es300_payload,
        extract_wgsl_payload, select_browser_backend,
    };
    use diam_ui_core::integrity::{
        SHADER_BUNDLE_MAGIC, SHADER_BUNDLE_VERSION, ShaderStage, ShaderTarget, sha256,
    };
    use diam_ui_hal::wasm::BackdropSource;

    fn build_test_bundle(entries: &[(u32, ShaderTarget, ShaderStage, &[u8])]) -> Vec<u8> {
        let header_len = 48usize;
        let table_len = entries.len() * 24;
        let mut payload = Vec::with_capacity(table_len);
        let mut data_bytes = Vec::new();
        let mut cursor = (header_len + table_len) as u64;

        for (shader_id, target, stage, bytes) in entries {
            payload.extend_from_slice(&shader_id.to_le_bytes());
            payload.extend_from_slice(&(*target as u16).to_le_bytes());
            payload.extend_from_slice(&(*stage as u16).to_le_bytes());
            payload.extend_from_slice(&cursor.to_le_bytes());
            payload.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            data_bytes.extend_from_slice(bytes);
            cursor += bytes.len() as u64;
        }
        payload.extend_from_slice(&data_bytes);

        let digest = sha256(&payload);
        let total_len = (header_len + payload.len()) as u64;
        let mut out = Vec::with_capacity(header_len + payload.len());
        out.extend_from_slice(&SHADER_BUNDLE_MAGIC);
        out.extend_from_slice(&SHADER_BUNDLE_VERSION.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&total_len.to_le_bytes());
        out.extend_from_slice(&digest);
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn browser_backend_fallback_ladder() {
        assert_eq!(select_browser_backend(true, true), BrowserBackend::WebGpu);
        assert_eq!(select_browser_backend(true, false), BrowserBackend::WebGpu);
        assert_eq!(select_browser_backend(false, true), BrowserBackend::WebGl2);
        assert_eq!(
            select_browser_backend(false, false),
            BrowserBackend::Canvas2dSoftware
        );
        assert_eq!(browser_backdrop_policy(false), BackdropSource::InApp);
        assert_eq!(
            browser_backdrop_policy(true),
            BackdropSource::CssBackdropFilter
        );
    }

    #[test]
    fn render_bundle_cache_hits_and_invalidates() {
        let mut cache = RenderBundleCache::new();
        assert_eq!(cache.lookup(0xABCD, 1280, 720, 2.0), None);
        cache.store(42, 0xABCD, 1280, 720, 2.0);
        assert_eq!(cache.lookup(0xABCD, 1280, 720, 2.0), Some(42));
        assert_eq!(cache.lookup(0xABCE, 1280, 720, 2.0), None);
        assert_eq!(cache.lookup(0xABCD, 800, 600, 2.0), None);
        assert_eq!(cache.lookup(0xABCD, 1280, 720, 1.0), None);
        cache.invalidate();
        assert_eq!(cache.lookup(0xABCD, 1280, 720, 2.0), None);
    }

    #[test]
    fn extracts_wgsl_and_glsl_es300_payloads() {
        let wgsl = b"@fragment fn main() -> @location(0) vec4<f32> { return vec4(1.0); }";
        let glsl = b"#version 300 es\nvoid main() {}";
        let bundle = build_test_bundle(&[
            (1, ShaderTarget::Wgsl10, ShaderStage::Fragment, wgsl),
            (2, ShaderTarget::GlslEs300, ShaderStage::Vertex, glsl),
        ]);
        assert_eq!(
            extract_wgsl_payload(&bundle, ShaderStage::Fragment),
            Ok(wgsl.as_slice())
        );
        assert_eq!(
            extract_glsl_es300_payload(&bundle, ShaderStage::Vertex),
            Ok(glsl.as_slice())
        );
        assert!(extract_wgsl_payload(&bundle, ShaderStage::Compute).is_err());
    }
}