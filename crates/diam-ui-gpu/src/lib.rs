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

//! Adaptive `HardwareTier` GPU renderer, P95 frame-time governor, scene optimizer,
//! and Vulkan 1.4/1.1 dynamic-rendering backend for `diam-ui`.

use diam_ui_core::cull::TileGrid;
use diam_ui_core::error::DiamUiError;
use diam_ui_core::geometry::{Color, Rect};
use diam_ui_core::gpu_types::{GlyphInstance, UiInstance};
use diam_ui_core::integrity::{ShaderBundle, parse_and_verify_shader_bundle};
use diam_ui_sw::Framebuffer;
use diam_ui_sw::raster::draw_rounded_rect;

/// Embedded SHA-256-verified default `.duishader` bundle containing SPIR-V 1.6 modules.
pub const DEFAULT_SHADER_BUNDLE: &[u8] = include_bytes!("../assets/default.duishader");

/// Parses and cryptographically verifies [`DEFAULT_SHADER_BUNDLE`].
///
/// # Errors
///
/// Returns [`DiamUiError::InvalidShaderBundle`] if the embedded asset fails SHA-256 verification.
pub fn load_default_shader_bundle() -> Result<ShaderBundle<'static>, DiamUiError> {
    parse_and_verify_shader_bundle(DEFAULT_SHADER_BUNDLE)
}

pub mod governor;
pub mod metal;
pub mod optimizer;
pub mod tier;
pub mod vulkan;
pub mod webgpu;

pub use governor::{BlurQuality, FrameGovernor};
pub use optimizer::{HollowRimSplit, OptimizedFrame, SceneOptimizer};
pub use tier::{GpuCapabilities, HardwareTier};
pub use vulkan::{VulkanBackend, VulkanLoader, load_pipeline_cache, save_pipeline_cache};

/// Split branch-free GPU pipeline kinds matching Specification Section 5.8.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PipelineKind {
    /// Early-Z opaque solid rounded rectangles.
    OpaqueSolid,
    /// Flat 4-layer Fluent 2 Acrylic panels.
    AcrylicFlat,
    /// Hollow-rim refractive Liquid Glass edges.
    LiquidGlassRim,
    /// Compact 24-byte `R8` atlas glyphs.
    Glyphs,
}

/// CPU-accessible target surface descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelSurface {
    /// Surface width in physical pixels.
    pub width: u32,
    /// Surface height in physical pixels.
    pub height: u32,
    /// Active swapchain image index.
    pub swapchain_image: usize,
}

/// Per-frame GPU upload packet containing ABI-locked instance buffers.
#[derive(Clone, Debug, Default)]
pub struct FramePacket {
    /// Surface dimensions and swapchain index.
    pub width: u32,
    /// Surface height in physical pixels.
    pub height: u32,
    /// Active swapchain image index.
    pub swapchain_image: usize,
    /// 96-byte panel instances.
    pub instances: Vec<UiInstance>,
    /// 24-byte glyph instances.
    pub glyphs: Vec<GlyphInstance>,
}

/// Telemetry returned after submitting a frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameStats {
    /// GPU or rasterizer frame duration in milliseconds.
    pub frame_ms: f32,
    /// Number of opaque panels culled by front-to-back occluder rejection.
    pub culled_instances: usize,
    /// Number of dirty `32×32` tiles damaged this frame.
    pub dirty_tiles: usize,
    /// `true` if a `VK_ERROR_DEVICE_LOST` recovery occurred.
    pub device_recovered: bool,
}

/// Backend contract implemented by Vulkan, Metal, WebGPU, and CPU software renderers.
pub trait RenderBackend {
    /// Returns the classified [`HardwareTier`] for the active adapter.
    fn hardware_tier(&self) -> HardwareTier;

    /// Resizes swapchain/render targets for the given physical dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::CapacityExceeded`] or [`DiamUiError::DeviceLost`] on failure.
    fn resize(&mut self, width: u32, height: u32) -> Result<(), DiamUiError>;

    /// Renders and presents one [`FramePacket`].
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::DeviceLost`] or [`DiamUiError::InvalidSwapchainIndex`] on failure.
    fn render_frame(&mut self, packet: &FramePacket) -> Result<FrameStats, DiamUiError>;
}

/// Deterministic CPU software renderer implementing [`RenderBackend`] using `diam-ui-sw`,
/// `SceneOptimizer`, `TileGrid`, and `FrameGovernor`.
pub struct SoftwareBackend {
    fb: Framebuffer,
    optimizer: SceneOptimizer,
    tiles: TileGrid,
    governor: FrameGovernor,
    dirty_scratch: Vec<diam_ui_core::cull::TileCoord>,
    glyph_atlas: Vec<u8>,
}

const SW_ATLAS_DIM: usize = 2048;

impl SoftwareBackend {
    /// Creates a new software backend for the given initial dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::CapacityExceeded`] if the framebuffer or tile grid overflows.
    pub fn new(width: u32, height: u32) -> Result<Self, DiamUiError> {
        let w = width.max(1);
        let h = height.max(1);
        let mut glyph_atlas = vec![0_u8; SW_ATLAS_DIM * SW_ATLAS_DIM];
        diam_ui_text::fill_builtin_atlas_r8(&mut glyph_atlas, SW_ATLAS_DIM);
        Ok(Self {
            fb: Framebuffer::new(w, h)?,
            optimizer: SceneOptimizer::new(),
            tiles: TileGrid::new(w, h, 2)?,
            governor: FrameGovernor::new(16.666),
            dirty_scratch: Vec::new(),
            glyph_atlas,
        })
    }

    /// Returns the most recently rendered sRGB `RGBA8` pixel buffer for window presentation.
    #[must_use]
    pub fn to_srgb_rgba8(&self) -> Vec<u8> {
        self.fb.to_srgb_rgba8()
    }
}

impl RenderBackend for SoftwareBackend {
    fn hardware_tier(&self) -> HardwareTier {
        HardwareTier::Tier3SoftwareSW
    }

    fn resize(&mut self, width: u32, height: u32) -> Result<(), DiamUiError> {
        let w = width.max(1);
        let h = height.max(1);
        self.fb = Framebuffer::new(w, h)?;
        self.tiles = TileGrid::new(w, h, 2)?;
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn render_frame(&mut self, packet: &FramePacket) -> Result<FrameStats, DiamUiError> {
        if packet.width > 0
            && packet.height > 0
            && (packet.width != self.fb.width() || packet.height != self.fb.height())
        {
            self.resize(packet.width, packet.height)?;
        }

        let start = std::time::Instant::now();
        let optimized = self.optimizer.optimize(&packet.instances);
        self.tiles.begin_frame();
        self.fb.clear(Color::new(0.08, 0.09, 0.12, 1.0));

        for (idx, inst) in optimized.opaque.iter().enumerate() {
            let rect = Rect::new(
                inst.bounds[0],
                inst.bounds[1],
                inst.bounds[2],
                inst.bounds[3],
            );
            let hash = u64::try_from(idx)
                .unwrap_or(0)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ u64::from(inst.depth_and_rim);
            self.tiles.record_instance(rect, hash);
            draw_rounded_rect(
                &mut self.fb,
                rect,
                inst.corner_radii[0],
                Color::new(
                    inst.tint_rgba[0],
                    inst.tint_rgba[1],
                    inst.tint_rgba[2],
                    inst.tint_rgba[3],
                ),
            );
        }

        // Blit R8 glyphs from the built-in 3-band bitmap atlas using bounds-checked coordinates.
        for g in &packet.glyphs {
            if !g.pos_xy[0].is_finite() || !g.pos_xy[1].is_finite() {
                continue;
            }
            let (quad_w, quad_h) = g.size_wh();
            if quad_w == 0 || quad_h == 0 {
                continue;
            }
            let gw = usize::from(quad_w);
            let gh = usize::from(quad_h);
            let (atlas_x, atlas_y) = g.atlas_xy();
            let (atlas_w, atlas_h) = g.atlas_wh();
            let ax = usize::from(atlas_x);
            let ay = usize::from(atlas_y);
            let cell_w = usize::from(atlas_w);
            let cell_h = usize::from(atlas_h);
            let [cr, cg, cb, ca] = g.color_rgba8.to_le_bytes();
            let color = Color::new(
                f32::from(cr) / 255.0,
                f32::from(cg) / 255.0,
                f32::from(cb) / 255.0,
                f32::from(ca) / 255.0,
            );
            #[allow(clippy::cast_possible_truncation)]
            let dst_x = g.pos_xy[0].clamp(-1.0e7, 1.0e7) as i32;
            #[allow(clippy::cast_possible_truncation)]
            let dst_y = g.pos_xy[1].clamp(-1.0e7, 1.0e7) as i32;
            let mut coverage = Vec::with_capacity(gw.saturating_mul(gh));
            let dst_cols = gw.max(1);
            let dst_rows = gh.max(1);
            for row in 0..gh {
                let src_y = row.saturating_mul(cell_h) / dst_rows;
                let ay_row = ay.saturating_add(src_y);
                for col in 0..gw {
                    let src_x = col.saturating_mul(cell_w) / dst_cols;
                    let ax_col = ax.saturating_add(src_x);
                    let cov = if ay_row < SW_ATLAS_DIM && ax_col < SW_ATLAS_DIM {
                        let off = ay_row.saturating_mul(SW_ATLAS_DIM).saturating_add(ax_col);
                        self.glyph_atlas.get(off).copied().unwrap_or(0)
                    } else {
                        0
                    };
                    coverage.push(cov);
                }
            }
            diam_ui_sw::blit_glyph_r8(
                &mut self.fb,
                dst_x,
                dst_y,
                u32::from(quad_w),
                u32::from(quad_h),
                &coverage,
                color,
            );
        }

        let img = packet.swapchain_image % 2;
        self.tiles.diff_dirty_tiles(img, &mut self.dirty_scratch)?;
        #[allow(clippy::cast_possible_truncation)]
        let frame_ms = start.elapsed().as_secs_f32() * 1000.0;
        let _ = self
            .governor
            .record_frame(frame_ms, diam_ui_hal::PowerState::Ac);

        Ok(FrameStats {
            frame_ms,
            culled_instances: optimized.culled_count,
            dirty_tiles: self.dirty_scratch.len(),
            device_recovered: false,
        })
    }
}

enum ActiveBackend {
    Vulkan(Box<VulkanBackend>),
    #[cfg(target_os = "macos")]
    Metal(Box<metal::MetalBackend>),
    Software(Box<SoftwareBackend>),
}

/// Active graphics context selecting Vulkan when available or automatic `diam-ui-sw` fallback.
pub struct GpuContext {
    /// Verified embedded shader bundle.
    pub shader_entries: usize,
    /// `true` when the system Vulkan loader is present and passed probe.
    pub vulkan_available: bool,
    backend: ActiveBackend,
}

impl GpuContext {
    /// Initializes a headless [`GpuContext`], verifying [`DEFAULT_SHADER_BUNDLE`] and probing Vulkan.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::InvalidShaderBundle`] if the embedded bundle is corrupt, or
    /// [`DiamUiError::PlatformInitFailed`] if Vulkan is unavailable and `allow_fallback` is `false`.
    pub fn new(width: u32, height: u32, allow_fallback: bool) -> Result<Self, DiamUiError> {
        Self::new_with_handle(
            width,
            height,
            diam_ui_hal::NativeWindowHandle::Headless,
            allow_fallback,
        )
    }

    /// Initializes a [`GpuContext`] bound to `handle`, attempting [`VulkanBackend`] first
    /// when a native window handle and Vulkan ICD are available, falling back cleanly to
    /// [`SoftwareBackend`] when `allow_fallback` is `true`.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::InvalidShaderBundle`] if the embedded bundle is corrupt, or
    /// [`DiamUiError::PlatformInitFailed`] if Vulkan fails and `allow_fallback` is `false`.
    pub fn new_with_handle(
        width: u32,
        height: u32,
        handle: diam_ui_hal::NativeWindowHandle,
        allow_fallback: bool,
    ) -> Result<Self, DiamUiError> {
        let bundle = load_default_shader_bundle()?;
        #[cfg(target_os = "macos")]
        {
            if !matches!(handle, diam_ui_hal::NativeWindowHandle::Headless) {
                match metal::MetalBackend::new(width, height, handle) {
                    Ok(mtl) => {
                        return Ok(Self {
                            shader_entries: bundle.entries.len(),
                            vulkan_available: false,
                            backend: ActiveBackend::Metal(Box::new(mtl)),
                        });
                    }
                    Err(err) if !allow_fallback => return Err(err),
                    Err(_) => {}
                }
            }
        }
        let loader = VulkanLoader::probe();
        if loader.available && !matches!(handle, diam_ui_hal::NativeWindowHandle::Headless) {
            match VulkanBackend::new(width, height, handle) {
                Ok(vk) => {
                    return Ok(Self {
                        shader_entries: bundle.entries.len(),
                        vulkan_available: true,
                        backend: ActiveBackend::Vulkan(Box::new(vk)),
                    });
                }
                Err(err) if !allow_fallback => return Err(err),
                Err(_) => {}
            }
        } else if !loader.available && !allow_fallback {
            return Err(DiamUiError::PlatformInitFailed);
        }
        Ok(Self {
            shader_entries: bundle.entries.len(),
            vulkan_available: loader.available,
            backend: ActiveBackend::Software(Box::new(SoftwareBackend::new(width, height)?)),
        })
    }

    /// Returns the rendered sRGB `RGBA8` buffer when running on [`SoftwareBackend`].
    #[must_use]
    pub fn software_rgba8(&self) -> Option<Vec<u8>> {
        match &self.backend {
            ActiveBackend::Software(sw) => Some(sw.to_srgb_rgba8()),
            ActiveBackend::Vulkan(_) => None,
            #[cfg(target_os = "macos")]
            ActiveBackend::Metal(_) => None,
        }
    }
}

impl RenderBackend for GpuContext {
    fn hardware_tier(&self) -> HardwareTier {
        match &self.backend {
            ActiveBackend::Vulkan(vk) => vk.hardware_tier(),
            #[cfg(target_os = "macos")]
            ActiveBackend::Metal(mtl) => mtl.hardware_tier(),
            ActiveBackend::Software(sw) => sw.hardware_tier(),
        }
    }

    fn resize(&mut self, width: u32, height: u32) -> Result<(), DiamUiError> {
        match &mut self.backend {
            ActiveBackend::Vulkan(vk) => vk.resize(width, height),
            #[cfg(target_os = "macos")]
            ActiveBackend::Metal(mtl) => mtl.resize(width, height),
            ActiveBackend::Software(sw) => sw.resize(width, height),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn render_frame(&mut self, packet: &FramePacket) -> Result<FrameStats, DiamUiError> {
        match &mut self.backend {
            ActiveBackend::Vulkan(vk) => vk.render_frame(packet),
            #[cfg(target_os = "macos")]
            ActiveBackend::Metal(mtl) => mtl.render_frame(packet),
            ActiveBackend::Software(sw) => sw.render_frame(packet),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::{FramePacket, RenderBackend, SoftwareBackend};

    #[test]
    fn software_backend_renders_all_three_glyph_bands() {
        let mut sw = SoftwareBackend::new(320, 200).unwrap();
        let mut glyphs = Vec::new();
        diam_ui_text::emit_text_glyphs("AV", 10.0, 10.0, 0.8, 0xFFFF_FFFF, &mut glyphs);
        diam_ui_text::emit_text_glyphs("AV", 10.0, 60.0, 1.0, 0xFFFF_FFFF, &mut glyphs);
        diam_ui_text::emit_text_glyphs("AV", 10.0, 120.0, 1.35, 0xFFFF_FFFF, &mut glyphs);
        let packet = FramePacket {
            width: 320,
            height: 200,
            swapchain_image: 0,
            instances: Vec::new(),
            glyphs,
        };
        let _stats = sw.render_frame(&packet).unwrap();
        let rgba = sw.to_srgb_rgba8();
        let mut distinct = std::collections::HashSet::new();
        for chunk in rgba.as_chunks::<4>().0 {
            distinct.insert(*chunk);
        }
        assert!(distinct.len() > 1);
    }

    #[test]
    fn software_backend_clips_negative_and_oob_atlas_glyphs() {
        use diam_ui_core::gpu_types::GlyphInstance;
        let mut sw = SoftwareBackend::new(64, 64).unwrap();
        let glyphs = vec![
            GlyphInstance {
                pos_xy: [-100.0, -100.0],
                size_wh_packed: GlyphInstance::pack_u16_pair(32, 36),
                atlas_xy_packed: GlyphInstance::pack_u16_pair(0, 512),
                color_rgba8: 0xFFFF_FFFF,
                clip_and_depth: GlyphInstance::pack_band_tag(GlyphInstance::BAND_TAG_BODY),
            },
            GlyphInstance {
                pos_xy: [8.0, 8.0],
                size_wh_packed: GlyphInstance::pack_u16_pair(32, 36),
                atlas_xy_packed: GlyphInstance::pack_u16_pair(4096, 4096),
                color_rgba8: 0xFFFF_FFFF,
                clip_and_depth: GlyphInstance::pack_band_tag(GlyphInstance::BAND_TAG_BODY),
            },
        ];
        let packet = FramePacket {
            width: 64,
            height: 64,
            swapchain_image: 0,
            instances: Vec::new(),
            glyphs,
        };
        let _stats = sw.render_frame(&packet).unwrap();
        let rgba = sw.to_srgb_rgba8();
        let mut distinct = std::collections::HashSet::new();
        for chunk in rgba.as_chunks::<4>().0 {
            distinct.insert(*chunk);
        }
        assert_eq!(distinct.len(), 1);
    }
}