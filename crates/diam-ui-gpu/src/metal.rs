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

//! Metal 4 / Metal 3 backend capability selection, `MTLFence` frame-ring
//! synchronization, TBDR `MTLStorageModeMemoryless` policy, and `MSL 4.0`
//! `.duishader` payload extraction.

use diam_ui_core::error::DiamUiError;
use diam_ui_core::integrity::{ShaderStage, ShaderTarget, parse_and_verify_shader_bundle};

/// Selected Metal command submission generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalGeneration {
    /// Metal 4 (`MTL4CommandQueue`, `MTL4CommandAllocator`, `MTL4ArgumentTable`, `MTLResidencySet`).
    Metal4,
    /// Metal 3 fallback (`MTLCommandQueue`).
    Metal3,
}

/// Capabilities probed from the active Metal device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct MetalCapabilities {
    /// Supports `MTL4CommandQueue` and explicit command allocators.
    pub supports_metal4_command_queue: bool,
    /// Supports `MTL4ArgumentTable` and `MTLResidencySet`.
    pub supports_residency_set: bool,
    /// Supports `MTLFence` synchronization to avoid windowed barrier flicker.
    pub supports_mtlfence: bool,
    /// Unified TBDR GPU supporting `MTLStorageModeMemoryless` tile attachments.
    pub is_apple_tbdr: bool,
}

/// Selects Metal 4 when all required Metal 4 primitives are present, otherwise Metal 3.
#[must_use]
pub const fn select_metal_generation(caps: MetalCapabilities) -> MetalGeneration {
    if caps.supports_metal4_command_queue && caps.supports_residency_set {
        MetalGeneration::Metal4
    } else {
        MetalGeneration::Metal3
    }
}

/// Storage mode selected for transient render attachments on Metal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalAttachmentStorage {
    /// `MTLStorageModeMemoryless` for zero-bandwidth TBDR tile-resident targets.
    Memoryless,
    /// `MTLStorageModePrivate` for discrete GPUs or persistent targets.
    Private,
}

/// Chooses the attachment storage mode for transient depth and blur targets.
#[must_use]
pub const fn select_attachment_storage(
    caps: MetalCapabilities,
    is_transient: bool,
) -> MetalAttachmentStorage {
    if caps.is_apple_tbdr && is_transient {
        MetalAttachmentStorage::Memoryless
    } else {
        MetalAttachmentStorage::Private
    }
}

/// Tracks `MTLFence` signaling across a bounded triple-buffered frame ring.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FenceRing {
    signaled_values: [u64; 3],
    cursor: usize,
    next_value: u64,
}

impl Default for FenceRing {
    fn default() -> Self {
        Self::new()
    }
}

impl FenceRing {
    /// Creates an empty 3-slot `MTLFence` frame ring.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            signaled_values: [0; 3],
            cursor: 0,
            next_value: 1,
        }
    }

    /// Returns the fence value that the host must wait for before reusing the current slot.
    #[must_use]
    pub fn wait_value(&self) -> u64 {
        self.signaled_values.get(self.cursor).copied().unwrap_or(0)
    }

    /// Advances the ring by signaling the current slot and moving to the next frame slot.
    pub fn signal_and_advance(&mut self) -> u64 {
        let value = self.next_value;
        self.next_value = self.next_value.saturating_add(1);
        if let Some(slot) = self.signaled_values.get_mut(self.cursor) {
            *slot = value;
        }
        self.cursor = (self.cursor + 1) % self.signaled_values.len();
        value
    }

    /// Returns the active frame-ring slot index (`0..3`).
    #[must_use]
    pub const fn current_slot(&self) -> usize {
        self.cursor
    }
}

/// Extracts and SHA-256-verifies an `MSL 4.0` shader stage payload from a `.duishader` bundle.
///
/// # Errors
///
/// Returns [`DiamUiError::InvalidShaderBundle`] if verification fails or the target stage is missing.
pub fn extract_msl4_payload(bundle: &[u8], stage: ShaderStage) -> Result<&[u8], DiamUiError> {
    let parsed = parse_and_verify_shader_bundle(bundle)?;
    for entry in &parsed.entries {
        if entry.target == ShaderTarget::Msl40 && entry.stage == stage {
            return parsed
                .entry_bytes(entry)
                .ok_or(DiamUiError::InvalidShaderBundle);
        }
    }
    Err(DiamUiError::InvalidShaderBundle)
}

#[cfg(test)]
mod tests {
    use super::{
        FenceRing, MetalAttachmentStorage, MetalCapabilities, MetalGeneration,
        select_attachment_storage, select_metal_generation,
    };

    #[test]
    fn metal4_vs_metal3_selection() {
        let m4 = MetalCapabilities {
            supports_metal4_command_queue: true,
            supports_residency_set: true,
            supports_mtlfence: true,
            is_apple_tbdr: true,
        };
        assert_eq!(select_metal_generation(m4), MetalGeneration::Metal4);
        assert_eq!(
            select_attachment_storage(m4, true),
            MetalAttachmentStorage::Memoryless
        );
        assert_eq!(
            select_attachment_storage(m4, false),
            MetalAttachmentStorage::Private
        );

        let m3 = MetalCapabilities {
            supports_metal4_command_queue: false,
            supports_residency_set: true,
            supports_mtlfence: true,
            is_apple_tbdr: false,
        };
        assert_eq!(select_metal_generation(m3), MetalGeneration::Metal3);
        assert_eq!(
            select_attachment_storage(m3, true),
            MetalAttachmentStorage::Private
        );
    }

    #[test]
    fn fence_ring_transitions_through_all_three_slots() {
        let mut ring = FenceRing::new();
        assert_eq!(ring.current_slot(), 0);
        assert_eq!(ring.wait_value(), 0);
        assert_eq!(ring.signal_and_advance(), 1);
        assert_eq!(ring.current_slot(), 1);
        assert_eq!(ring.signal_and_advance(), 2);
        assert_eq!(ring.signal_and_advance(), 3);
        assert_eq!(ring.current_slot(), 0);
        assert_eq!(ring.wait_value(), 1);
    }
}