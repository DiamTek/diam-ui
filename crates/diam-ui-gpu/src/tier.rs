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

//! Adaptive 4-tier GPU hardware classification.

/// Adaptive hardware performance tier driving shader quality, blur resolution, and caches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HardwareTier {
    /// Discrete high-bandwidth GPU with dedicated VRAM / `ReBAR`.
    Tier0DiscreteUltra,
    /// Modern unified-memory integrated GPU (Apple Silicon, AMD RDNA, Intel Arc/Xe).
    Tier1ModernUma,
    /// Low-bandwidth legacy or budget integrated GPU.
    Tier2PotatoIGPU,
    /// Deterministic CPU software fallback (`diam-ui-sw`).
    Tier3SoftwareSW,
}

/// Adapter capability snapshot used to classify [`HardwareTier`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct GpuCapabilities {
    /// `true` when the adapter is a discrete GPU (`VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU`).
    pub is_discrete: bool,
    /// `true` when the adapter uses unified memory architecture (UMA).
    pub is_uma: bool,
    /// `true` when Resizable BAR / full host-visible device-local heap is available.
    pub has_rebar: bool,
    /// Available device-local VRAM budget in mebibytes (`VK_EXT_memory_budget`).
    pub vram_budget_mib: u64,
    /// `true` when hardware dynamic rendering is supported.
    pub supports_dynamic_rendering: bool,
    /// `true` when this is a software rasterizer fallback.
    pub is_software: bool,
}

impl HardwareTier {
    /// Classifies an adapter's [`GpuCapabilities`] into the appropriate [`HardwareTier`].
    #[must_use]
    pub const fn classify(caps: GpuCapabilities) -> Self {
        if caps.is_software || !caps.supports_dynamic_rendering {
            Self::Tier3SoftwareSW
        } else if caps.is_discrete && caps.vram_budget_mib >= 2_048 {
            Self::Tier0DiscreteUltra
        } else if caps.is_uma && caps.vram_budget_mib >= 1_024 {
            Self::Tier1ModernUma
        } else {
            Self::Tier2PotatoIGPU
        }
    }

    /// Returns the default Dual-Kawase blur downsample divisor for this tier.
    #[must_use]
    pub const fn default_blur_divisor(self) -> u32 {
        match self {
            Self::Tier0DiscreteUltra => 2,
            Self::Tier1ModernUma => 4,
            Self::Tier2PotatoIGPU | Self::Tier3SoftwareSW => 8,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{GpuCapabilities, HardwareTier};

    #[test]
    fn classifies_discrete_uma_potato_and_software() {
        assert_eq!(
            HardwareTier::classify(GpuCapabilities {
                is_discrete: true,
                is_uma: false,
                has_rebar: true,
                vram_budget_mib: 8192,
                supports_dynamic_rendering: true,
                is_software: false,
            }),
            HardwareTier::Tier0DiscreteUltra
        );
        assert_eq!(
            HardwareTier::classify(GpuCapabilities {
                is_discrete: false,
                is_uma: true,
                has_rebar: true,
                vram_budget_mib: 4096,
                supports_dynamic_rendering: true,
                is_software: false,
            }),
            HardwareTier::Tier1ModernUma
        );
        assert_eq!(
            HardwareTier::classify(GpuCapabilities {
                is_discrete: false,
                is_uma: true,
                has_rebar: false,
                vram_budget_mib: 512,
                supports_dynamic_rendering: true,
                is_software: false,
            }),
            HardwareTier::Tier2PotatoIGPU
        );
        assert_eq!(
            HardwareTier::classify(GpuCapabilities {
                is_discrete: false,
                is_uma: false,
                has_rebar: false,
                vram_budget_mib: 0,
                supports_dynamic_rendering: false,
                is_software: true,
            }),
            HardwareTier::Tier3SoftwareSW
        );
    }
}