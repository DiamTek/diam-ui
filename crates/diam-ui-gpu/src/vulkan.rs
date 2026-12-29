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
// along with this program.  If not, see https://www.gnu.org/licenses/.

//! Dynamic Vulkan 1.4/1.1 loader (`vulkan-1.dll` / `libvulkan.so.1`), atomic
//! CRC32C-verified `VkPipelineCache` persistence, and real `VulkanBackend`
//! swapchain + `vkCmdBeginRendering` submission.

use core::ffi::{c_char, c_void};
use core::mem;
use core::ptr;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use diam_ui_core::error::DiamUiError;
use diam_ui_core::integrity::crc32c;
use diam_ui_hal::NativeWindowHandle;

use crate::{FramePacket, FrameStats, HardwareTier, RenderBackend, load_default_shader_bundle};

/// Required Vulkan extension name for Android native window presentation.
pub const VK_KHR_ANDROID_SURFACE_EXTENSION_NAME: &str = "VK_KHR_android_surface";
/// `VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT` used for TBDR transient attachments.
pub const VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT: u32 = 0x0000_0010;
/// `VK_FORMAT_R8_UNORM` used for the GPU glyph coverage atlas.
pub const VK_FORMAT_R8_UNORM: i32 = 9;
/// Push-constant block size (bytes) for the SDF rounded-rect / Liquid Glass pipeline.
pub const SDF_PUSH_CONSTANT_BYTES: u32 = 96;
/// Push-constant block size (bytes) for the textured `R8_UNORM` glyph quad pipeline.
pub const GLYPH_PUSH_CONSTANT_BYTES: u32 = 48;

/// Attachment load/store policy for Vulkan render passes on TBDR vs. immediate-mode GPUs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttachmentPolicy {
    /// Use `VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT` for transient targets.
    pub lazily_allocated: bool,
    /// Use `VK_ATTACHMENT_LOAD_OP_DONT_CARE` on render pass begin.
    pub load_op_dont_care: bool,
    /// Use `VK_ATTACHMENT_STORE_OP_DONT_CARE` on render pass end.
    pub store_op_dont_care: bool,
}

/// Selects TBDR memoryless attachment rules for transient depth and Dual-Kawase blur
/// targets on mobile/integrated tiers (`Tier1ModernUma` / `Tier2PotatoIGPU`).
#[must_use]
pub const fn select_tbdr_attachment_policy(
    tier: HardwareTier,
    is_tbdr: bool,
    is_transient: bool,
) -> AttachmentPolicy {
    let use_memoryless = is_tbdr
        && is_transient
        && matches!(
            tier,
            HardwareTier::Tier1ModernUma | HardwareTier::Tier2PotatoIGPU
        );
    AttachmentPolicy {
        lazily_allocated: use_memoryless,
        load_op_dont_care: use_memoryless,
        store_op_dont_care: use_memoryless,
    }
}

/// Returns `true` when Android surface extension should be enabled for the target OS.
#[must_use]
pub const fn requires_android_surface_extension() -> bool {
    cfg!(target_os = "android")
}

/// Minimal handle wrapping dynamic Vulkan loader availability.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VulkanLoader {
    /// `true` when the system Vulkan loader library (`vulkan-1.dll` / `libvulkan.so.1`) is present.
    pub available: bool,
}

impl VulkanLoader {
    /// Probes the host OS for the Vulkan loader library without statically linking it.
    #[must_use]
    pub fn probe() -> Self {
        #[cfg(target_os = "windows")]
        let available = diam_ui_hal::win32::can_load_library("vulkan-1.dll");
        #[cfg(any(target_os = "linux", target_os = "android"))]
        let available = {
            // SAFETY: Constant null-terminated library name passed to `dlopen`.
            let handle = unsafe { dlopen(c"libvulkan.so.1".as_ptr(), 1) };
            if handle.is_null() {
                false
            } else {
                // SAFETY: Valid handle returned by `dlopen`.
                let _ = unsafe { dlclose(handle) };
                true
            }
        };
        #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "android")))]
        let available = false;
        Self { available }
    }
}

/// Atomically persists a `VkPipelineCache` blob using write-to-`.tmp` + `sync_all` + rename,
/// prefixed with a 4-byte little-endian CRC32C checksum.
///
/// # Errors
///
/// Returns [`DiamUiError::PlatformInitFailed`] if any filesystem operation fails.
pub fn save_pipeline_cache(path: &Path, blob: &[u8]) -> Result<(), DiamUiError> {
    let checksum = crc32c(blob);
    let tmp_path = path.with_extension("tmp");
    let mut file = File::create(&tmp_path).map_err(|_| DiamUiError::PlatformInitFailed)?;
    file.write_all(&checksum.to_le_bytes())
        .map_err(|_| DiamUiError::PlatformInitFailed)?;
    file.write_all(blob)
        .map_err(|_| DiamUiError::PlatformInitFailed)?;
    file.sync_all()
        .map_err(|_| DiamUiError::PlatformInitFailed)?;
    drop(file);
    fs::rename(&tmp_path, path).map_err(|_| DiamUiError::PlatformInitFailed)?;
    Ok(())
}

/// Loads and CRC32C-verifies a persisted `VkPipelineCache` blob.
/// Returns `None` if the file is missing or corrupt.
#[must_use]
pub fn load_pipeline_cache(path: &Path) -> Option<Vec<u8>> {
    let bytes = fs::read(path).ok()?;
    let header = bytes.get(0..4)?;
    let expected = u32::from_le_bytes(<[u8; 4]>::try_from(header).ok()?);
    let payload = bytes.get(4..)?;
    if crc32c(payload) != expected {
        return None;
    }
    Some(payload.to_vec())
}

// ---------------------------------------------------------------------------
// Dynamic Vulkan 1.4/1.1 C ABI types, constants, and function pointers
// ---------------------------------------------------------------------------

type VkResult = i32;
type VkBool32 = u32;
type VkFlags = u32;
type VkInstance = *mut c_void;
type VkPhysicalDevice = *mut c_void;
type VkDevice = *mut c_void;
type VkQueue = *mut c_void;
type VkCommandBuffer = *mut c_void;
type VkSurfaceKHR = u64;
type VkSwapchainKHR = u64;
type VkImage = u64;
type VkImageView = u64;
type VkShaderModule = u64;
type VkPipelineCache = u64;
type VkPipelineLayout = u64;
type VkCommandPool = u64;
type VkSemaphore = u64;
type VkFence = u64;
type PfnVoid = Option<unsafe extern "system" fn()>;

const VK_SUCCESS: VkResult = 0;
const VK_SUBOPTIMAL_KHR: VkResult = 1_000_001_003;
const VK_ERROR_OUT_OF_DATE_KHR: VkResult = -1_000_001_004;
const VK_FALSE: VkBool32 = 0;
const VK_API_VERSION_1_3: u32 = (1 << 22) | (3 << 12);
const VK_API_VERSION_1_1: u32 = (1 << 22) | (1 << 12);

const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
const VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO: u32 = 9;
const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
const VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO: u32 = 15;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
const VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO: u32 = 17;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
const VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER: u32 = 45;
const VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR: u32 = 1_000_001_000;
const VK_STRUCTURE_TYPE_PRESENT_INFO_KHR: u32 = 1_000_001_001;
const VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR: u32 = 1_000_009_000;
const VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR: u32 = 1_000_006_000;
const VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR: u32 = 1_000_004_000;
const VK_STRUCTURE_TYPE_RENDERING_INFO: u32 = 1_000_044_000;
const VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO: u32 = 1_000_044_001;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES: u32 = 1_000_044_003;

const VK_QUEUE_GRAPHICS_BIT: u32 = 0x1;
const VK_FORMAT_B8G8R8A8_UNORM: i32 = 44;
const VK_COLOR_SPACE_SRGB_NONLINEAR_KHR: i32 = 0;
const VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT: u32 = 0x10;
const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;
const VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR: u32 = 0x1;
const VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR: u32 = 0x2;
const VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR: u32 = 0x4;
const VK_PRESENT_MODE_FIFO_KHR: u32 = 2;
const VK_IMAGE_VIEW_TYPE_2D: u32 = 1;
const VK_IMAGE_ASPECT_COLOR_BIT: u32 = 0x1;
const VK_COMPONENT_SWIZZLE_IDENTITY: u32 = 0;
const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: u32 = 0x2;
const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 0x1;
const VK_FENCE_CREATE_SIGNALED_BIT: u32 = 0x1;
const VK_IMAGE_LAYOUT_UNDEFINED: u32 = 0;
const VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL: u32 = 2;
const VK_IMAGE_LAYOUT_PRESENT_SRC_KHR: u32 = 1_000_001_002;
const VK_ATTACHMENT_LOAD_OP_CLEAR: u32 = 1;
const VK_ATTACHMENT_STORE_OP_STORE: u32 = 0;
const VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT: u32 = 0x400;
const VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: u32 = 0x2000;
const VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT: u32 = 0x100;
const VK_QUEUE_FAMILY_IGNORED: u32 = u32::MAX;
const VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR: u32 = 0x1;
const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
const VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: u32 = 1;
const MAX_FRAMES_IN_FLIGHT: usize = 2;

#[repr(C)]
struct VkApplicationInfo {
    s_type: u32,
    p_next: *const c_void,
    p_application_name: *const c_char,
    application_version: u32,
    p_engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    p_application_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
struct VkDeviceQueueCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    queue_family_index: u32,
    queue_count: u32,
    p_queue_priorities: *const f32,
}

#[repr(C)]
struct VkPhysicalDeviceDynamicRenderingFeatures {
    s_type: u32,
    p_next: *mut c_void,
    dynamic_rendering: VkBool32,
}

#[repr(C)]
struct VkDeviceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    queue_create_info_count: u32,
    p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
    p_enabled_features: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkExtent2D {
    width: u32,
    height: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkOffset2D {
    x: i32,
    y: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkRect2D {
    offset: VkOffset2D,
    extent: VkExtent2D,
}

#[repr(C)]
struct VkQueueFamilyProperties {
    queue_flags: VkFlags,
    queue_count: u32,
    timestamp_valid_bits: u32,
    min_image_transfer_granularity: [u32; 3],
}

#[repr(C)]
struct VkPhysicalDeviceProperties {
    api_version: u32,
    driver_version: u32,
    vendor_id: u32,
    device_id: u32,
    device_type: u32,
    device_name: [c_char; 256],
    pipeline_cache_uuid: [u8; 16],
    _limits_and_sparse: [u8; 560],
}

#[repr(C)]
struct VkWin32SurfaceCreateInfoKHR {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    hinstance: *mut c_void,
    hwnd: *mut c_void,
}

#[repr(C)]
struct VkWaylandSurfaceCreateInfoKHR {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    display: *mut c_void,
    surface: *mut c_void,
}

#[repr(C)]
struct VkXlibSurfaceCreateInfoKHR {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    dpy: *mut c_void,
    window: u64,
}

#[repr(C)]
struct VkSurfaceCapabilitiesKHR {
    min_image_count: u32,
    max_image_count: u32,
    current_extent: VkExtent2D,
    min_image_extent: VkExtent2D,
    max_image_extent: VkExtent2D,
    max_image_array_layers: u32,
    supported_transforms: VkFlags,
    current_transform: VkFlags,
    supported_composite_alpha: VkFlags,
    supported_usage_flags: VkFlags,
}

#[repr(C)]
struct VkSwapchainCreateInfoKHR {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    surface: VkSurfaceKHR,
    min_image_count: u32,
    image_format: i32,
    image_color_space: i32,
    image_extent: VkExtent2D,
    image_array_layers: u32,
    image_usage: VkFlags,
    image_sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: *const u32,
    pre_transform: u32,
    composite_alpha: u32,
    present_mode: u32,
    clipped: VkBool32,
    old_swapchain: VkSwapchainKHR,
}

#[repr(C)]
struct VkComponentMapping {
    r: u32,
    g: u32,
    b: u32,
    a: u32,
}

#[repr(C)]
struct VkImageSubresourceRange {
    aspect_mask: VkFlags,
    base_mip_level: u32,
    level_count: u32,
    base_array_layer: u32,
    layer_count: u32,
}

#[repr(C)]
struct VkImageViewCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    image: VkImage,
    view_type: u32,
    format: i32,
    components: VkComponentMapping,
    subresource_range: VkImageSubresourceRange,
}

#[repr(C)]
struct VkShaderModuleCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    code_size: usize,
    p_code: *const u32,
}

#[repr(C)]
struct VkPipelineCacheCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    initial_data_size: usize,
    p_initial_data: *const c_void,
}

#[repr(C)]
struct VkPipelineLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    set_layout_count: u32,
    p_set_layouts: *const u64,
    push_constant_range_count: u32,
    p_push_constant_ranges: *const c_void,
}

#[repr(C)]
struct VkCommandPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    queue_family_index: u32,
}

#[repr(C)]
struct VkCommandBufferAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    command_pool: VkCommandPool,
    level: u32,
    command_buffer_count: u32,
}

#[repr(C)]
struct VkCommandBufferBeginInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    p_inheritance_info: *const c_void,
}

#[repr(C)]
struct VkSemaphoreCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
}

#[repr(C)]
struct VkFenceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
}

#[repr(C)]
struct VkImageMemoryBarrier {
    s_type: u32,
    p_next: *const c_void,
    src_access_mask: VkFlags,
    dst_access_mask: VkFlags,
    old_layout: u32,
    new_layout: u32,
    src_queue_family_index: u32,
    dst_queue_family_index: u32,
    image: VkImage,
    subresource_range: VkImageSubresourceRange,
}

#[repr(C)]
struct VkClearValue {
    color: [f32; 4],
}

#[repr(C)]
struct VkRenderingAttachmentInfo {
    s_type: u32,
    p_next: *const c_void,
    image_view: VkImageView,
    image_layout: u32,
    resolve_mode: u32,
    resolve_image_view: VkImageView,
    resolve_image_layout: u32,
    load_op: u32,
    store_op: u32,
    clear_value: VkClearValue,
}

#[repr(C)]
struct VkRenderingInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    render_area: VkRect2D,
    layer_count: u32,
    view_mask: u32,
    color_attachment_count: u32,
    p_color_attachments: *const VkRenderingAttachmentInfo,
    p_depth_attachment: *const VkRenderingAttachmentInfo,
    p_stencil_attachment: *const VkRenderingAttachmentInfo,
}

#[repr(C)]
struct VkSubmitInfo {
    s_type: u32,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const VkSemaphore,
    p_wait_dst_stage_mask: *const VkFlags,
    command_buffer_count: u32,
    p_command_buffers: *const VkCommandBuffer,
    signal_semaphore_count: u32,
    p_signal_semaphores: *const VkSemaphore,
}

#[repr(C)]
struct VkPresentInfoKHR {
    s_type: u32,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const VkSemaphore,
    swapchain_count: u32,
    p_swapchains: *const VkSwapchainKHR,
    p_image_indices: *const u32,
    p_results: *mut VkResult,
}

type PfnGetInstanceProcAddr = unsafe extern "system" fn(VkInstance, *const c_char) -> PfnVoid;
type PfnCreateInstance = unsafe extern "system" fn(
    *const VkInstanceCreateInfo,
    *const c_void,
    *mut VkInstance,
) -> VkResult;
type PfnDestroyInstance = unsafe extern "system" fn(VkInstance, *const c_void);
type PfnEnumeratePhysicalDevices =
    unsafe extern "system" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
type PfnGetPhysicalDeviceProperties =
    unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties);
type PfnGetPhysicalDeviceQueueFamilyProperties =
    unsafe extern "system" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
type PfnCreateDevice = unsafe extern "system" fn(
    VkPhysicalDevice,
    *const VkDeviceCreateInfo,
    *const c_void,
    *mut VkDevice,
) -> VkResult;
type PfnDestroyDevice = unsafe extern "system" fn(VkDevice, *const c_void);
type PfnGetDeviceQueue = unsafe extern "system" fn(VkDevice, u32, u32, *mut VkQueue);
type PfnDeviceWaitIdle = unsafe extern "system" fn(VkDevice) -> VkResult;
type PfnDestroySurfaceKHR = unsafe extern "system" fn(VkInstance, VkSurfaceKHR, *const c_void);
type PfnGetPhysicalDeviceSurfaceCapabilitiesKHR = unsafe extern "system" fn(
    VkPhysicalDevice,
    VkSurfaceKHR,
    *mut VkSurfaceCapabilitiesKHR,
) -> VkResult;
type PfnCreateSwapchainKHR = unsafe extern "system" fn(
    VkDevice,
    *const VkSwapchainCreateInfoKHR,
    *const c_void,
    *mut VkSwapchainKHR,
) -> VkResult;
type PfnDestroySwapchainKHR = unsafe extern "system" fn(VkDevice, VkSwapchainKHR, *const c_void);
type PfnGetSwapchainImagesKHR =
    unsafe extern "system" fn(VkDevice, VkSwapchainKHR, *mut u32, *mut VkImage) -> VkResult;
type PfnAcquireNextImageKHR = unsafe extern "system" fn(
    VkDevice,
    VkSwapchainKHR,
    u64,
    VkSemaphore,
    VkFence,
    *mut u32,
) -> VkResult;
type PfnQueuePresentKHR = unsafe extern "system" fn(VkQueue, *const VkPresentInfoKHR) -> VkResult;
type PfnCreateImageView = unsafe extern "system" fn(
    VkDevice,
    *const VkImageViewCreateInfo,
    *const c_void,
    *mut VkImageView,
) -> VkResult;
type PfnDestroyImageView = unsafe extern "system" fn(VkDevice, VkImageView, *const c_void);
type PfnCreateShaderModule = unsafe extern "system" fn(
    VkDevice,
    *const VkShaderModuleCreateInfo,
    *const c_void,
    *mut VkShaderModule,
) -> VkResult;
type PfnDestroyShaderModule = unsafe extern "system" fn(VkDevice, VkShaderModule, *const c_void);
type PfnCreatePipelineCache = unsafe extern "system" fn(
    VkDevice,
    *const VkPipelineCacheCreateInfo,
    *const c_void,
    *mut VkPipelineCache,
) -> VkResult;
type PfnDestroyPipelineCache = unsafe extern "system" fn(VkDevice, VkPipelineCache, *const c_void);
type PfnCreatePipelineLayout = unsafe extern "system" fn(
    VkDevice,
    *const VkPipelineLayoutCreateInfo,
    *const c_void,
    *mut VkPipelineLayout,
) -> VkResult;
type PfnDestroyPipelineLayout =
    unsafe extern "system" fn(VkDevice, VkPipelineLayout, *const c_void);
type PfnCreateCommandPool = unsafe extern "system" fn(
    VkDevice,
    *const VkCommandPoolCreateInfo,
    *const c_void,
    *mut VkCommandPool,
) -> VkResult;
type PfnDestroyCommandPool = unsafe extern "system" fn(VkDevice, VkCommandPool, *const c_void);
type PfnAllocateCommandBuffers = unsafe extern "system" fn(
    VkDevice,
    *const VkCommandBufferAllocateInfo,
    *mut VkCommandBuffer,
) -> VkResult;
type PfnBeginCommandBuffer =
    unsafe extern "system" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
type PfnEndCommandBuffer = unsafe extern "system" fn(VkCommandBuffer) -> VkResult;
type PfnResetCommandBuffer = unsafe extern "system" fn(VkCommandBuffer, VkFlags) -> VkResult;
type PfnCmdPipelineBarrier = unsafe extern "system" fn(
    VkCommandBuffer,
    VkFlags,
    VkFlags,
    VkFlags,
    u32,
    *const c_void,
    u32,
    *const c_void,
    u32,
    *const VkImageMemoryBarrier,
);
type PfnCmdBeginRendering = unsafe extern "system" fn(VkCommandBuffer, *const VkRenderingInfo);
type PfnCmdEndRendering = unsafe extern "system" fn(VkCommandBuffer);
type PfnCreateSemaphore = unsafe extern "system" fn(
    VkDevice,
    *const VkSemaphoreCreateInfo,
    *const c_void,
    *mut VkSemaphore,
) -> VkResult;
type PfnDestroySemaphore = unsafe extern "system" fn(VkDevice, VkSemaphore, *const c_void);
type PfnCreateFence = unsafe extern "system" fn(
    VkDevice,
    *const VkFenceCreateInfo,
    *const c_void,
    *mut VkFence,
) -> VkResult;
type PfnDestroyFence = unsafe extern "system" fn(VkDevice, VkFence, *const c_void);
type PfnWaitForFences =
    unsafe extern "system" fn(VkDevice, u32, *const VkFence, VkBool32, u64) -> VkResult;
type PfnResetFences = unsafe extern "system" fn(VkDevice, u32, *const VkFence) -> VkResult;
type PfnQueueSubmit =
    unsafe extern "system" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult;

#[cfg(target_os = "windows")]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
    fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
}

#[cfg(any(target_os = "linux", target_os = "android"))]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
}

unsafe fn load_vulkan_library() -> Option<(*mut c_void, PfnGetInstanceProcAddr)> {
    #[cfg(target_os = "windows")]
    {
        // SAFETY: Null-terminated ASCII DLL name.
        let lib = unsafe { LoadLibraryA(c"vulkan-1.dll".as_ptr()) };
        if lib.is_null() {
            return None;
        }
        // SAFETY: Valid library handle and null-terminated symbol name.
        let sym = unsafe { GetProcAddress(lib, c"vkGetInstanceProcAddr".as_ptr()) };
        if sym.is_null() {
            // SAFETY: Valid library handle returned by `LoadLibraryA`.
            let _ = unsafe { FreeLibrary(lib) };
            return None;
        }
        // SAFETY: Vulkan ABI guarantees this symbol signature.
        let gipa: PfnGetInstanceProcAddr = unsafe { mem::transmute(sym) };
        Some((lib, gipa))
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        // SAFETY: Null-terminated library name.
        let lib = unsafe { dlopen(c"libvulkan.so.1".as_ptr(), 1) };
        if lib.is_null() {
            return None;
        }
        // SAFETY: Valid library handle and null-terminated symbol name.
        let sym = unsafe { dlsym(lib, c"vkGetInstanceProcAddr".as_ptr()) };
        if sym.is_null() {
            // SAFETY: Valid library handle returned by `dlopen`.
            let _ = unsafe { dlclose(lib) };
            return None;
        }
        // SAFETY: Vulkan ABI guarantees this symbol signature.
        let gipa: PfnGetInstanceProcAddr = unsafe { mem::transmute(sym) };
        Some((lib, gipa))
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "android")))]
    {
        None
    }
}

unsafe fn unload_vulkan_library(lib: *mut c_void) {
    if lib.is_null() {
        return;
    }
    #[cfg(target_os = "windows")]
    {
        // SAFETY: Valid handle from `LoadLibraryA`.
        let _ = unsafe { FreeLibrary(lib) };
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        // SAFETY: Valid handle from `dlopen`.
        let _ = unsafe { dlclose(lib) };
    }
}

unsafe fn load_fn<T: Copy>(
    gipa: PfnGetInstanceProcAddr,
    instance: VkInstance,
    name: &core::ffi::CStr,
) -> Option<T> {
    // SAFETY: Caller supplies valid `gipa`, `instance`, and null-terminated `name`.
    let raw = unsafe { gipa(instance, name.as_ptr()) }?;
    // SAFETY: Caller specifies the exact Vulkan ABI function pointer type for `name`.
    Some(unsafe { mem::transmute_copy(&raw) })
}

struct VulkanFns {
    destroy_instance: PfnDestroyInstance,
    destroy_device: PfnDestroyDevice,
    device_wait_idle: PfnDeviceWaitIdle,
    destroy_surface_khr: PfnDestroySurfaceKHR,
    get_surface_caps_khr: PfnGetPhysicalDeviceSurfaceCapabilitiesKHR,
    create_swapchain_khr: PfnCreateSwapchainKHR,
    destroy_swapchain_khr: PfnDestroySwapchainKHR,
    get_swapchain_images_khr: PfnGetSwapchainImagesKHR,
    acquire_next_image_khr: PfnAcquireNextImageKHR,
    queue_present_khr: PfnQueuePresentKHR,
    create_image_view: PfnCreateImageView,
    destroy_image_view: PfnDestroyImageView,
    destroy_shader_module: PfnDestroyShaderModule,
    destroy_pipeline_cache: PfnDestroyPipelineCache,
    destroy_pipeline_layout: PfnDestroyPipelineLayout,
    destroy_command_pool: PfnDestroyCommandPool,
    begin_command_buffer: PfnBeginCommandBuffer,
    end_command_buffer: PfnEndCommandBuffer,
    reset_command_buffer: PfnResetCommandBuffer,
    cmd_pipeline_barrier: PfnCmdPipelineBarrier,
    cmd_begin_rendering: PfnCmdBeginRendering,
    cmd_end_rendering: PfnCmdEndRendering,
    destroy_pipeline: PfnDestroyPipeline,
    cmd_bind_pipeline: PfnCmdBindPipeline,
    cmd_set_viewport: PfnCmdSetViewport,
    cmd_set_scissor: PfnCmdSetScissor,
    cmd_push_constants: PfnCmdPushConstants,
    cmd_draw: PfnCmdDraw,
    destroy_semaphore: PfnDestroySemaphore,
    destroy_fence: PfnDestroyFence,
    wait_for_fences: PfnWaitForFences,
    reset_fences: PfnResetFences,
    queue_submit: PfnQueueSubmit,
    destroy_image: PfnDestroyImage,
    free_memory: PfnFreeMemory,
    destroy_buffer: PfnDestroyBuffer,
    destroy_sampler: PfnDestroySampler,
    destroy_descriptor_set_layout: PfnDestroyDescriptorSetLayout,
    destroy_descriptor_pool: PfnDestroyDescriptorPool,
    cmd_bind_descriptor_sets: PfnCmdBindDescriptorSets,
    cmd_copy_buffer_to_image: PfnCmdCopyBufferToImage,
}

type VkDeviceMemory = u64;
type VkBuffer = u64;
type VkSampler = u64;
type VkDescriptorSetLayout = u64;
type VkDescriptorPool = u64;
type VkDescriptorSet = u64;
type VkDeviceSize = u64;

const GLYPH_ATLAS_DIM: u32 = 2048;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
const VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO: u32 = 14;
const VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO: u32 = 31;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;

const VK_IMAGE_TYPE_2D: u32 = 1;
const VK_IMAGE_TILING_OPTIMAL: u32 = 0;
const VK_IMAGE_USAGE_TRANSFER_DST_BIT: u32 = 0x2;
const VK_IMAGE_USAGE_SAMPLED_BIT: u32 = 0x4;
const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: u32 = 0x1;
const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 0x1;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x2;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x4;
const VK_FILTER_LINEAR: u32 = 1;
const VK_SAMPLER_MIPMAP_MODE_LINEAR: u32 = 1;
const VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE: u32 = 2;
const VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: u32 = 1;
const VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: u32 = 7;
const VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: u32 = 5;
const VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: u32 = 0x1;
const VK_PIPELINE_STAGE_TRANSFER_BIT: u32 = 0x1000;
const VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT: u32 = 0x80;
const VK_ACCESS_TRANSFER_WRITE_BIT: u32 = 0x1000;
const VK_ACCESS_SHADER_READ_BIT: u32 = 0x20;

#[repr(C)]
struct VkExtent3D {
    width: u32,
    height: u32,
    depth: u32,
}

#[repr(C)]
struct VkOffset3D {
    x: i32,
    y: i32,
    z: i32,
}

#[repr(C)]
struct VkImageCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    image_type: u32,
    format: i32,
    extent: VkExtent3D,
    mip_levels: u32,
    array_layers: u32,
    samples: u32,
    tiling: u32,
    usage: VkFlags,
    sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: *const u32,
    initial_layout: u32,
}

#[repr(C)]
struct VkBufferCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    size: VkDeviceSize,
    usage: VkFlags,
    sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: *const u32,
}

#[repr(C)]
#[derive(Default)]
struct VkMemoryRequirements {
    size: VkDeviceSize,
    alignment: VkDeviceSize,
    memory_type_bits: u32,
}

#[repr(C)]
struct VkMemoryAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    allocation_size: VkDeviceSize,
    memory_type_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkMemoryType {
    property_flags: VkFlags,
    heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkMemoryHeap {
    size: VkDeviceSize,
    flags: VkFlags,
}

#[repr(C)]
#[allow(clippy::struct_field_names)]
struct VkPhysicalDeviceMemoryProperties {
    memory_type_count: u32,
    memory_types: [VkMemoryType; 32],
    memory_heap_count: u32,
    memory_heaps: [VkMemoryHeap; 16],
}

#[repr(C)]
struct VkSamplerCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    mag_filter: u32,
    min_filter: u32,
    mipmap_mode: u32,
    address_mode_u: u32,
    address_mode_v: u32,
    address_mode_w: u32,
    mip_lod_bias: f32,
    anisotropy_enable: VkBool32,
    max_anisotropy: f32,
    compare_enable: VkBool32,
    compare_op: u32,
    min_lod: f32,
    max_lod: f32,
    border_color: u32,
    unnormalized_coordinates: VkBool32,
}

#[repr(C)]
struct VkDescriptorSetLayoutBinding {
    binding: u32,
    descriptor_type: u32,
    descriptor_count: u32,
    stage_flags: VkFlags,
    p_immutable_samplers: *const VkSampler,
}

#[repr(C)]
struct VkDescriptorSetLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    binding_count: u32,
    p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
struct VkDescriptorPoolSize {
    descriptor_type: u32,
    descriptor_count: u32,
}

#[repr(C)]
struct VkDescriptorPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    max_sets: u32,
    pool_size_count: u32,
    p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
struct VkDescriptorSetAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    descriptor_pool: VkDescriptorPool,
    descriptor_set_count: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
struct VkDescriptorImageInfo {
    sampler: VkSampler,
    image_view: VkImageView,
    image_layout: u32,
}

#[repr(C)]
struct VkWriteDescriptorSet {
    s_type: u32,
    p_next: *const c_void,
    dst_set: VkDescriptorSet,
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: u32,
    p_image_info: *const VkDescriptorImageInfo,
    p_buffer_info: *const c_void,
    p_texel_buffer_view: *const c_void,
}

#[repr(C)]
struct VkImageSubresourceLayers {
    aspect_mask: VkFlags,
    mip_level: u32,
    base_array_layer: u32,
    layer_count: u32,
}

#[repr(C)]
struct VkBufferImageCopy {
    buffer_offset: VkDeviceSize,
    buffer_row_length: u32,
    buffer_image_height: u32,
    image_subresource: VkImageSubresourceLayers,
    image_offset: VkOffset3D,
    image_extent: VkExtent3D,
}

type PfnGetPhysicalDeviceMemoryProperties =
    unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
type PfnCreateImage = unsafe extern "system" fn(
    VkDevice,
    *const VkImageCreateInfo,
    *const c_void,
    *mut VkImage,
) -> VkResult;
type PfnDestroyImage = unsafe extern "system" fn(VkDevice, VkImage, *const c_void);
type PfnGetImageMemoryRequirements =
    unsafe extern "system" fn(VkDevice, VkImage, *mut VkMemoryRequirements);
type PfnBindImageMemory =
    unsafe extern "system" fn(VkDevice, VkImage, VkDeviceMemory, VkDeviceSize) -> VkResult;
type PfnCreateBuffer = unsafe extern "system" fn(
    VkDevice,
    *const VkBufferCreateInfo,
    *const c_void,
    *mut VkBuffer,
) -> VkResult;
type PfnDestroyBuffer = unsafe extern "system" fn(VkDevice, VkBuffer, *const c_void);
type PfnGetBufferMemoryRequirements =
    unsafe extern "system" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
type PfnBindBufferMemory =
    unsafe extern "system" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult;
type PfnAllocateMemory = unsafe extern "system" fn(
    VkDevice,
    *const VkMemoryAllocateInfo,
    *const c_void,
    *mut VkDeviceMemory,
) -> VkResult;
type PfnFreeMemory = unsafe extern "system" fn(VkDevice, VkDeviceMemory, *const c_void);
type PfnMapMemory = unsafe extern "system" fn(
    VkDevice,
    VkDeviceMemory,
    VkDeviceSize,
    VkDeviceSize,
    VkFlags,
    *mut *mut c_void,
) -> VkResult;
type PfnUnmapMemory = unsafe extern "system" fn(VkDevice, VkDeviceMemory);
type PfnCreateSampler = unsafe extern "system" fn(
    VkDevice,
    *const VkSamplerCreateInfo,
    *const c_void,
    *mut VkSampler,
) -> VkResult;
type PfnDestroySampler = unsafe extern "system" fn(VkDevice, VkSampler, *const c_void);
type PfnCreateDescriptorSetLayout = unsafe extern "system" fn(
    VkDevice,
    *const VkDescriptorSetLayoutCreateInfo,
    *const c_void,
    *mut VkDescriptorSetLayout,
) -> VkResult;
type PfnDestroyDescriptorSetLayout =
    unsafe extern "system" fn(VkDevice, VkDescriptorSetLayout, *const c_void);
type PfnCreateDescriptorPool = unsafe extern "system" fn(
    VkDevice,
    *const VkDescriptorPoolCreateInfo,
    *const c_void,
    *mut VkDescriptorPool,
) -> VkResult;
type PfnDestroyDescriptorPool =
    unsafe extern "system" fn(VkDevice, VkDescriptorPool, *const c_void);
type PfnAllocateDescriptorSets = unsafe extern "system" fn(
    VkDevice,
    *const VkDescriptorSetAllocateInfo,
    *mut VkDescriptorSet,
) -> VkResult;
type PfnUpdateDescriptorSets =
    unsafe extern "system" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void);
type PfnCmdBindDescriptorSets = unsafe extern "system" fn(
    VkCommandBuffer,
    u32,
    VkPipelineLayout,
    u32,
    u32,
    *const VkDescriptorSet,
    u32,
    *const u32,
);
type PfnCmdCopyBufferToImage = unsafe extern "system" fn(
    VkCommandBuffer,
    VkBuffer,
    VkImage,
    u32,
    u32,
    *const VkBufferImageCopy,
);

fn find_memory_type(
    props: &VkPhysicalDeviceMemoryProperties,
    type_filter: u32,
    required_flags: VkFlags,
) -> Option<u32> {
    for i in 0..props.memory_type_count {
        let bit = 1_u32.checked_shl(i)?;
        if (type_filter & bit) != 0
            && let Some(mt) = props.memory_types.get(i as usize)
            && (mt.property_flags & required_flags) == required_flags
        {
            return Some(i);
        }
    }
    None
}

type VkPipeline = u64;

const VK_SHADER_STAGE_VERTEX_BIT: u32 = 0x0000_0001;
const VK_SHADER_STAGE_FRAGMENT_BIT: u32 = 0x0000_0010;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO: u32 = 19;
const VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO: u32 = 20;
const VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO: u32 = 22;
const VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO: u32 = 23;
const VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO: u32 = 24;
const VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO: u32 = 26;
const VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO: u32 = 27;
const VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO: u32 = 28;
const VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO: u32 = 1_000_044_002;
const VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: u32 = 4;
const VK_POLYGON_MODE_FILL: u32 = 0;
const VK_CULL_MODE_NONE: u32 = 0;
const VK_FRONT_FACE_CLOCKWISE: u32 = 1;
const VK_SAMPLE_COUNT_1_BIT: u32 = 1;
const VK_BLEND_FACTOR_ONE: u32 = 1;
const VK_BLEND_FACTOR_SRC_ALPHA: u32 = 6;
const VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA: u32 = 7;
const VK_BLEND_OP_ADD: u32 = 0;
const VK_COLOR_COMPONENT_RGBA: u32 = 0xF;
const VK_DYNAMIC_STATE_VIEWPORT: u32 = 0;
const VK_DYNAMIC_STATE_SCISSOR: u32 = 1;
const VK_PIPELINE_BIND_POINT_GRAPHICS: u32 = 0;

#[repr(C)]
struct VkPushConstantRange {
    stage_flags: u32,
    offset: u32,
    size: u32,
}

#[repr(C)]
struct VkViewport {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    min_depth: f32,
    max_depth: f32,
}

#[repr(C)]
struct VkPipelineShaderStageCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: u32,
    module: VkShaderModule,
    p_name: *const c_char,
    p_specialization_info: *const c_void,
}

#[repr(C)]
struct VkPipelineVertexInputStateCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    vertex_binding_description_count: u32,
    p_vertex_binding_descriptions: *const c_void,
    vertex_attribute_description_count: u32,
    p_vertex_attribute_descriptions: *const c_void,
}

#[repr(C)]
struct VkPipelineInputAssemblyStateCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    topology: u32,
    primitive_restart_enable: VkBool32,
}

#[repr(C)]
struct VkPipelineViewportStateCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    viewport_count: u32,
    p_viewports: *const VkViewport,
    scissor_count: u32,
    p_scissors: *const VkRect2D,
}

#[repr(C)]
struct VkPipelineRasterizationStateCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    depth_clamp_enable: VkBool32,
    rasterizer_discard_enable: VkBool32,
    polygon_mode: u32,
    cull_mode: u32,
    front_face: u32,
    depth_bias_enable: VkBool32,
    depth_bias_constant_factor: f32,
    depth_bias_clamp: f32,
    depth_bias_slope_factor: f32,
    line_width: f32,
}

#[repr(C)]
struct VkPipelineMultisampleStateCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    rasterization_samples: u32,
    sample_shading_enable: VkBool32,
    min_sample_shading: f32,
    p_sample_mask: *const u32,
    alpha_to_coverage_enable: VkBool32,
    alpha_to_one_enable: VkBool32,
}

#[repr(C)]
struct VkPipelineColorBlendAttachmentState {
    blend_enable: VkBool32,
    src_color_blend_factor: u32,
    dst_color_blend_factor: u32,
    color_blend_op: u32,
    src_alpha_blend_factor: u32,
    dst_alpha_blend_factor: u32,
    alpha_blend_op: u32,
    color_write_mask: u32,
}

#[repr(C)]
struct VkPipelineColorBlendStateCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    logic_op_enable: VkBool32,
    logic_op: u32,
    attachment_count: u32,
    p_attachments: *const VkPipelineColorBlendAttachmentState,
    blend_constants: [f32; 4],
}

#[repr(C)]
struct VkPipelineDynamicStateCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    dynamic_state_count: u32,
    p_dynamic_states: *const u32,
}

#[repr(C)]
struct VkPipelineRenderingCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    view_mask: u32,
    color_attachment_count: u32,
    p_color_attachment_formats: *const i32,
    depth_attachment_format: i32,
    stencil_attachment_format: i32,
}

#[repr(C)]
struct VkGraphicsPipelineCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage_count: u32,
    p_stages: *const VkPipelineShaderStageCreateInfo,
    p_vertex_input_state: *const VkPipelineVertexInputStateCreateInfo,
    p_input_assembly_state: *const VkPipelineInputAssemblyStateCreateInfo,
    p_tessellation_state: *const c_void,
    p_viewport_state: *const VkPipelineViewportStateCreateInfo,
    p_rasterization_state: *const VkPipelineRasterizationStateCreateInfo,
    p_multisample_state: *const VkPipelineMultisampleStateCreateInfo,
    p_depth_stencil_state: *const c_void,
    p_color_blend_state: *const VkPipelineColorBlendStateCreateInfo,
    p_dynamic_state: *const VkPipelineDynamicStateCreateInfo,
    layout: VkPipelineLayout,
    render_pass: u64,
    subpass: u32,
    base_pipeline_handle: VkPipeline,
    base_pipeline_index: i32,
}

type PfnCreateGraphicsPipelines = unsafe extern "system" fn(
    VkDevice,
    VkPipelineCache,
    u32,
    *const VkGraphicsPipelineCreateInfo,
    *const c_void,
    *mut VkPipeline,
) -> VkResult;
type PfnDestroyPipeline = unsafe extern "system" fn(VkDevice, VkPipeline, *const c_void);
type PfnCmdBindPipeline = unsafe extern "system" fn(VkCommandBuffer, u32, VkPipeline);
type PfnCmdSetViewport = unsafe extern "system" fn(VkCommandBuffer, u32, u32, *const VkViewport);
type PfnCmdSetScissor = unsafe extern "system" fn(VkCommandBuffer, u32, u32, *const VkRect2D);
type PfnCmdPushConstants =
    unsafe extern "system" fn(VkCommandBuffer, VkPipelineLayout, u32, u32, u32, *const c_void);
type PfnCmdDraw = unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32, u32);

/// Real dynamic Vulkan 1.4/1.1 rendering backend using `vkCmdBeginRendering`.
pub struct VulkanBackend {
    lib: *mut c_void,
    instance: VkInstance,
    physical_device: VkPhysicalDevice,
    device: VkDevice,
    queue: VkQueue,
    queue_family_index: u32,
    surface: VkSurfaceKHR,
    swapchain: VkSwapchainKHR,
    swapchain_extent: VkExtent2D,
    swapchain_images: Vec<VkImage>,
    swapchain_views: Vec<VkImageView>,
    pipeline_cache: VkPipelineCache,
    shader_modules: Vec<VkShaderModule>,
    pipeline_layout: VkPipelineLayout,
    pipeline: VkPipeline,
    glyph_atlas_image: VkImage,
    glyph_atlas_memory: VkDeviceMemory,
    glyph_atlas_view: VkImageView,
    glyph_sampler: VkSampler,
    glyph_desc_set_layout: VkDescriptorSetLayout,
    glyph_desc_pool: VkDescriptorPool,
    glyph_desc_set: VkDescriptorSet,
    glyph_pipeline_layout: VkPipelineLayout,
    glyph_pipeline: VkPipeline,
    glyph_staging_buffer: VkBuffer,
    glyph_staging_memory: VkDeviceMemory,
    glyph_atlas_initialized: bool,
    command_pool: VkCommandPool,
    command_buffers: Vec<VkCommandBuffer>,
    image_available: Vec<VkSemaphore>,
    render_finished: Vec<VkSemaphore>,
    in_flight: Vec<VkFence>,
    current_frame: usize,
    tier: HardwareTier,
    fns: VulkanFns,
}

impl VulkanBackend {
    /// Attempts to initialize a real Vulkan swapchain + dynamic-rendering backend
    /// bound to `handle`.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::PlatformInitFailed`] if Vulkan, surface creation,
    /// dynamic rendering, or swapchain creation is unavailable.
    pub fn new(width: u32, height: u32, handle: NativeWindowHandle) -> Result<Self, DiamUiError> {
        if matches!(handle, NativeWindowHandle::Headless) {
            return Err(DiamUiError::PlatformInitFailed);
        }
        let bundle = load_default_shader_bundle()?;

        // SAFETY: Dynamic loader returns a valid library handle and `vkGetInstanceProcAddr`.
        let (lib, gipa) =
            unsafe { load_vulkan_library() }.ok_or(DiamUiError::PlatformInitFailed)?;

        let result = unsafe { Self::init_inner(lib, gipa, width, height, handle, &bundle) };
        if result.is_err() {
            // SAFETY: On init error before `Self` is constructed, free the loader library.
            unsafe { unload_vulkan_library(lib) };
        }
        result
    }

    #[allow(clippy::too_many_lines)]
    unsafe fn init_inner(
        lib: *mut c_void,
        gipa: PfnGetInstanceProcAddr,
        width: u32,
        height: u32,
        handle: NativeWindowHandle,
        bundle: &diam_ui_core::integrity::ShaderBundle<'_>,
    ) -> Result<Self, DiamUiError> {
        let create_instance: PfnCreateInstance =
            unsafe { load_fn(gipa, ptr::null_mut(), c"vkCreateInstance") }
                .ok_or(DiamUiError::PlatformInitFailed)?;

        let surface_ext = match handle {
            NativeWindowHandle::Win32 { .. } => c"VK_KHR_win32_surface".as_ptr(),
            NativeWindowHandle::Wayland { .. } => c"VK_KHR_wayland_surface".as_ptr(),
            NativeWindowHandle::X11 { .. } => c"VK_KHR_xlib_surface".as_ptr(),
            NativeWindowHandle::Headless => return Err(DiamUiError::PlatformInitFailed),
        };
        let inst_exts = [c"VK_KHR_surface".as_ptr(), surface_ext];
        let app_info = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: ptr::null(),
            p_application_name: c"diam-ui".as_ptr(),
            application_version: 1,
            p_engine_name: c"diam-ui".as_ptr(),
            engine_version: 1,
            api_version: VK_API_VERSION_1_3,
        };
        let inst_ci = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            p_application_info: &raw const app_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: u32::try_from(inst_exts.len()).unwrap_or(2),
            pp_enabled_extension_names: inst_exts.as_ptr(),
        };

        let mut instance: VkInstance = ptr::null_mut();
        if unsafe { create_instance(&raw const inst_ci, ptr::null(), &raw mut instance) }
            != VK_SUCCESS
        {
            return Err(DiamUiError::PlatformInitFailed);
        }

        let destroy_instance: PfnDestroyInstance =
            unsafe { load_fn(gipa, instance, c"vkDestroyInstance") }
                .ok_or(DiamUiError::PlatformInitFailed)?;
        let enum_phys: PfnEnumeratePhysicalDevices =
            unsafe { load_fn(gipa, instance, c"vkEnumeratePhysicalDevices") }
                .ok_or(DiamUiError::PlatformInitFailed)?;
        let get_props: PfnGetPhysicalDeviceProperties =
            unsafe { load_fn(gipa, instance, c"vkGetPhysicalDeviceProperties") }
                .ok_or(DiamUiError::PlatformInitFailed)?;
        let get_qf_props: PfnGetPhysicalDeviceQueueFamilyProperties =
            unsafe { load_fn(gipa, instance, c"vkGetPhysicalDeviceQueueFamilyProperties") }
                .ok_or(DiamUiError::PlatformInitFailed)?;
        let create_device: PfnCreateDevice = unsafe { load_fn(gipa, instance, c"vkCreateDevice") }
            .ok_or(DiamUiError::PlatformInitFailed)?;
        let destroy_surface_khr: PfnDestroySurfaceKHR =
            unsafe { load_fn(gipa, instance, c"vkDestroySurfaceKHR") }
                .ok_or(DiamUiError::PlatformInitFailed)?;
        let get_surface_caps_khr: PfnGetPhysicalDeviceSurfaceCapabilitiesKHR =
            unsafe { load_fn(gipa, instance, c"vkGetPhysicalDeviceSurfaceCapabilitiesKHR") }
                .ok_or(DiamUiError::PlatformInitFailed)?;

        let mut phys_count: u32 = 0;
        let _ = unsafe { enum_phys(instance, &raw mut phys_count, ptr::null_mut()) };
        if phys_count == 0 {
            unsafe { destroy_instance(instance, ptr::null()) };
            return Err(DiamUiError::PlatformInitFailed);
        }
        let mut phys_list = vec![ptr::null_mut(); phys_count as usize];
        if unsafe { enum_phys(instance, &raw mut phys_count, phys_list.as_mut_ptr()) } != VK_SUCCESS
        {
            unsafe { destroy_instance(instance, ptr::null()) };
            return Err(DiamUiError::PlatformInitFailed);
        }
        let physical_device = phys_list.first().copied().unwrap_or(ptr::null_mut());
        if physical_device.is_null() {
            unsafe { destroy_instance(instance, ptr::null()) };
            return Err(DiamUiError::PlatformInitFailed);
        }

        let mut props: VkPhysicalDeviceProperties = unsafe { mem::zeroed() };
        unsafe { get_props(physical_device, &raw mut props) };
        let tier = match props.device_type {
            VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => HardwareTier::Tier0DiscreteUltra,
            VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => HardwareTier::Tier1ModernUma,
            _ => HardwareTier::Tier2PotatoIGPU,
        };
        let _ = VK_API_VERSION_1_1;

        let mut qf_count: u32 = 0;
        unsafe { get_qf_props(physical_device, &raw mut qf_count, ptr::null_mut()) };
        let mut qfs: Vec<VkQueueFamilyProperties> = Vec::with_capacity(qf_count as usize);
        qfs.resize_with(qf_count as usize, || unsafe { mem::zeroed() });
        unsafe { get_qf_props(physical_device, &raw mut qf_count, qfs.as_mut_ptr()) };
        let queue_family_index = qfs
            .iter()
            .position(|q| (q.queue_flags & VK_QUEUE_GRAPHICS_BIT) != 0)
            .and_then(|i| u32::try_from(i).ok())
            .unwrap_or(0);

        let surface = unsafe { create_surface(gipa, instance, handle) }.inspect_err(|_| {
            unsafe { destroy_instance(instance, ptr::null()) };
        })?;

        let prio: f32 = 1.0;
        let qci = VkDeviceQueueCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_family_index,
            queue_count: 1,
            p_queue_priorities: &raw const prio,
        };
        let mut dyn_feat = VkPhysicalDeviceDynamicRenderingFeatures {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES,
            p_next: ptr::null_mut(),
            dynamic_rendering: 1,
        };
        let dev_exts = [
            c"VK_KHR_swapchain".as_ptr(),
            c"VK_KHR_dynamic_rendering".as_ptr(),
        ];
        let dev_ci = VkDeviceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            p_next: (&raw mut dyn_feat).cast(),
            flags: 0,
            queue_create_info_count: 1,
            p_queue_create_infos: &raw const qci,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: u32::try_from(dev_exts.len()).unwrap_or(2),
            pp_enabled_extension_names: dev_exts.as_ptr(),
            p_enabled_features: ptr::null(),
        };
        let mut device: VkDevice = ptr::null_mut();
        if unsafe {
            create_device(
                physical_device,
                &raw const dev_ci,
                ptr::null(),
                &raw mut device,
            )
        } != VK_SUCCESS
        {
            unsafe {
                destroy_surface_khr(instance, surface, ptr::null());
                destroy_instance(instance, ptr::null());
            }
            return Err(DiamUiError::PlatformInitFailed);
        }

        let get_device_queue: PfnGetDeviceQueue =
            unsafe { load_fn(gipa, instance, c"vkGetDeviceQueue") }
                .ok_or(DiamUiError::PlatformInitFailed)?;
        let mut queue: VkQueue = ptr::null_mut();
        unsafe { get_device_queue(device, queue_family_index, 0, &raw mut queue) };

        let cmd_begin_rendering: PfnCmdBeginRendering =
            unsafe { load_fn(gipa, instance, c"vkCmdBeginRendering") }
                .or_else(|| unsafe { load_fn(gipa, instance, c"vkCmdBeginRenderingKHR") })
                .ok_or(DiamUiError::PlatformInitFailed)?;
        let cmd_end_rendering: PfnCmdEndRendering =
            unsafe { load_fn(gipa, instance, c"vkCmdEndRendering") }
                .or_else(|| unsafe { load_fn(gipa, instance, c"vkCmdEndRenderingKHR") })
                .ok_or(DiamUiError::PlatformInitFailed)?;

        let fns = VulkanFns {
            destroy_instance,
            destroy_device: unsafe { load_fn(gipa, instance, c"vkDestroyDevice") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            device_wait_idle: unsafe { load_fn(gipa, instance, c"vkDeviceWaitIdle") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            destroy_surface_khr,
            get_surface_caps_khr,
            create_swapchain_khr: unsafe { load_fn(gipa, instance, c"vkCreateSwapchainKHR") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            destroy_swapchain_khr: unsafe { load_fn(gipa, instance, c"vkDestroySwapchainKHR") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            get_swapchain_images_khr: unsafe {
                load_fn(gipa, instance, c"vkGetSwapchainImagesKHR")
            }
            .ok_or(DiamUiError::PlatformInitFailed)?,
            acquire_next_image_khr: unsafe { load_fn(gipa, instance, c"vkAcquireNextImageKHR") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            queue_present_khr: unsafe { load_fn(gipa, instance, c"vkQueuePresentKHR") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            create_image_view: unsafe { load_fn(gipa, instance, c"vkCreateImageView") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            destroy_image_view: unsafe { load_fn(gipa, instance, c"vkDestroyImageView") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            destroy_shader_module: unsafe { load_fn(gipa, instance, c"vkDestroyShaderModule") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            destroy_pipeline_cache: unsafe { load_fn(gipa, instance, c"vkDestroyPipelineCache") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            destroy_pipeline_layout: unsafe { load_fn(gipa, instance, c"vkDestroyPipelineLayout") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            destroy_command_pool: unsafe { load_fn(gipa, instance, c"vkDestroyCommandPool") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            begin_command_buffer: unsafe { load_fn(gipa, instance, c"vkBeginCommandBuffer") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            end_command_buffer: unsafe { load_fn(gipa, instance, c"vkEndCommandBuffer") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            reset_command_buffer: unsafe { load_fn(gipa, instance, c"vkResetCommandBuffer") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            cmd_pipeline_barrier: unsafe { load_fn(gipa, instance, c"vkCmdPipelineBarrier") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            cmd_begin_rendering,
            cmd_end_rendering,
            destroy_pipeline: unsafe { load_fn(gipa, instance, c"vkDestroyPipeline") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            cmd_bind_pipeline: unsafe { load_fn(gipa, instance, c"vkCmdBindPipeline") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            cmd_set_viewport: unsafe { load_fn(gipa, instance, c"vkCmdSetViewport") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            cmd_set_scissor: unsafe { load_fn(gipa, instance, c"vkCmdSetScissor") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            cmd_push_constants: unsafe { load_fn(gipa, instance, c"vkCmdPushConstants") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            cmd_draw: unsafe { load_fn(gipa, instance, c"vkCmdDraw") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            destroy_semaphore: unsafe { load_fn(gipa, instance, c"vkDestroySemaphore") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            destroy_fence: unsafe { load_fn(gipa, instance, c"vkDestroyFence") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            wait_for_fences: unsafe { load_fn(gipa, instance, c"vkWaitForFences") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            reset_fences: unsafe { load_fn(gipa, instance, c"vkResetFences") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            queue_submit: unsafe { load_fn(gipa, instance, c"vkQueueSubmit") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            destroy_image: unsafe { load_fn(gipa, instance, c"vkDestroyImage") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            free_memory: unsafe { load_fn(gipa, instance, c"vkFreeMemory") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            destroy_buffer: unsafe { load_fn(gipa, instance, c"vkDestroyBuffer") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            destroy_sampler: unsafe { load_fn(gipa, instance, c"vkDestroySampler") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            destroy_descriptor_set_layout: unsafe {
                load_fn(gipa, instance, c"vkDestroyDescriptorSetLayout")
            }
            .ok_or(DiamUiError::PlatformInitFailed)?,
            destroy_descriptor_pool: unsafe { load_fn(gipa, instance, c"vkDestroyDescriptorPool") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
            cmd_bind_descriptor_sets: unsafe {
                load_fn(gipa, instance, c"vkCmdBindDescriptorSets")
            }
            .ok_or(DiamUiError::PlatformInitFailed)?,
            cmd_copy_buffer_to_image: unsafe { load_fn(gipa, instance, c"vkCmdCopyBufferToImage") }
                .ok_or(DiamUiError::PlatformInitFailed)?,
        };

        let create_shader_module: PfnCreateShaderModule =
            unsafe { load_fn(gipa, instance, c"vkCreateShaderModule") }
                .ok_or(DiamUiError::PlatformInitFailed)?;
        let create_pipeline_cache: PfnCreatePipelineCache =
            unsafe { load_fn(gipa, instance, c"vkCreatePipelineCache") }
                .ok_or(DiamUiError::PlatformInitFailed)?;
        let create_pipeline_layout: PfnCreatePipelineLayout =
            unsafe { load_fn(gipa, instance, c"vkCreatePipelineLayout") }
                .ok_or(DiamUiError::PlatformInitFailed)?;
        let create_command_pool: PfnCreateCommandPool =
            unsafe { load_fn(gipa, instance, c"vkCreateCommandPool") }
                .ok_or(DiamUiError::PlatformInitFailed)?;
        let alloc_cmd_bufs: PfnAllocateCommandBuffers =
            unsafe { load_fn(gipa, instance, c"vkAllocateCommandBuffers") }
                .ok_or(DiamUiError::PlatformInitFailed)?;
        let create_semaphore: PfnCreateSemaphore =
            unsafe { load_fn(gipa, instance, c"vkCreateSemaphore") }
                .ok_or(DiamUiError::PlatformInitFailed)?;
        let create_fence: PfnCreateFence = unsafe { load_fn(gipa, instance, c"vkCreateFence") }
            .ok_or(DiamUiError::PlatformInitFailed)?;

        let mut pipeline_cache: VkPipelineCache = 0;
        let cache_ci = VkPipelineCacheCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            initial_data_size: 0,
            p_initial_data: ptr::null(),
        };
        let _ = unsafe {
            create_pipeline_cache(
                device,
                &raw const cache_ci,
                ptr::null(),
                &raw mut pipeline_cache,
            )
        };

        let mut shader_modules = Vec::new();
        for entry in &bundle.entries {
            let start = usize::try_from(entry.offset).unwrap_or(0);
            let len = usize::try_from(entry.length).unwrap_or(0);
            if let Some(end) = start.checked_add(len)
                && let Some(bytes) = crate::DEFAULT_SHADER_BUNDLE.get(start..end)
                && bytes.len() >= 4
                && bytes.len() % 4 == 0
            {
                let mut words = Vec::with_capacity(bytes.len() / 4);
                for &arr in bytes.as_chunks::<4>().0 {
                    words.push(u32::from_le_bytes(arr));
                }
                let sm_ci = VkShaderModuleCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    code_size: words.len() * 4,
                    p_code: words.as_ptr(),
                };
                let mut sm: VkShaderModule = 0;
                if unsafe {
                    create_shader_module(device, &raw const sm_ci, ptr::null(), &raw mut sm)
                } == VK_SUCCESS
                {
                    shader_modules.push(sm);
                }
            }
        }

        let create_graphics_pipelines: PfnCreateGraphicsPipelines =
            unsafe { load_fn(gipa, instance, c"vkCreateGraphicsPipelines") }
                .ok_or(DiamUiError::PlatformInitFailed)?;
        let mut pipeline_layout: VkPipelineLayout = 0;
        let push_range = VkPushConstantRange {
            stage_flags: VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            offset: 0,
            size: SDF_PUSH_CONSTANT_BYTES,
        };
        let pl_ci = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 0,
            p_set_layouts: ptr::null(),
            push_constant_range_count: 1,
            p_push_constant_ranges: (&raw const push_range).cast(),
        };
        let _ = unsafe {
            create_pipeline_layout(
                device,
                &raw const pl_ci,
                ptr::null(),
                &raw mut pipeline_layout,
            )
        };

        let vert_bytes = diam_shader_pack::spirv::emit_sdf_vert_spirv();
        let frag_bytes = diam_shader_pack::spirv::emit_sdf_frag_spirv();
        let vert_words = diam_shader_pack::spirv::bytes_to_words(&vert_bytes);
        let frag_words = diam_shader_pack::spirv::bytes_to_words(&frag_bytes);
        let mut vert_mod: VkShaderModule = 0;
        let mut frag_mod: VkShaderModule = 0;
        let vert_ci = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            code_size: vert_words.len() * 4,
            p_code: vert_words.as_ptr(),
        };
        let frag_ci = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            code_size: frag_words.len() * 4,
            p_code: frag_words.as_ptr(),
        };
        let mut pipeline: VkPipeline = 0;
        if unsafe {
            create_shader_module(device, &raw const vert_ci, ptr::null(), &raw mut vert_mod)
        } == VK_SUCCESS
            && unsafe {
                create_shader_module(device, &raw const frag_ci, ptr::null(), &raw mut frag_mod)
            } == VK_SUCCESS
        {
            shader_modules.push(vert_mod);
            shader_modules.push(frag_mod);
            let stages = [
                VkPipelineShaderStageCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    stage: VK_SHADER_STAGE_VERTEX_BIT,
                    module: vert_mod,
                    p_name: c"main".as_ptr(),
                    p_specialization_info: ptr::null(),
                },
                VkPipelineShaderStageCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                    module: frag_mod,
                    p_name: c"main".as_ptr(),
                    p_specialization_info: ptr::null(),
                },
            ];
            let vertex_input = VkPipelineVertexInputStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                vertex_binding_description_count: 0,
                p_vertex_binding_descriptions: ptr::null(),
                vertex_attribute_description_count: 0,
                p_vertex_attribute_descriptions: ptr::null(),
            };
            let input_assembly = VkPipelineInputAssemblyStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
                primitive_restart_enable: VK_FALSE,
            };
            let viewport_state = VkPipelineViewportStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                viewport_count: 1,
                p_viewports: ptr::null(),
                scissor_count: 1,
                p_scissors: ptr::null(),
            };
            let raster = VkPipelineRasterizationStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                depth_clamp_enable: VK_FALSE,
                rasterizer_discard_enable: VK_FALSE,
                polygon_mode: VK_POLYGON_MODE_FILL,
                cull_mode: VK_CULL_MODE_NONE,
                front_face: VK_FRONT_FACE_CLOCKWISE,
                depth_bias_enable: VK_FALSE,
                depth_bias_constant_factor: 0.0,
                depth_bias_clamp: 0.0,
                depth_bias_slope_factor: 0.0,
                line_width: 1.0,
            };
            let msaa = VkPipelineMultisampleStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                rasterization_samples: VK_SAMPLE_COUNT_1_BIT,
                sample_shading_enable: VK_FALSE,
                min_sample_shading: 1.0,
                p_sample_mask: ptr::null(),
                alpha_to_coverage_enable: VK_FALSE,
                alpha_to_one_enable: VK_FALSE,
            };
            let blend_att = VkPipelineColorBlendAttachmentState {
                blend_enable: 1,
                src_color_blend_factor: VK_BLEND_FACTOR_SRC_ALPHA,
                dst_color_blend_factor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                color_blend_op: VK_BLEND_OP_ADD,
                src_alpha_blend_factor: VK_BLEND_FACTOR_ONE,
                dst_alpha_blend_factor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                alpha_blend_op: VK_BLEND_OP_ADD,
                color_write_mask: VK_COLOR_COMPONENT_RGBA,
            };
            let blend = VkPipelineColorBlendStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                logic_op_enable: VK_FALSE,
                logic_op: 0,
                attachment_count: 1,
                p_attachments: &raw const blend_att,
                blend_constants: [0.0; 4],
            };
            let dyn_states = [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR];
            let dyn_state = VkPipelineDynamicStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                dynamic_state_count: 2,
                p_dynamic_states: dyn_states.as_ptr(),
            };
            let color_fmt = VK_FORMAT_B8G8R8A8_UNORM;
            let rendering_ci = VkPipelineRenderingCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                p_next: ptr::null(),
                view_mask: 0,
                color_attachment_count: 1,
                p_color_attachment_formats: &raw const color_fmt,
                depth_attachment_format: 0,
                stencil_attachment_format: 0,
            };
            let gp_ci = VkGraphicsPipelineCreateInfo {
                s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                p_next: (&raw const rendering_ci).cast(),
                flags: 0,
                stage_count: 2,
                p_stages: stages.as_ptr(),
                p_vertex_input_state: &raw const vertex_input,
                p_input_assembly_state: &raw const input_assembly,
                p_tessellation_state: ptr::null(),
                p_viewport_state: &raw const viewport_state,
                p_rasterization_state: &raw const raster,
                p_multisample_state: &raw const msaa,
                p_depth_stencil_state: ptr::null(),
                p_color_blend_state: &raw const blend,
                p_dynamic_state: &raw const dyn_state,
                layout: pipeline_layout,
                render_pass: 0,
                subpass: 0,
                base_pipeline_handle: 0,
                base_pipeline_index: -1,
            };
            let _ = unsafe {
                create_graphics_pipelines(
                    device,
                    pipeline_cache,
                    1,
                    &raw const gp_ci,
                    ptr::null(),
                    &raw mut pipeline,
                )
            };
        }

        let mut glyph_atlas_image: VkImage = 0;
        let mut glyph_atlas_memory: VkDeviceMemory = 0;
        let mut glyph_atlas_view: VkImageView = 0;
        let mut glyph_sampler: VkSampler = 0;
        let mut glyph_desc_set_layout: VkDescriptorSetLayout = 0;
        let mut glyph_desc_pool: VkDescriptorPool = 0;
        let mut glyph_desc_set: VkDescriptorSet = 0;
        let mut glyph_pipeline_layout: VkPipelineLayout = 0;
        let mut glyph_pipeline: VkPipeline = 0;
        let mut glyph_staging_buffer: VkBuffer = 0;
        let mut glyph_staging_memory: VkDeviceMemory = 0;

        if let (
            Some(get_mem_props),
            Some(create_image),
            Some(get_img_req),
            Some(alloc_mem),
            Some(bind_img_mem),
            Some(create_buf),
            Some(get_buf_req),
            Some(bind_buf_mem),
            Some(map_mem),
            Some(unmap_mem),
            Some(create_sampler),
            Some(create_dsl),
            Some(create_dp),
            Some(alloc_ds),
            Some(update_ds),
        ) = (
            unsafe {
                load_fn::<PfnGetPhysicalDeviceMemoryProperties>(
                    gipa,
                    instance,
                    c"vkGetPhysicalDeviceMemoryProperties",
                )
            },
            unsafe { load_fn::<PfnCreateImage>(gipa, instance, c"vkCreateImage") },
            unsafe {
                load_fn::<PfnGetImageMemoryRequirements>(
                    gipa,
                    instance,
                    c"vkGetImageMemoryRequirements",
                )
            },
            unsafe { load_fn::<PfnAllocateMemory>(gipa, instance, c"vkAllocateMemory") },
            unsafe { load_fn::<PfnBindImageMemory>(gipa, instance, c"vkBindImageMemory") },
            unsafe { load_fn::<PfnCreateBuffer>(gipa, instance, c"vkCreateBuffer") },
            unsafe {
                load_fn::<PfnGetBufferMemoryRequirements>(
                    gipa,
                    instance,
                    c"vkGetBufferMemoryRequirements",
                )
            },
            unsafe { load_fn::<PfnBindBufferMemory>(gipa, instance, c"vkBindBufferMemory") },
            unsafe { load_fn::<PfnMapMemory>(gipa, instance, c"vkMapMemory") },
            unsafe { load_fn::<PfnUnmapMemory>(gipa, instance, c"vkUnmapMemory") },
            unsafe { load_fn::<PfnCreateSampler>(gipa, instance, c"vkCreateSampler") },
            unsafe {
                load_fn::<PfnCreateDescriptorSetLayout>(
                    gipa,
                    instance,
                    c"vkCreateDescriptorSetLayout",
                )
            },
            unsafe {
                load_fn::<PfnCreateDescriptorPool>(gipa, instance, c"vkCreateDescriptorPool")
            },
            unsafe {
                load_fn::<PfnAllocateDescriptorSets>(gipa, instance, c"vkAllocateDescriptorSets")
            },
            unsafe {
                load_fn::<PfnUpdateDescriptorSets>(gipa, instance, c"vkUpdateDescriptorSets")
            },
        ) {
            let mut mem_props: VkPhysicalDeviceMemoryProperties = unsafe { mem::zeroed() };
            unsafe { get_mem_props(physical_device, &raw mut mem_props) };

            let img_ci = VkImageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                image_type: VK_IMAGE_TYPE_2D,
                format: VK_FORMAT_R8_UNORM,
                extent: VkExtent3D {
                    width: GLYPH_ATLAS_DIM,
                    height: GLYPH_ATLAS_DIM,
                    depth: 1,
                },
                mip_levels: 1,
                array_layers: 1,
                samples: VK_SAMPLE_COUNT_1_BIT,
                tiling: VK_IMAGE_TILING_OPTIMAL,
                usage: VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
                queue_family_index_count: 0,
                p_queue_family_indices: ptr::null(),
                initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
            };
            if unsafe {
                create_image(
                    device,
                    &raw const img_ci,
                    ptr::null(),
                    &raw mut glyph_atlas_image,
                )
            } == VK_SUCCESS
            {
                let mut req = VkMemoryRequirements::default();
                unsafe { get_img_req(device, glyph_atlas_image, &raw mut req) };
                if let Some(mem_idx) = find_memory_type(
                    &mem_props,
                    req.memory_type_bits,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                ) {
                    let ai = VkMemoryAllocateInfo {
                        s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                        p_next: ptr::null(),
                        allocation_size: req.size,
                        memory_type_index: mem_idx,
                    };
                    if unsafe {
                        alloc_mem(
                            device,
                            &raw const ai,
                            ptr::null(),
                            &raw mut glyph_atlas_memory,
                        )
                    } == VK_SUCCESS
                    {
                        let _ = unsafe {
                            bind_img_mem(device, glyph_atlas_image, glyph_atlas_memory, 0)
                        };
                        let iv_ci = VkImageViewCreateInfo {
                            s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                            p_next: ptr::null(),
                            flags: 0,
                            image: glyph_atlas_image,
                            view_type: VK_IMAGE_VIEW_TYPE_2D,
                            format: VK_FORMAT_R8_UNORM,
                            components: VkComponentMapping {
                                r: VK_COMPONENT_SWIZZLE_IDENTITY,
                                g: VK_COMPONENT_SWIZZLE_IDENTITY,
                                b: VK_COMPONENT_SWIZZLE_IDENTITY,
                                a: VK_COMPONENT_SWIZZLE_IDENTITY,
                            },
                            subresource_range: VkImageSubresourceRange {
                                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            },
                        };
                        let _ = unsafe {
                            (fns.create_image_view)(
                                device,
                                &raw const iv_ci,
                                ptr::null(),
                                &raw mut glyph_atlas_view,
                            )
                        };
                    }
                }
            }

            let staging_bytes = u64::from(GLYPH_ATLAS_DIM) * u64::from(GLYPH_ATLAS_DIM);
            let buf_ci = VkBufferCreateInfo {
                s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                size: staging_bytes,
                usage: VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
                queue_family_index_count: 0,
                p_queue_family_indices: ptr::null(),
            };
            if unsafe {
                create_buf(
                    device,
                    &raw const buf_ci,
                    ptr::null(),
                    &raw mut glyph_staging_buffer,
                )
            } == VK_SUCCESS
            {
                let mut req = VkMemoryRequirements::default();
                unsafe { get_buf_req(device, glyph_staging_buffer, &raw mut req) };
                if let Some(mem_idx) = find_memory_type(
                    &mem_props,
                    req.memory_type_bits,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                ) {
                    let ai = VkMemoryAllocateInfo {
                        s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                        p_next: ptr::null(),
                        allocation_size: req.size,
                        memory_type_index: mem_idx,
                    };
                    if unsafe {
                        alloc_mem(
                            device,
                            &raw const ai,
                            ptr::null(),
                            &raw mut glyph_staging_memory,
                        )
                    } == VK_SUCCESS
                    {
                        let _ = unsafe {
                            bind_buf_mem(device, glyph_staging_buffer, glyph_staging_memory, 0)
                        };
                        let mut mapped: *mut c_void = ptr::null_mut();
                        if unsafe {
                            map_mem(
                                device,
                                glyph_staging_memory,
                                0,
                                staging_bytes,
                                0,
                                &raw mut mapped,
                            )
                        } == VK_SUCCESS
                            && !mapped.is_null()
                        {
                            if let Ok(len) = usize::try_from(staging_bytes) {
                                unsafe {
                                    ptr::write_bytes(mapped.cast::<u8>(), 0, len);
                                    let atlas_slice =
                                        core::slice::from_raw_parts_mut(mapped.cast::<u8>(), len);
                                    diam_ui_text::fill_builtin_atlas_r8(
                                        atlas_slice,
                                        GLYPH_ATLAS_DIM as usize,
                                    );
                                    unmap_mem(device, glyph_staging_memory);
                                }
                            } else {
                                unsafe {
                                    unmap_mem(device, glyph_staging_memory);
                                }
                            }
                        }
                    }
                }
            }

            let samp_ci = VkSamplerCreateInfo {
                s_type: VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                mag_filter: VK_FILTER_LINEAR,
                min_filter: VK_FILTER_LINEAR,
                mipmap_mode: VK_SAMPLER_MIPMAP_MODE_LINEAR,
                address_mode_u: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                address_mode_v: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                address_mode_w: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                mip_lod_bias: 0.0,
                anisotropy_enable: VK_FALSE,
                max_anisotropy: 1.0,
                compare_enable: VK_FALSE,
                compare_op: 0,
                min_lod: 0.0,
                max_lod: 0.0,
                border_color: 0,
                unnormalized_coordinates: VK_FALSE,
            };
            let _ = unsafe {
                create_sampler(
                    device,
                    &raw const samp_ci,
                    ptr::null(),
                    &raw mut glyph_sampler,
                )
            };

            let binding = VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_FRAGMENT_BIT,
                p_immutable_samplers: ptr::null(),
            };
            let dsl_ci = VkDescriptorSetLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                binding_count: 1,
                p_bindings: &raw const binding,
            };
            if unsafe {
                create_dsl(
                    device,
                    &raw const dsl_ci,
                    ptr::null(),
                    &raw mut glyph_desc_set_layout,
                )
            } == VK_SUCCESS
                && glyph_sampler != 0
                && glyph_atlas_view != 0
            {
                let pool_size = VkDescriptorPoolSize {
                    descriptor_type: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    descriptor_count: 1,
                };
                let dp_ci = VkDescriptorPoolCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    max_sets: 1,
                    pool_size_count: 1,
                    p_pool_sizes: &raw const pool_size,
                };
                if unsafe {
                    create_dp(
                        device,
                        &raw const dp_ci,
                        ptr::null(),
                        &raw mut glyph_desc_pool,
                    )
                } == VK_SUCCESS
                {
                    let ds_ai = VkDescriptorSetAllocateInfo {
                        s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                        p_next: ptr::null(),
                        descriptor_pool: glyph_desc_pool,
                        descriptor_set_count: 1,
                        p_set_layouts: &raw const glyph_desc_set_layout,
                    };
                    if unsafe { alloc_ds(device, &raw const ds_ai, &raw mut glyph_desc_set) }
                        == VK_SUCCESS
                    {
                        let img_info = VkDescriptorImageInfo {
                            sampler: glyph_sampler,
                            image_view: glyph_atlas_view,
                            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        };
                        let write_ds = VkWriteDescriptorSet {
                            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                            p_next: ptr::null(),
                            dst_set: glyph_desc_set,
                            dst_binding: 0,
                            dst_array_element: 0,
                            descriptor_count: 1,
                            descriptor_type: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                            p_image_info: &raw const img_info,
                            p_buffer_info: ptr::null(),
                            p_texel_buffer_view: ptr::null(),
                        };
                        unsafe { update_ds(device, 1, &raw const write_ds, 0, ptr::null()) };
                    }
                }

                let glyph_push_range = VkPushConstantRange {
                    stage_flags: VK_SHADER_STAGE_VERTEX_BIT,
                    offset: 0,
                    size: GLYPH_PUSH_CONSTANT_BYTES,
                };
                let gpl_ci = VkPipelineLayoutCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    set_layout_count: 1,
                    p_set_layouts: &raw const glyph_desc_set_layout,
                    push_constant_range_count: 1,
                    p_push_constant_ranges: (&raw const glyph_push_range).cast(),
                };
                let _ = unsafe {
                    create_pipeline_layout(
                        device,
                        &raw const gpl_ci,
                        ptr::null(),
                        &raw mut glyph_pipeline_layout,
                    )
                };

                let g_vert_bytes = diam_shader_pack::spirv::emit_glyph_vert_spirv();
                let g_frag_bytes = diam_shader_pack::spirv::emit_glyph_frag_spirv();
                let g_vert_words = diam_shader_pack::spirv::bytes_to_words(&g_vert_bytes);
                let g_frag_words = diam_shader_pack::spirv::bytes_to_words(&g_frag_bytes);
                let mut g_vert_mod: VkShaderModule = 0;
                let mut g_frag_mod: VkShaderModule = 0;
                let g_vert_ci = VkShaderModuleCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    code_size: g_vert_words.len() * 4,
                    p_code: g_vert_words.as_ptr(),
                };
                let g_frag_ci = VkShaderModuleCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    code_size: g_frag_words.len() * 4,
                    p_code: g_frag_words.as_ptr(),
                };
                if glyph_pipeline_layout != 0
                    && unsafe {
                        create_shader_module(
                            device,
                            &raw const g_vert_ci,
                            ptr::null(),
                            &raw mut g_vert_mod,
                        )
                    } == VK_SUCCESS
                    && unsafe {
                        create_shader_module(
                            device,
                            &raw const g_frag_ci,
                            ptr::null(),
                            &raw mut g_frag_mod,
                        )
                    } == VK_SUCCESS
                {
                    shader_modules.push(g_vert_mod);
                    shader_modules.push(g_frag_mod);
                    let stages = [
                        VkPipelineShaderStageCreateInfo {
                            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                            p_next: ptr::null(),
                            flags: 0,
                            stage: VK_SHADER_STAGE_VERTEX_BIT,
                            module: g_vert_mod,
                            p_name: c"main".as_ptr(),
                            p_specialization_info: ptr::null(),
                        },
                        VkPipelineShaderStageCreateInfo {
                            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                            p_next: ptr::null(),
                            flags: 0,
                            stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                            module: g_frag_mod,
                            p_name: c"main".as_ptr(),
                            p_specialization_info: ptr::null(),
                        },
                    ];
                    let vertex_input = VkPipelineVertexInputStateCreateInfo {
                        s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
                        p_next: ptr::null(),
                        flags: 0,
                        vertex_binding_description_count: 0,
                        p_vertex_binding_descriptions: ptr::null(),
                        vertex_attribute_description_count: 0,
                        p_vertex_attribute_descriptions: ptr::null(),
                    };
                    let input_assembly = VkPipelineInputAssemblyStateCreateInfo {
                        s_type: VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                        p_next: ptr::null(),
                        flags: 0,
                        topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
                        primitive_restart_enable: VK_FALSE,
                    };
                    let viewport_state = VkPipelineViewportStateCreateInfo {
                        s_type: VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
                        p_next: ptr::null(),
                        flags: 0,
                        viewport_count: 1,
                        p_viewports: ptr::null(),
                        scissor_count: 1,
                        p_scissors: ptr::null(),
                    };
                    let raster = VkPipelineRasterizationStateCreateInfo {
                        s_type: VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                        p_next: ptr::null(),
                        flags: 0,
                        depth_clamp_enable: VK_FALSE,
                        rasterizer_discard_enable: VK_FALSE,
                        polygon_mode: VK_POLYGON_MODE_FILL,
                        cull_mode: VK_CULL_MODE_NONE,
                        front_face: VK_FRONT_FACE_CLOCKWISE,
                        depth_bias_enable: VK_FALSE,
                        depth_bias_constant_factor: 0.0,
                        depth_bias_clamp: 0.0,
                        depth_bias_slope_factor: 0.0,
                        line_width: 1.0,
                    };
                    let msaa = VkPipelineMultisampleStateCreateInfo {
                        s_type: VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                        p_next: ptr::null(),
                        flags: 0,
                        rasterization_samples: VK_SAMPLE_COUNT_1_BIT,
                        sample_shading_enable: VK_FALSE,
                        min_sample_shading: 1.0,
                        p_sample_mask: ptr::null(),
                        alpha_to_coverage_enable: VK_FALSE,
                        alpha_to_one_enable: VK_FALSE,
                    };
                    let blend_att = VkPipelineColorBlendAttachmentState {
                        blend_enable: 1,
                        src_color_blend_factor: VK_BLEND_FACTOR_SRC_ALPHA,
                        dst_color_blend_factor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                        color_blend_op: VK_BLEND_OP_ADD,
                        src_alpha_blend_factor: VK_BLEND_FACTOR_ONE,
                        dst_alpha_blend_factor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                        alpha_blend_op: VK_BLEND_OP_ADD,
                        color_write_mask: VK_COLOR_COMPONENT_RGBA,
                    };
                    let blend = VkPipelineColorBlendStateCreateInfo {
                        s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                        p_next: ptr::null(),
                        flags: 0,
                        logic_op_enable: VK_FALSE,
                        logic_op: 0,
                        attachment_count: 1,
                        p_attachments: &raw const blend_att,
                        blend_constants: [0.0; 4],
                    };
                    let dyn_states = [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR];
                    let dyn_state = VkPipelineDynamicStateCreateInfo {
                        s_type: VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                        p_next: ptr::null(),
                        flags: 0,
                        dynamic_state_count: 2,
                        p_dynamic_states: dyn_states.as_ptr(),
                    };
                    let color_fmt = VK_FORMAT_B8G8R8A8_UNORM;
                    let rendering_ci = VkPipelineRenderingCreateInfo {
                        s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                        p_next: ptr::null(),
                        view_mask: 0,
                        color_attachment_count: 1,
                        p_color_attachment_formats: &raw const color_fmt,
                        depth_attachment_format: 0,
                        stencil_attachment_format: 0,
                    };
                    let glyph_pipe_ci = VkGraphicsPipelineCreateInfo {
                        s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                        p_next: (&raw const rendering_ci).cast(),
                        flags: 0,
                        stage_count: 2,
                        p_stages: stages.as_ptr(),
                        p_vertex_input_state: &raw const vertex_input,
                        p_input_assembly_state: &raw const input_assembly,
                        p_tessellation_state: ptr::null(),
                        p_viewport_state: &raw const viewport_state,
                        p_rasterization_state: &raw const raster,
                        p_multisample_state: &raw const msaa,
                        p_depth_stencil_state: ptr::null(),
                        p_color_blend_state: &raw const blend,
                        p_dynamic_state: &raw const dyn_state,
                        layout: glyph_pipeline_layout,
                        render_pass: 0,
                        subpass: 0,
                        base_pipeline_handle: 0,
                        base_pipeline_index: -1,
                    };
                    let _ = unsafe {
                        create_graphics_pipelines(
                            device,
                            pipeline_cache,
                            1,
                            &raw const glyph_pipe_ci,
                            ptr::null(),
                            &raw mut glyph_pipeline,
                        )
                    };
                }
            }
        }

        let mut command_pool: VkCommandPool = 0;
        let cp_ci = VkCommandPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queue_family_index,
        };
        let _ = unsafe {
            create_command_pool(device, &raw const cp_ci, ptr::null(), &raw mut command_pool)
        };

        let mut command_buffers = vec![ptr::null_mut(); MAX_FRAMES_IN_FLIGHT];
        let alloc_info = VkCommandBufferAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: ptr::null(),
            command_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: u32::try_from(MAX_FRAMES_IN_FLIGHT).unwrap_or(2),
        };
        let _ =
            unsafe { alloc_cmd_bufs(device, &raw const alloc_info, command_buffers.as_mut_ptr()) };

        let mut image_available = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut render_finished = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut in_flight = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let sem_ci = VkSemaphoreCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
        };
        let fence_ci = VkFenceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: VK_FENCE_CREATE_SIGNALED_BIT,
        };
        for _ in 0..MAX_FRAMES_IN_FLIGHT {
            let mut s1: VkSemaphore = 0;
            let mut s2: VkSemaphore = 0;
            let mut f: VkFence = 0;
            let _ =
                unsafe { create_semaphore(device, &raw const sem_ci, ptr::null(), &raw mut s1) };
            let _ =
                unsafe { create_semaphore(device, &raw const sem_ci, ptr::null(), &raw mut s2) };
            let _ = unsafe { create_fence(device, &raw const fence_ci, ptr::null(), &raw mut f) };
            image_available.push(s1);
            render_finished.push(s2);
            in_flight.push(f);
        }

        let mut backend = Self {
            lib,
            instance,
            physical_device,
            device,
            queue,
            queue_family_index,
            surface,
            swapchain: 0,
            swapchain_extent: VkExtent2D {
                width: width.max(1),
                height: height.max(1),
            },
            swapchain_images: Vec::new(),
            swapchain_views: Vec::new(),
            pipeline_cache,
            shader_modules,
            pipeline_layout,
            pipeline,
            glyph_atlas_image,
            glyph_atlas_memory,
            glyph_atlas_view,
            glyph_sampler,
            glyph_desc_set_layout,
            glyph_desc_pool,
            glyph_desc_set,
            glyph_pipeline_layout,
            glyph_pipeline,
            glyph_staging_buffer,
            glyph_staging_memory,
            glyph_atlas_initialized: false,
            command_pool,
            command_buffers,
            image_available,
            render_finished,
            in_flight,
            current_frame: 0,
            tier,
            fns,
        };
        backend.recreate_swapchain(width.max(1), height.max(1))?;
        Ok(backend)
    }

    #[allow(clippy::too_many_lines)]
    fn recreate_swapchain(&mut self, width: u32, height: u32) -> Result<(), DiamUiError> {
        let _ = unsafe { (self.fns.device_wait_idle)(self.device) };
        for view in self.swapchain_views.drain(..) {
            unsafe { (self.fns.destroy_image_view)(self.device, view, ptr::null()) };
        }
        let old_swapchain = self.swapchain;

        let mut caps: VkSurfaceCapabilitiesKHR = unsafe { mem::zeroed() };
        if unsafe {
            (self.fns.get_surface_caps_khr)(self.physical_device, self.surface, &raw mut caps)
        } != VK_SUCCESS
        {
            return Err(DiamUiError::PlatformInitFailed);
        }
        let extent = if caps.current_extent.width == u32::MAX {
            VkExtent2D {
                width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        } else {
            caps.current_extent
        };
        if extent.width == 0 || extent.height == 0 {
            return Ok(());
        }

        let min_images = caps.min_image_count.saturating_add(1);
        let image_count = if caps.max_image_count > 0 {
            min_images.min(caps.max_image_count)
        } else {
            min_images
        };
        let sc_ci = VkSwapchainCreateInfoKHR {
            s_type: VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
            p_next: ptr::null(),
            flags: 0,
            surface: self.surface,
            min_image_count: image_count,
            image_format: VK_FORMAT_B8G8R8A8_UNORM,
            image_color_space: VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
            image_extent: extent,
            image_array_layers: 1,
            image_usage: VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            image_sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
            pre_transform: VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
            composite_alpha: if (caps.supported_composite_alpha
                & VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR)
                != 0
            {
                VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR
            } else if (caps.supported_composite_alpha & VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR)
                != 0
            {
                VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR
            } else {
                VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
            },
            present_mode: VK_PRESENT_MODE_FIFO_KHR,
            clipped: 1,
            old_swapchain,
        };
        let mut new_sc: VkSwapchainKHR = 0;
        let rc = unsafe {
            (self.fns.create_swapchain_khr)(
                self.device,
                &raw const sc_ci,
                ptr::null(),
                &raw mut new_sc,
            )
        };
        if old_swapchain != 0 {
            unsafe { (self.fns.destroy_swapchain_khr)(self.device, old_swapchain, ptr::null()) };
        }
        if rc != VK_SUCCESS {
            return Err(DiamUiError::PlatformInitFailed);
        }
        self.swapchain = new_sc;
        self.swapchain_extent = extent;

        let mut sc_img_count: u32 = 0;
        let _ = unsafe {
            (self.fns.get_swapchain_images_khr)(
                self.device,
                self.swapchain,
                &raw mut sc_img_count,
                ptr::null_mut(),
            )
        };
        self.swapchain_images.clear();
        self.swapchain_images.resize(sc_img_count as usize, 0);
        let _ = unsafe {
            (self.fns.get_swapchain_images_khr)(
                self.device,
                self.swapchain,
                &raw mut sc_img_count,
                self.swapchain_images.as_mut_ptr(),
            )
        };
        for &img in &self.swapchain_images {
            let iv_ci = VkImageViewCreateInfo {
                s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                image: img,
                view_type: VK_IMAGE_VIEW_TYPE_2D,
                format: VK_FORMAT_B8G8R8A8_UNORM,
                components: VkComponentMapping {
                    r: VK_COMPONENT_SWIZZLE_IDENTITY,
                    g: VK_COMPONENT_SWIZZLE_IDENTITY,
                    b: VK_COMPONENT_SWIZZLE_IDENTITY,
                    a: VK_COMPONENT_SWIZZLE_IDENTITY,
                },
                subresource_range: VkImageSubresourceRange {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                },
            };
            let mut view: VkImageView = 0;
            if unsafe {
                (self.fns.create_image_view)(
                    self.device,
                    &raw const iv_ci,
                    ptr::null(),
                    &raw mut view,
                )
            } == VK_SUCCESS
            {
                self.swapchain_views.push(view);
            }
        }
        Ok(())
    }
}

unsafe fn create_surface(
    gipa: PfnGetInstanceProcAddr,
    instance: VkInstance,
    handle: NativeWindowHandle,
) -> Result<VkSurfaceKHR, DiamUiError> {
    let mut surface: VkSurfaceKHR = 0;
    match handle {
        NativeWindowHandle::Win32 { hinstance, hwnd } => {
            type Pfn = unsafe extern "system" fn(
                VkInstance,
                *const VkWin32SurfaceCreateInfoKHR,
                *const c_void,
                *mut VkSurfaceKHR,
            ) -> VkResult;
            let create: Pfn = unsafe { load_fn(gipa, instance, c"vkCreateWin32SurfaceKHR") }
                .ok_or(DiamUiError::PlatformInitFailed)?;
            let ci = VkWin32SurfaceCreateInfoKHR {
                s_type: VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR,
                p_next: ptr::null(),
                flags: 0,
                hinstance: hinstance as *mut c_void,
                hwnd: hwnd as *mut c_void,
            };
            if unsafe { create(instance, &raw const ci, ptr::null(), &raw mut surface) }
                != VK_SUCCESS
            {
                return Err(DiamUiError::PlatformInitFailed);
            }
        }
        NativeWindowHandle::Wayland {
            display,
            surface: wl_surface,
        } => {
            type Pfn = unsafe extern "system" fn(
                VkInstance,
                *const VkWaylandSurfaceCreateInfoKHR,
                *const c_void,
                *mut VkSurfaceKHR,
            ) -> VkResult;
            let create: Pfn = unsafe { load_fn(gipa, instance, c"vkCreateWaylandSurfaceKHR") }
                .ok_or(DiamUiError::PlatformInitFailed)?;
            let ci = VkWaylandSurfaceCreateInfoKHR {
                s_type: VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR,
                p_next: ptr::null(),
                flags: 0,
                display: display as *mut c_void,
                surface: wl_surface as *mut c_void,
            };
            if unsafe { create(instance, &raw const ci, ptr::null(), &raw mut surface) }
                != VK_SUCCESS
            {
                return Err(DiamUiError::PlatformInitFailed);
            }
        }
        NativeWindowHandle::X11 { display, window } => {
            type Pfn = unsafe extern "system" fn(
                VkInstance,
                *const VkXlibSurfaceCreateInfoKHR,
                *const c_void,
                *mut VkSurfaceKHR,
            ) -> VkResult;
            let create: Pfn = unsafe { load_fn(gipa, instance, c"vkCreateXlibSurfaceKHR") }
                .ok_or(DiamUiError::PlatformInitFailed)?;
            let ci = VkXlibSurfaceCreateInfoKHR {
                s_type: VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR,
                p_next: ptr::null(),
                flags: 0,
                dpy: display as *mut c_void,
                window,
            };
            if unsafe { create(instance, &raw const ci, ptr::null(), &raw mut surface) }
                != VK_SUCCESS
            {
                return Err(DiamUiError::PlatformInitFailed);
            }
        }
        NativeWindowHandle::Headless => return Err(DiamUiError::PlatformInitFailed),
    }
    Ok(surface)
}

impl RenderBackend for VulkanBackend {
    fn hardware_tier(&self) -> HardwareTier {
        self.tier
    }

    fn resize(&mut self, width: u32, height: u32) -> Result<(), DiamUiError> {
        self.recreate_swapchain(width, height)
    }

    #[allow(clippy::too_many_lines)]
    fn render_frame(&mut self, packet: &FramePacket) -> Result<FrameStats, DiamUiError> {
        let start = std::time::Instant::now();
        let fi = self.current_frame % MAX_FRAMES_IN_FLIGHT;
        let fence = self.in_flight.get(fi).copied().unwrap_or(0);
        let img_avail = self.image_available.get(fi).copied().unwrap_or(0);
        let render_done = self.render_finished.get(fi).copied().unwrap_or(0);
        let cmd = self
            .command_buffers
            .get(fi)
            .copied()
            .unwrap_or(ptr::null_mut());

        let _ =
            unsafe { (self.fns.wait_for_fences)(self.device, 1, &raw const fence, 1, u64::MAX) };
        let mut image_index: u32 = 0;
        let acq = unsafe {
            (self.fns.acquire_next_image_khr)(
                self.device,
                self.swapchain,
                u64::MAX,
                img_avail,
                0,
                &raw mut image_index,
            )
        };
        if acq == VK_ERROR_OUT_OF_DATE_KHR {
            self.recreate_swapchain(packet.width.max(1), packet.height.max(1))?;
            return Ok(FrameStats::default());
        }

        let _ = unsafe { (self.fns.reset_fences)(self.device, 1, &raw const fence) };
        let _ = unsafe { (self.fns.reset_command_buffer)(cmd, 0) };
        let begin_info = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: ptr::null(),
        };
        let _ = unsafe { (self.fns.begin_command_buffer)(cmd, &raw const begin_info) };

        let image = self
            .swapchain_images
            .get(image_index as usize)
            .copied()
            .unwrap_or(0);
        let view = self
            .swapchain_views
            .get(image_index as usize)
            .copied()
            .unwrap_or(0);
        let range = VkImageSubresourceRange {
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let to_color = VkImageMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: 0,
            dst_access_mask: VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
            new_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            image,
            subresource_range: VkImageSubresourceRange { ..range },
        };
        unsafe {
            (self.fns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                0,
                0,
                ptr::null(),
                0,
                ptr::null(),
                1,
                &raw const to_color,
            );
        }

        let color_att = VkRenderingAttachmentInfo {
            s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            p_next: ptr::null(),
            image_view: view,
            image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            resolve_mode: 0,
            resolve_image_view: 0,
            resolve_image_layout: 0,
            load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
            store_op: VK_ATTACHMENT_STORE_OP_STORE,
            clear_value: VkClearValue {
                color: [0.03, 0.04, 0.07, 0.55],
            },
        };
        let render_info = VkRenderingInfo {
            s_type: VK_STRUCTURE_TYPE_RENDERING_INFO,
            p_next: ptr::null(),
            flags: 0,
            render_area: VkRect2D {
                offset: VkOffset2D { x: 0, y: 0 },
                extent: self.swapchain_extent,
            },
            layer_count: 1,
            view_mask: 0,
            color_attachment_count: 1,
            p_color_attachments: &raw const color_att,
            p_depth_attachment: ptr::null(),
            p_stencil_attachment: ptr::null(),
        };
        unsafe {
            if !self.glyph_atlas_initialized
                && self.glyph_atlas_image != 0
                && self.glyph_staging_buffer != 0
            {
                let to_transfer = VkImageMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: 0,
                    dst_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                    old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                    new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    image: self.glyph_atlas_image,
                    subresource_range: VkImageSubresourceRange {
                        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                };
                (self.fns.cmd_pipeline_barrier)(
                    cmd,
                    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    1,
                    &raw const to_transfer,
                );
                let region = VkBufferImageCopy {
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: VkImageSubresourceLayers {
                        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    image_offset: VkOffset3D { x: 0, y: 0, z: 0 },
                    image_extent: VkExtent3D {
                        width: GLYPH_ATLAS_DIM,
                        height: GLYPH_ATLAS_DIM,
                        depth: 1,
                    },
                };
                (self.fns.cmd_copy_buffer_to_image)(
                    cmd,
                    self.glyph_staging_buffer,
                    self.glyph_atlas_image,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    1,
                    &raw const region,
                );
                let to_shader_read = VkImageMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                    dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
                    old_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    new_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    image: self.glyph_atlas_image,
                    subresource_range: VkImageSubresourceRange {
                        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                };
                (self.fns.cmd_pipeline_barrier)(
                    cmd,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                    0,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    1,
                    &raw const to_shader_read,
                );
                self.glyph_atlas_initialized = true;
            }

            (self.fns.cmd_begin_rendering)(cmd, &raw const render_info);
            #[allow(clippy::cast_precision_loss)]
            let fb_w = (self.swapchain_extent.width.max(1)) as f32;
            #[allow(clippy::cast_precision_loss)]
            let fb_h = (self.swapchain_extent.height.max(1)) as f32;
            let viewport = VkViewport {
                x: 0.0,
                y: 0.0,
                width: fb_w,
                height: fb_h,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let scissor = VkRect2D {
                offset: VkOffset2D { x: 0, y: 0 },
                extent: self.swapchain_extent,
            };
            if self.pipeline != 0 {
                (self.fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipeline);
                (self.fns.cmd_set_viewport)(cmd, 0, 1, &raw const viewport);
                (self.fns.cmd_set_scissor)(cmd, 0, 1, &raw const scissor);
                for inst in &packet.instances {
                    let mat_kind = (inst.material_flags >> 12) & 0x3;
                    let specular = match mat_kind {
                        2 => 0.45_f32, // Liquid Glass rim highlight
                        1 => 0.14_f32, // Acrylic soft sheen
                        _ => 0.0_f32,
                    };
                    let border_width_px = if mat_kind == 2 { 1.25_f32 } else { 1.0_f32 };
                    let push: [f32; 24] = [
                        (inst.bounds[0] / fb_w) * 2.0 - 1.0,
                        (inst.bounds[1] / fb_h) * 2.0 - 1.0,
                        (inst.bounds[2] / fb_w) * 2.0,
                        (inst.bounds[3] / fb_h) * 2.0,
                        inst.tint_rgba[0],
                        inst.tint_rgba[1],
                        inst.tint_rgba[2],
                        inst.tint_rgba[3],
                        inst.corner_radii[0],
                        inst.corner_radii[1],
                        inst.corner_radii[2],
                        inst.corner_radii[3],
                        1.0,
                        1.0,
                        1.0,
                        if mat_kind > 0 { 0.24 } else { 0.09 },
                        border_width_px,
                        0.0,
                        f32::from(mat_kind as u8),
                        specular,
                        inst.bounds[2].max(1.0),
                        inst.bounds[3].max(1.0),
                        0.0,
                        inst.refraction_ior,
                    ];
                    (self.fns.cmd_push_constants)(
                        cmd,
                        self.pipeline_layout,
                        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                        0,
                        SDF_PUSH_CONSTANT_BYTES,
                        push.as_ptr().cast::<c_void>(),
                    );
                    (self.fns.cmd_draw)(cmd, 4, 1, 0, 0);
                }
            }
            if self.glyph_pipeline != 0 && self.glyph_desc_set != 0 && !packet.glyphs.is_empty() {
                (self.fns.cmd_bind_pipeline)(
                    cmd,
                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                    self.glyph_pipeline,
                );
                (self.fns.cmd_set_viewport)(cmd, 0, 1, &raw const viewport);
                (self.fns.cmd_set_scissor)(cmd, 0, 1, &raw const scissor);
                (self.fns.cmd_bind_descriptor_sets)(
                    cmd,
                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                    self.glyph_pipeline_layout,
                    0,
                    1,
                    &raw const self.glyph_desc_set,
                    0,
                    ptr::null(),
                );
                #[allow(clippy::cast_precision_loss)]
                let atlas_dim = GLYPH_ATLAS_DIM as f32;
                for g in &packet.glyphs {
                    let [gw, gh] = g.size_xy();
                    let [u0, v0] = g.uv_min(atlas_dim);
                    let [u1, v1] = g.uv_max(atlas_dim);
                    let [cr, cg, cb, ca] = g.color_rgba8.to_le_bytes();
                    let glyph_push: [f32; 12] = [
                        (g.pos_xy[0] / fb_w) * 2.0 - 1.0,
                        (g.pos_xy[1] / fb_h) * 2.0 - 1.0,
                        (gw / fb_w) * 2.0,
                        (gh / fb_h) * 2.0,
                        u0,
                        v0,
                        u1,
                        v1,
                        f32::from(cr) / 255.0,
                        f32::from(cg) / 255.0,
                        f32::from(cb) / 255.0,
                        f32::from(ca) / 255.0,
                    ];
                    (self.fns.cmd_push_constants)(
                        cmd,
                        self.glyph_pipeline_layout,
                        VK_SHADER_STAGE_VERTEX_BIT,
                        0,
                        GLYPH_PUSH_CONSTANT_BYTES,
                        glyph_push.as_ptr().cast::<c_void>(),
                    );
                    (self.fns.cmd_draw)(cmd, 4, 1, 0, 0);
                }
            }
            (self.fns.cmd_end_rendering)(cmd);
        }

        let to_present = VkImageMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            dst_access_mask: 0,
            old_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            new_layout: VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            image,
            subresource_range: range,
        };
        unsafe {
            (self.fns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                0,
                0,
                ptr::null(),
                0,
                ptr::null(),
                1,
                &raw const to_present,
            );
        }
        let _ = unsafe { (self.fns.end_command_buffer)(cmd) };

        let wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        let submit = VkSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            p_next: ptr::null(),
            wait_semaphore_count: 1,
            p_wait_semaphores: &raw const img_avail,
            p_wait_dst_stage_mask: &raw const wait_stage,
            command_buffer_count: 1,
            p_command_buffers: &raw const cmd,
            signal_semaphore_count: 1,
            p_signal_semaphores: &raw const render_done,
        };
        let _ = unsafe { (self.fns.queue_submit)(self.queue, 1, &raw const submit, fence) };

        let present = VkPresentInfoKHR {
            s_type: VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
            p_next: ptr::null(),
            wait_semaphore_count: 1,
            p_wait_semaphores: &raw const render_done,
            swapchain_count: 1,
            p_swapchains: &raw const self.swapchain,
            p_image_indices: &raw const image_index,
            p_results: ptr::null_mut(),
        };
        let pres_rc = unsafe { (self.fns.queue_present_khr)(self.queue, &raw const present) };
        if pres_rc == VK_ERROR_OUT_OF_DATE_KHR || pres_rc == VK_SUBOPTIMAL_KHR {
            let _ = self.recreate_swapchain(packet.width.max(1), packet.height.max(1));
        }

        self.current_frame = (self.current_frame + 1) % MAX_FRAMES_IN_FLIGHT;
        let _ = self.queue_family_index;
        let _ = VK_FALSE;
        #[allow(clippy::cast_possible_truncation)]
        let frame_ms = start.elapsed().as_secs_f32() * 1000.0;
        Ok(FrameStats {
            frame_ms,
            culled_instances: 0,
            dirty_tiles: packet.instances.len(),
            device_recovered: false,
        })
    }
}

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.fns.device_wait_idle)(self.device);
            for &s in &self.image_available {
                if s != 0 {
                    (self.fns.destroy_semaphore)(self.device, s, ptr::null());
                }
            }
            for &s in &self.render_finished {
                if s != 0 {
                    (self.fns.destroy_semaphore)(self.device, s, ptr::null());
                }
            }
            for &f in &self.in_flight {
                if f != 0 {
                    (self.fns.destroy_fence)(self.device, f, ptr::null());
                }
            }
            if self.command_pool != 0 {
                (self.fns.destroy_command_pool)(self.device, self.command_pool, ptr::null());
            }
            if self.pipeline != 0 {
                (self.fns.destroy_pipeline)(self.device, self.pipeline, ptr::null());
            }
            if self.pipeline_layout != 0 {
                (self.fns.destroy_pipeline_layout)(self.device, self.pipeline_layout, ptr::null());
            }
            if self.glyph_pipeline != 0 {
                (self.fns.destroy_pipeline)(self.device, self.glyph_pipeline, ptr::null());
            }
            if self.glyph_pipeline_layout != 0 {
                (self.fns.destroy_pipeline_layout)(
                    self.device,
                    self.glyph_pipeline_layout,
                    ptr::null(),
                );
            }
            if self.glyph_desc_pool != 0 {
                (self.fns.destroy_descriptor_pool)(self.device, self.glyph_desc_pool, ptr::null());
            }
            if self.glyph_desc_set_layout != 0 {
                (self.fns.destroy_descriptor_set_layout)(
                    self.device,
                    self.glyph_desc_set_layout,
                    ptr::null(),
                );
            }
            if self.glyph_sampler != 0 {
                (self.fns.destroy_sampler)(self.device, self.glyph_sampler, ptr::null());
            }
            if self.glyph_atlas_view != 0 {
                (self.fns.destroy_image_view)(self.device, self.glyph_atlas_view, ptr::null());
            }
            if self.glyph_atlas_image != 0 {
                (self.fns.destroy_image)(self.device, self.glyph_atlas_image, ptr::null());
            }
            if self.glyph_atlas_memory != 0 {
                (self.fns.free_memory)(self.device, self.glyph_atlas_memory, ptr::null());
            }
            if self.glyph_staging_buffer != 0 {
                (self.fns.destroy_buffer)(self.device, self.glyph_staging_buffer, ptr::null());
            }
            if self.glyph_staging_memory != 0 {
                (self.fns.free_memory)(self.device, self.glyph_staging_memory, ptr::null());
            }
            for &sm in &self.shader_modules {
                if sm != 0 {
                    (self.fns.destroy_shader_module)(self.device, sm, ptr::null());
                }
            }
            if self.pipeline_cache != 0 {
                (self.fns.destroy_pipeline_cache)(self.device, self.pipeline_cache, ptr::null());
            }
            for &v in &self.swapchain_views {
                if v != 0 {
                    (self.fns.destroy_image_view)(self.device, v, ptr::null());
                }
            }
            if self.swapchain != 0 {
                (self.fns.destroy_swapchain_khr)(self.device, self.swapchain, ptr::null());
            }
            if !self.device.is_null() {
                (self.fns.destroy_device)(self.device, ptr::null());
            }
            if self.surface != 0 {
                (self.fns.destroy_surface_khr)(self.instance, self.surface, ptr::null());
            }
            if !self.instance.is_null() {
                (self.fns.destroy_instance)(self.instance, ptr::null());
            }
            unload_vulkan_library(self.lib);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::{
        VK_KHR_ANDROID_SURFACE_EXTENSION_NAME, VulkanBackend, VulkanLoader, load_pipeline_cache,
        save_pipeline_cache, select_tbdr_attachment_policy,
    };
    use crate::HardwareTier;
    use diam_ui_hal::NativeWindowHandle;

    #[test]
    fn tbdr_memoryless_attachment_policy() {
        assert_eq!(
            VK_KHR_ANDROID_SURFACE_EXTENSION_NAME,
            "VK_KHR_android_surface"
        );
        let mobile_transient =
            select_tbdr_attachment_policy(HardwareTier::Tier1ModernUma, true, true);
        assert!(mobile_transient.lazily_allocated);
        assert!(mobile_transient.load_op_dont_care);
        assert!(mobile_transient.store_op_dont_care);

        let desktop_transient =
            select_tbdr_attachment_policy(HardwareTier::Tier0DiscreteUltra, false, true);
        assert!(!desktop_transient.lazily_allocated);
        assert!(!desktop_transient.load_op_dont_care);
        assert!(!desktop_transient.store_op_dont_care);

        let mobile_persistent =
            select_tbdr_attachment_policy(HardwareTier::Tier2PotatoIGPU, true, false);
        assert!(!mobile_persistent.lazily_allocated);
    }

    #[test]
    fn vulkan_loader_probe_and_headless_reject() {
        let _loader = VulkanLoader::probe();
        assert!(VulkanBackend::new(640, 480, NativeWindowHandle::Headless).is_err());
    }

    #[test]
    fn pipeline_cache_atomic_save_load_and_corruption_rejection() {
        let mut path = std::env::temp_dir();
        path.push("diam_ui_test_vk_cache.bin");
        let payload = b"vulkan-pipeline-cache-bytes";
        save_pipeline_cache(&path, payload).unwrap();
        assert_eq!(
            load_pipeline_cache(&path).as_deref(),
            Some(payload.as_slice())
        );

        let mut corrupt = std::fs::read(&path).unwrap();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0xAA;
        std::fs::write(&path, &corrupt).unwrap();
        assert!(load_pipeline_cache(&path).is_none());

        let _ = std::fs::remove_file(&path);
    }
}