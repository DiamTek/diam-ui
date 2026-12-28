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
    destroy_semaphore: PfnDestroySemaphore,
    destroy_fence: PfnDestroyFence,
    wait_for_fences: PfnWaitForFences,
    reset_fences: PfnResetFences,
    queue_submit: PfnQueueSubmit,
}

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

        let mut pipeline_layout: VkPipelineLayout = 0;
        let pl_ci = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 0,
            p_set_layouts: ptr::null(),
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        let _ = unsafe {
            create_pipeline_layout(
                device,
                &raw const pl_ci,
                ptr::null(),
                &raw mut pipeline_layout,
            )
        };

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
            composite_alpha: VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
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
                color: [0.08, 0.09, 0.12, 1.0],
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
            (self.fns.cmd_begin_rendering)(cmd, &raw const render_info);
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
            if self.pipeline_layout != 0 {
                (self.fns.destroy_pipeline_layout)(self.device, self.pipeline_layout, ptr::null());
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