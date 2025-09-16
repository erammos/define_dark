use core::ffi;
use std::{ffi::c_char, io::Cursor, mem::offset_of};

use ash::{
    Device, Entry, Instance,
    ext::debug_utils,
    khr::{surface, swapchain, xlib_surface},
    vk,
};
use glam::Mat4;
use image::GenericImageView;
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    platform::x11::EventLoopBuilderExtX11,
    raw_window_handle::{HasDisplayHandle, HasRawDisplayHandle, HasWindowHandle},
    window::{Window, WindowId},
};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Vertex {
    pos: [f32; 2],
    color: [f32; 3],
    texCoord: [f32; 2],
}
impl Vertex {
    fn get_binding_description() -> vk::VertexInputBindingDescription {
        vk::VertexInputBindingDescription::default()
            .binding(0) // The index of the buffer binding
            .stride(std::mem::size_of::<Self>() as u32) // The size of one vertex
            .input_rate(vk::VertexInputRate::VERTEX) // Move to the next data entry for each vertex
    }

    fn get_attribute_descriptions() -> [vk::VertexInputAttributeDescription; 3] {
        [
            vk::VertexInputAttributeDescription::default()
                .binding(0) // The binding this attribute comes from
                .location(0) // `layout(location = 0)` in the shader
                .format(vk::Format::R32G32_SFLOAT) // The format is two 32-bit floats
                .offset(offset_of!(Vertex, pos) as u32), // The offset of this attribute within the struct
            vk::VertexInputAttributeDescription::default()
                .binding(0) // The binding this attribute comes from
                .location(1) // `layout(location = 0)` in the shader
                .format(vk::Format::R32G32B32_SFLOAT) // The format is two 32-bit floats
                .offset(offset_of!(Vertex, color) as u32), // The offset of this attribute within the struct
            vk::VertexInputAttributeDescription::default()
                .binding(0) // The binding this attribute comes from
                .location(2) // `layout(location = 0)` in the shader
                .format(vk::Format::R32G32_SFLOAT) // The format is two 32-bit floats
                .offset(offset_of!(Vertex, texCoord) as u32), // The offset of this attribute within the struct
        ]
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct UniformBufferObject {
    mvp: Mat4,
}

// This struct will hold all our Vulkan and window state
struct RendererState {
    window: Window,
    entry: Entry,
    instance: Instance,
    surface_loader: surface::Instance,
    surface: vk::SurfaceKHR,
    pdevice: vk::PhysicalDevice,
    device: Device,
    queue: vk::Queue,
    swapchain_loader: swapchain::Device,
    swapchain: vk::SwapchainKHR,
    swapchain_images: Vec<vk::Image>,
    swapchain_image_views: Vec<vk::ImageView>,
    render_pass: vk::RenderPass,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    framebuffers: Vec<vk::Framebuffer>,
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    render_fence: vk::Fence,
    present_semaphore: vk::Semaphore,
    render_semaphore: vk::Semaphore,
    surface_resolution: vk::Extent2D,
    vertex_buffer: vk::Buffer,
    vertex_buffer_memory: vk::DeviceMemory,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    start_time: std::time::Instant,
    uniform_buffer_memory: vk::DeviceMemory,
    index_buffer: vk::Buffer,
    index_buffer_memory: vk::DeviceMemory,
}
fn find_memory_type(
    type_filter: u32,
    properties: vk::MemoryPropertyFlags,
    mem_properties: vk::PhysicalDeviceMemoryProperties,
) -> Option<u32> {
    for (i, memory_type) in mem_properties.memory_types.iter().enumerate() {
        if (type_filter & (1 << i)) != 0 && memory_type.property_flags.contains(properties) {
            return Some(i as u32);
        }
    }
    None
}
fn begin_single_time_commands(device: &Device, command_pool: vk::CommandPool) -> vk::CommandBuffer {
    let alloc_info = vk::CommandBufferAllocateInfo::default()
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_pool(command_pool)
        .command_buffer_count(1);
    let command_buffer = unsafe { device.allocate_command_buffers(&alloc_info).unwrap()[0] };

    let begin_info =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    unsafe {
        device
            .begin_command_buffer(command_buffer, &begin_info)
            .unwrap()
    };
    command_buffer
}

fn end_single_time_commands(
    device: &Device,
    command_pool: vk::CommandPool,
    queue: vk::Queue,
    command_buffer: vk::CommandBuffer,
) {
    unsafe {
        device.end_command_buffer(command_buffer).unwrap();
        let cb = [command_buffer];
        let submit_info = vk::SubmitInfo::default().command_buffers(&cb);
        device
            .queue_submit(queue, &[submit_info], vk::Fence::null())
            .unwrap();
        device.queue_wait_idle(queue).unwrap();
        device.free_command_buffers(command_pool, &[command_buffer]);
    }
}

// Helper for transitioning image layouts
fn transition_image_layout(
    device: &Device,
    command_buffer: vk::CommandBuffer,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
) {
    let (src_access_mask, dst_access_mask, src_stage_mask, dst_stage_mask) =
        match (old_layout, new_layout) {
            (vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL) => (
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
            ),
            (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL) => (
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
            ),
            _ => panic!("Unsupported layout transition!"),
        };

    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_mip_level(0)
                .level_count(1)
                .base_array_layer(0)
                .layer_count(1),
        )
        .src_access_mask(src_access_mask)
        .dst_access_mask(dst_access_mask);

    unsafe {
        device.cmd_pipeline_barrier(
            command_buffer,
            src_stage_mask,
            dst_stage_mask,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );
    }
}

// Helper for copying buffer to image
fn copy_buffer_to_image(
    device: &Device,
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    image: vk::Image,
    width: u32,
    height: u32,
) {
    let region = vk::BufferImageCopy::default()
        .buffer_offset(0)
        .buffer_row_length(0)
        .buffer_image_height(0)
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .mip_level(0)
                .base_array_layer(0)
                .layer_count(1),
        )
        .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
        .image_extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        });

    unsafe {
        device.cmd_copy_buffer_to_image(
            command_buffer,
            buffer,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        );
    }
}
impl RendererState {
    fn create_buffer<T: Copy>(
        device: &Device,
        mem_properties: vk::PhysicalDeviceMemoryProperties,
        data: &[T],
        usage: vk::BufferUsageFlags,
    ) -> (vk::Buffer, vk::DeviceMemory) {
        unsafe {
            let buffer_size = (std::mem::size_of::<T>() * data.len()) as u64;

            let buffer_info = vk::BufferCreateInfo::default()
                .size(buffer_size)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = device.create_buffer(&buffer_info, None).unwrap();

            let mem_requirements = device.get_buffer_memory_requirements(buffer);
            let memory_type_index = find_memory_type(
                mem_requirements.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                mem_properties,
            )
            .expect("Failed to find suitable memory type.");

            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(mem_requirements.size)
                .memory_type_index(memory_type_index);
            let buffer_memory = device.allocate_memory(&alloc_info, None).unwrap();
            device.bind_buffer_memory(buffer, buffer_memory, 0).unwrap();

            // Copy the data
            let data_ptr = device
                .map_memory(buffer_memory, 0, buffer_size, vk::MemoryMapFlags::empty())
                .unwrap();
            let mut align =
                ash::util::Align::new(data_ptr, std::mem::align_of::<T>() as u64, buffer_size);
            align.copy_from_slice(data);
            device.unmap_memory(buffer_memory);

            (buffer, buffer_memory)
        }
    }
    fn new(event_loop: &ActiveEventLoop) -> Self {
        unsafe {
            let window_width = 800;
            let window_height = 600;
            let window = event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("Vulkan Renderer")
                        .with_inner_size(winit::dpi::LogicalSize::new(window_width, window_height)),
                )
                .unwrap();
            let entry = Entry::load().expect("Failed to load Vulkan");
            let app_info = vk::ApplicationInfo::default()
                .application_name(c"Vulkan App")
                .application_version(0)
                .engine_name(c"Vulkan Engine")
                .engine_version(0)
                .api_version(vk::make_api_version(0, 1, 0, 0));

            let layers_names_raw: Vec<*const c_char> = [c"VK_LAYER_KHRONOS_validation"]
                .iter()
                .map(|raw_name| raw_name.as_ptr())
                .collect();

            let mut extension_names = ash_window::enumerate_required_extensions(
                window.display_handle().unwrap().as_raw(),
            )
            .unwrap()
            .to_vec();

            //  extension_names.push(debug_utils::NAME.as_ptr());
            println!("--- Available Extensions ---");
            let available_extensions = entry
                .enumerate_instance_extension_properties(None)
                .expect("Failed to enumerate instance extensions");
            for ext in &available_extensions {
                let name = unsafe { std::ffi::CStr::from_ptr(ext.extension_name.as_ptr()) };
                println!("  {}", name.to_string_lossy());
            }

            println!("\n--- Requested Extensions ---");
            for &ext_ptr in &extension_names {
                let name = unsafe { std::ffi::CStr::from_ptr(ext_ptr) };
                println!("  {}", name.to_string_lossy());
            }
            let create_info = vk::InstanceCreateInfo::default()
                .application_info(&app_info)
                //   .enabled_layer_names(&layers_names_raw)
                .enabled_extension_names(&extension_names)
                .flags(vk::InstanceCreateFlags::default());

            let instance: Instance = entry
                .create_instance(&create_info, None)
                .expect("Instance Creation Failed");

            let surface = ash_window::create_surface(
                &entry,
                &instance,
                window.display_handle().unwrap().as_raw(),
                window.window_handle().unwrap().as_raw(),
                None,
            )
            .unwrap();
            let pdevices = instance
                .enumerate_physical_devices()
                .expect("Physical device error");
            let surface_loader = surface::Instance::new(&entry, &instance);
            let (pdevice, queue_family_index) = pdevices
                .iter()
                .find_map(|pdevice| {
                    instance
                        .get_physical_device_queue_family_properties(*pdevice)
                        .iter()
                        .enumerate()
                        .find_map(|(index, info)| {
                            let supports_graphic_and_surface =
                                info.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                                    && surface_loader
                                        .get_physical_device_surface_support(
                                            *pdevice,
                                            index as u32,
                                            surface,
                                        )
                                        .unwrap();
                            if supports_graphic_and_surface {
                                Some((*pdevice, index))
                            } else {
                                None
                            }
                        })
                })
                .expect("Couldn't find suitable device.");
            let queue_family_index = queue_family_index as u32;
            let device_extension_names_raw = [
                swapchain::NAME.as_ptr(),
                #[cfg(any(target_os = "macos", target_os = "ios"))]
                ash::khr::portability_subset::NAME.as_ptr(),
            ];
            let features = vk::PhysicalDeviceFeatures {
                shader_clip_distance: 1,
                ..Default::default()
            };
            let priorities = [1.0];

            let queue_info = vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family_index)
                .queue_priorities(&priorities);

            let device_create_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(std::slice::from_ref(&queue_info))
                .enabled_extension_names(&device_extension_names_raw)
                .enabled_features(&features);

            let device: Device = instance
                .create_device(pdevice, &device_create_info, None)
                .unwrap();
            let surface_format = surface_loader
                .get_physical_device_surface_formats(pdevice, surface)
                .unwrap()[0];

            let surface_capabilities = surface_loader
                .get_physical_device_surface_capabilities(pdevice, surface)
                .unwrap();

            let mut desired_image_count = surface_capabilities.min_image_count + 1;
            if surface_capabilities.max_image_count > 0
                && desired_image_count > surface_capabilities.max_image_count
            {
                desired_image_count = surface_capabilities.max_image_count;
            }
            let surface_resolution = match surface_capabilities.current_extent.width {
                u32::MAX => vk::Extent2D {
                    width: window_width,
                    height: window_height,
                },
                _ => surface_capabilities.current_extent,
            };
            let pre_transform = if surface_capabilities
                .supported_transforms
                .contains(vk::SurfaceTransformFlagsKHR::IDENTITY)
            {
                vk::SurfaceTransformFlagsKHR::IDENTITY
            } else {
                surface_capabilities.current_transform
            };
            let present_modes = surface_loader
                .get_physical_device_surface_present_modes(pdevice, surface)
                .unwrap();

            let queue = device.get_device_queue(queue_family_index, 0);
            let present_mode = present_modes
                .iter()
                .cloned()
                .find(|&mode| mode == vk::PresentModeKHR::MAILBOX)
                .unwrap_or(vk::PresentModeKHR::FIFO);
            let swapchain_loader = swapchain::Device::new(&instance, &device);
            let swapchain_create_info = vk::SwapchainCreateInfoKHR::default()
                .surface(surface)
                .min_image_count(desired_image_count)
                .image_color_space(surface_format.color_space)
                .image_format(surface_format.format)
                .image_extent(surface_resolution)
                .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
                .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                .pre_transform(pre_transform)
                .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
                .present_mode(present_mode)
                .clipped(true)
                .image_array_layers(1);
            let swapchain = swapchain_loader
                .create_swapchain(&swapchain_create_info, None)
                .unwrap();
            let swapchain_images = swapchain_loader.get_swapchain_images(swapchain).unwrap();

            let swapchain_image_views: Vec<vk::ImageView> = swapchain_images
                .iter()
                .map(|&image| {
                    let create_info = vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(surface_format.format)
                        .components(vk::ComponentMapping::default())
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .base_mip_level(0)
                                .level_count(1)
                                .base_array_layer(0)
                                .layer_count(1),
                        );
                    device.create_image_view(&create_info, None).unwrap()
                })
                .collect();

            let color_attachment = vk::AttachmentDescription::default()
                .format(surface_format.format) // Use the swapchain's format
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR) // Clear the screen before drawing
                .store_op(vk::AttachmentStoreOp::STORE) // Store the results
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::PRESENT_SRC_KHR); // Ready for presentation

            let color_attachment_ref = vk::AttachmentReference::default()
                .attachment(0)
                .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);

            let subpass = vk::SubpassDescription::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .color_attachments(std::slice::from_ref(&color_attachment_ref));

            let dependency = vk::SubpassDependency::default()
                .src_subpass(vk::SUBPASS_EXTERNAL)
                .dst_subpass(0)
                .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags::empty())
                .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE);

            let render_pass_info = vk::RenderPassCreateInfo::default()
                .attachments(std::slice::from_ref(&color_attachment))
                .subpasses(std::slice::from_ref(&subpass))
                .dependencies(std::slice::from_ref(&dependency));

            let render_pass = device.create_render_pass(&render_pass_info, None).unwrap();

            let vert_shader_bytes = include_bytes!("vert.spv");
            let frag_shader_bytes = include_bytes!("frag.spv");

            // Wrap the compile-time byte slices in a runtime Cursor
            let mut vert_cursor = Cursor::new(vert_shader_bytes);
            let mut frag_cursor = Cursor::new(frag_shader_bytes);

            // `read_spv` can now read from our in-memory "files"
            let vert_code =
                ash::util::read_spv(&mut vert_cursor).expect("Failed to read vertex shader cursor");
            let frag_code = ash::util::read_spv(&mut frag_cursor)
                .expect("Failed to read fragment shader cursor");

            let vert_shader_module = {
                let create_info = vk::ShaderModuleCreateInfo::default().code(&vert_code);
                device.create_shader_module(&create_info, None).unwrap()
            };
            let frag_shader_module = {
                let create_info = vk::ShaderModuleCreateInfo::default().code(&frag_code);
                device.create_shader_module(&create_info, None).unwrap()
            };
            let shader_stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vert_shader_module)
                    .name(c"main"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(frag_shader_module)
                    .name(c"main"),
            ];
            let binding_description = Vertex::get_binding_description();
            let attribute_descriptions = Vertex::get_attribute_descriptions();

            let vertex_input_info = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(std::slice::from_ref(&binding_description))
                .vertex_attribute_descriptions(&attribute_descriptions);

            let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
                .primitive_restart_enable(false);
            let viewport = vk::Viewport::default()
                .x(0.0)
                .y(0.0)
                .width(surface_resolution.width as f32)
                .height(surface_resolution.height as f32)
                .min_depth(0.0)
                .max_depth(1.0);

            let scissor = vk::Rect2D::default()
                .offset(vk::Offset2D::default())
                .extent(surface_resolution);

            let viewport_state = vk::PipelineViewportStateCreateInfo::default()
                .viewports(std::slice::from_ref(&viewport))
                .scissors(std::slice::from_ref(&scissor));
            let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
                .depth_clamp_enable(false)
                .rasterizer_discard_enable(false)
                .polygon_mode(vk::PolygonMode::FILL) // Fill the triangles, not wireframe
                .line_width(1.0)
                .cull_mode(vk::CullModeFlags::BACK) // Don't draw back-facing triangles
                .front_face(vk::FrontFace::CLOCKWISE)
                .depth_bias_enable(false);

            let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
                .sample_shading_enable(false)
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);

            // --- Color Blending ---
            let color_blend_attachment = vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)
                .blend_enable(false);

            let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
                .logic_op_enable(false)
                .attachments(std::slice::from_ref(&color_blend_attachment));

            let ubo_layout_binding = vk::DescriptorSetLayoutBinding::default()
                .binding(0) // Corresponds to `layout(binding = 0)` in the shader
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1) // We are binding one UBO
                .stage_flags(vk::ShaderStageFlags::VERTEX);

            let sampler_layout_binding = vk::DescriptorSetLayoutBinding::default()
                .binding(1) // New binding for the texture
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT);

            let bindings = [ubo_layout_binding, sampler_layout_binding];
            let layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);

            let descriptor_set_layout = device
                .create_descriptor_set_layout(&layout_info, None)
                .unwrap();

            let pool_sizes = [
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::UNIFORM_BUFFER,
                    descriptor_count: 1,
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    descriptor_count: 1,
                },
            ];

            let pool_info = vk::DescriptorPoolCreateInfo::default()
                .pool_sizes(&pool_sizes)
                .max_sets(1);

            let descriptor_pool = device.create_descriptor_pool(&pool_info, None).unwrap();
            let alloc_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(descriptor_pool)
                .set_layouts(std::slice::from_ref(&descriptor_set_layout));
            let descriptor_set = device.allocate_descriptor_sets(&alloc_info).unwrap()[0];

            let vertices = [
                Vertex {
                    pos: [-0.5, -0.5],
                    color: [1.0, 0.0, 1.0],
                    texCoord: [0.0, 0.0],
                }, // Bottom-left
                Vertex {
                    pos: [0.5, -0.5], // Bottom-right
                    color: [1.0, 1.0, 1.0],
                    texCoord: [1.0, 0.0],
                },
                Vertex {
                    pos: [0.5, 0.5], // Top-right
                    color: [1.0, 1.0, 1.0],
                    texCoord: [1.0, 1.0],
                },
                Vertex {
                    pos: [-0.5, 0.5], // Top-left
                    color: [1.0, 1.0, 1.0],
                    texCoord: [0.0, 1.0],
                },
            ];
            let indices: [u32; 6] = [0, 1, 2, 2, 3, 0];

            let mem_properties = instance.get_physical_device_memory_properties(pdevice);
            let (vertex_buffer, vertex_buffer_memory) = RendererState::create_buffer(
                &device,
                mem_properties,
                &vertices,
                vk::BufferUsageFlags::VERTEX_BUFFER,
            );

            let (index_buffer, index_buffer_memory) = RendererState::create_buffer(
                &device,
                mem_properties,
                &indices,
                vk::BufferUsageFlags::INDEX_BUFFER,
            );
            let ubo = UniformBufferObject {
                mvp: Mat4::IDENTITY,
            };

            // Use our helper to create the buffer
            let (uniform_buffer, uniform_buffer_memory) = RendererState::create_buffer(
                &device,
                mem_properties,
                &[ubo], // We pass the initial data as a slice
                vk::BufferUsageFlags::UNIFORM_BUFFER,
            );
            let pool_info = vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                .queue_family_index(queue_family_index);

            let command_pool = device.create_command_pool(&pool_info, None).unwrap();

            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);

            let command_buffer = device.allocate_command_buffers(&alloc_info).unwrap()[0];
            let image_file = image::open("sprite.png").expect("Failed to open texture file.");
            let image_data = image_file.to_rgba8();
            let image_dims = image_file.dimensions();
            let image_size = (image_dims.0 * image_dims.1 * 4) as u64;

            let image_info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .extent(vk::Extent3D {
                    width: image_dims.0,
                    height: image_dims.1,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .format(vk::Format::R8G8B8A8_SRGB)
                .tiling(vk::ImageTiling::OPTIMAL)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .samples(vk::SampleCountFlags::TYPE_1);

            let texture_image = device.create_image(&image_info, None).unwrap();

            // --- Allocate Memory for the Image ---
            let mem_requirements = device.get_image_memory_requirements(texture_image);
            // mem_properties is already available from our buffer creation
            let memory_type_index = find_memory_type(
                mem_requirements.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL, // We want the fastest memory
                mem_properties,
            )
            .expect("Failed to find suitable memory type for texture image.");

            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(mem_requirements.size)
                .memory_type_index(memory_type_index);

            let texture_image_memory = device.allocate_memory(&alloc_info, None).unwrap();

            device
                .bind_image_memory(texture_image, texture_image_memory, 0)
                .unwrap();

            let staging_buffer_usage = vk::BufferUsageFlags::TRANSFER_SRC;
            let (staging_buffer, staging_buffer_memory) = RendererState::create_buffer(
                &device,
                mem_properties,
                &image_data.into_raw(), // Pass the raw pixel data
                staging_buffer_usage,
            );

            // We now need to record and execute a command buffer to transition the image
            // layout and copy the buffer data to the image.
            let command_buffer = begin_single_time_commands(&device, command_pool);

            // Transition the image layout to be ready for copying
            transition_image_layout(
                &device,
                command_buffer,
                texture_image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );

            // Copy the data
            copy_buffer_to_image(
                &device,
                command_buffer,
                staging_buffer,
                texture_image,
                image_dims.0,
                image_dims.1,
            );

            // Transition the image layout to be ready for shader access
            transition_image_layout(
                &device,
                command_buffer,
                texture_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );

            end_single_time_commands(&device, command_pool, queue, command_buffer);

            // Clean up the staging buffer and its memory
            device.destroy_buffer(staging_buffer, None);
            device.free_memory(staging_buffer_memory, None);
            let view_info = vk::ImageViewCreateInfo::default()
                .image(texture_image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_SRGB)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .base_mip_level(0)
                        .level_count(1)
                        .base_array_layer(0)
                        .layer_count(1),
                );
            let texture_image_view = device.create_image_view(&view_info, None).unwrap();

            // --- Create Texture Sampler ---
            let sampler_info = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR) // How to render when image is magnified
                .min_filter(vk::Filter::LINEAR) // How to render when image is minified
                .address_mode_u(vk::SamplerAddressMode::REPEAT)
                .address_mode_v(vk::SamplerAddressMode::REPEAT)
                .address_mode_w(vk::SamplerAddressMode::REPEAT)
                .anisotropy_enable(true)
                .max_anisotropy(16.0) // Can query device for max value
                .border_color(vk::BorderColor::INT_OPAQUE_BLACK)
                .unnormalized_coordinates(false)
                .compare_enable(false)
                .compare_op(vk::CompareOp::ALWAYS)
                .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                .mip_lod_bias(0.0)
                .min_lod(0.0)
                .max_lod(0.0);
            let texture_sampler = device.create_sampler(&sampler_info, None).unwrap();
            let layouts = [descriptor_set_layout];
            let pipeline_layout_info =
                vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
            let buffer_info = vk::DescriptorBufferInfo::default()
                .buffer(uniform_buffer)
                .offset(0)
                .range(std::mem::size_of::<UniformBufferObject>() as u64);

            let image_info = vk::DescriptorImageInfo::default()
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image_view(texture_image_view)
                .sampler(texture_sampler);

            let ubo_write_set = vk::WriteDescriptorSet::default()
                .dst_set(descriptor_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(std::slice::from_ref(&buffer_info));

            let sampler_write_set = vk::WriteDescriptorSet::default()
                .dst_set(descriptor_set)
                .dst_binding(1) // The new binding
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(std::slice::from_ref(&image_info));

            let write_sets = [ubo_write_set, sampler_write_set];

            device.update_descriptor_sets(&write_sets, &[]);
            let graphics_pipeline_layout = device
                .create_pipeline_layout(&pipeline_layout_info, None)
                .unwrap();

            let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&shader_stages)
                .vertex_input_state(&vertex_input_info)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&rasterizer)
                .multisample_state(&multisampling)
                .color_blend_state(&color_blending)
                .layout(graphics_pipeline_layout)
                .render_pass(render_pass) // Use the one we created earlier
                .subpass(0);

            let graphics_pipeline = device
                .create_graphics_pipelines(
                    vk::PipelineCache::null(),
                    std::slice::from_ref(&pipeline_info),
                    None,
                )
                .expect("Failed to create graphics pipeline")[0]; // It returns a Vec, we take the first

            // --- Cleanup Shader Modules ---
            // Now that the pipeline is created, we don't need the modules anymore.
            device.destroy_shader_module(frag_shader_module, None);
            device.destroy_shader_module(vert_shader_module, None);

            let framebuffers: Vec<vk::Framebuffer> = swapchain_image_views
                .iter()
                .map(|&view| {
                    let attachments = [view];
                    let create_info = vk::FramebufferCreateInfo::default()
                        .render_pass(render_pass)
                        .attachments(&attachments)
                        .width(surface_resolution.width)
                        .height(surface_resolution.height)
                        .layers(1);
                    device.create_framebuffer(&create_info, None).unwrap()
                })
                .collect();

            let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
            let render_fence = device.create_fence(&fence_info, None).unwrap();

            let semaphore_info = vk::SemaphoreCreateInfo::default();
            let present_semaphore = device.create_semaphore(&semaphore_info, None).unwrap();
            let render_semaphore = device.create_semaphore(&semaphore_info, None).unwrap();

            // --- Vulkan Instance Creation ---
            Self {
                window,
                entry,
                instance,
                surface_loader,
                surface_resolution,
                surface,
                pdevice,
                device,
                queue,
                swapchain_loader,
                swapchain,
                swapchain_images,
                swapchain_image_views,
                render_pass,
                descriptor_pool,
                descriptor_set,
                pipeline_layout: graphics_pipeline_layout,
                pipeline: graphics_pipeline,
                framebuffers,
                command_pool,
                command_buffer,
                render_fence,
                present_semaphore,
                render_semaphore,
                vertex_buffer,
                vertex_buffer_memory,
                uniform_buffer_memory,
                index_buffer,
                index_buffer_memory,
                start_time: std::time::Instant::now(),
            }
        }
    }
    fn draw_frame(&self) {
        let current_time = std::time::Instant::now();
        let elapsed = current_time.duration_since(self.start_time).as_secs_f32();

        let model = Mat4::IDENTITY;
        let model = Mat4::from_scale(glam::vec3(200.0, 200.0, 1.0));
        // For a simple 2D view, we can remove the 3D "look at" camera
        let view = Mat4::IDENTITY;

        // The key change: create an orthographic projection
        let proj = Mat4::orthographic_rh_gl(
            -400.0, // left
            400.0,  // right
            -300.0, // bottom
            300.0,  // top
            -1.0,   // near
            1.0,    // far
        );

        let ubo = UniformBufferObject {
            mvp: proj * view * model,
        };

        // Copy the new data to the buffer
        unsafe {
            let data_ptr = self
                .device
                .map_memory(
                    self.uniform_buffer_memory,
                    0,
                    std::mem::size_of::<UniformBufferObject>() as u64,
                    vk::MemoryMapFlags::empty(),
                )
                .unwrap();

            std::ptr::copy_nonoverlapping(&ubo, data_ptr as *mut UniformBufferObject, 1);

            self.device.unmap_memory(self.uniform_buffer_memory);
        }
        unsafe {
            // 1. Wait for the GPU to finish the previous frame
            self.device
                .wait_for_fences(&[self.render_fence], true, u64::MAX)
                .expect("Failed to wait for fence");
            self.device
                .reset_fences(&[self.render_fence])
                .expect("Failed to reset fence");

            // 2. Acquire the next available image from the swapchain
            let (image_index, _) = self
                .swapchain_loader
                .acquire_next_image(
                    self.swapchain,
                    u64::MAX,
                    self.present_semaphore,
                    vk::Fence::null(),
                )
                .expect("Failed to acquire swapchain image");

            // 3. Record the Command Buffer
            self.device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
                .expect("Failed to reset command buffer");

            let info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .begin_command_buffer(self.command_buffer, &info)
                .unwrap();

            let clear_value = vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0], // Black clear color
                },
            };
            let render_pass_info = vk::RenderPassBeginInfo::default()
                .render_pass(self.render_pass)
                .framebuffer(self.framebuffers[image_index as usize])
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent: self.surface_resolution, // Use the stored resolution
                })
                .clear_values(std::slice::from_ref(&clear_value));

            self.device.cmd_begin_render_pass(
                self.command_buffer,
                &render_pass_info,
                vk::SubpassContents::INLINE,
            );
            self.device.cmd_bind_pipeline(
                self.command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline,
            );
            let buffers_to_bind = [self.vertex_buffer];
            let offsets = [0];
            self.device
                .cmd_bind_vertex_buffers(self.command_buffer, 0, &buffers_to_bind, &offsets);
            self.device.cmd_bind_index_buffer(
                self.command_buffer,
                self.index_buffer,
                0,                     // offset
                vk::IndexType::UINT32, // The type of our indices
            );
            self.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0, // The first set to bind (we only have one)
                &[self.descriptor_set],
                &[], // No dynamic offsets
            );
            self.device.cmd_draw_indexed(
                self.command_buffer,
                6, // We have 6 indices to draw
                1, // instance_count
                0, // first_index
                0, // vertex_offset
                0, // first_instance
            );
            //self.device.cmd_draw(self.command_buffer, 3, 1, 0, 0); // Draw 3 vertices
            self.device.cmd_end_render_pass(self.command_buffer);
            self.device.end_command_buffer(self.command_buffer).unwrap();

            // 4. Submit the Command Buffer to the GPU
            let wait_semaphores = [self.present_semaphore];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let signal_semaphores = [self.render_semaphore];
            let submit_info = vk::SubmitInfo::default()
                .wait_semaphores(&wait_semaphores)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(std::slice::from_ref(&self.command_buffer))
                .signal_semaphores(&signal_semaphores);

            self.device
                .queue_submit(self.queue, &[submit_info], self.render_fence)
                .expect("Failed to submit queue");

            // 5. Present the Image to the screen
            let present_info = vk::PresentInfoKHR::default()
                .wait_semaphores(&signal_semaphores)
                .swapchains(std::slice::from_ref(&self.swapchain))
                .image_indices(std::slice::from_ref(&image_index));
            self.swapchain_loader
                .queue_present(self.queue, &present_info)
                .expect("Failed to present queue");
        }
    }
}

// Our main app struct is now very simple
#[derive(Default)]
struct App {
    state: Option<RendererState>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        // Create our state when the app starts up
        if self.state.is_none() {
            self.state = Some(RendererState::new(event_loop));
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                println!("The close button was pressed; stopping");
                event_loop.exit();
            }
            WindowEvent::RedrawRequested => {
                if let Some(state) = &self.state {
                    state.draw_frame();
                    state.window.request_redraw();
                }
            }
            _ => (),
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(state) = self.state.take() {
            unsafe {
                state.device.device_wait_idle().unwrap();
                state.device.destroy_semaphore(state.render_semaphore, None);
                state
                    .device
                    .destroy_semaphore(state.present_semaphore, None);
                state.device.destroy_fence(state.render_fence, None);
                state.device.destroy_command_pool(state.command_pool, None);
                for fb in state.framebuffers {
                    state.device.destroy_framebuffer(fb, None);
                }
                state.device.destroy_pipeline(state.pipeline, None);
                state
                    .device
                    .destroy_pipeline_layout(state.pipeline_layout, None);
                state.device.destroy_render_pass(state.render_pass, None);
                // The order here is critical!
                for view in state.swapchain_image_views {
                    state.device.destroy_image_view(view, None);
                }
                state
                    .swapchain_loader
                    .destroy_swapchain(state.swapchain, None);
                state.device.destroy_device(None);
                state.surface_loader.destroy_surface(state.surface, None);
                state.instance.destroy_instance(None);
            }
        }
        // Clean up when the app is closing
    }
}

fn main() {
    let event_loop = EventLoop::builder().with_x11().build().unwrap();
    //let event_loop = EventLoop::new().unwrap();
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::default();
    let _ = event_loop.run_app(&mut app);
}
