//! wgpu backend: device, queue, surface, swapchain and the camera.

use crate::math::{Mat4, Vec3};
use wgpu::util::DeviceExt;

/// A first person camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub eye: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y: f32,
    pub aspect: f32,
    pub near: f32,
    pub far: f32,
    /// View bob offset applied to the eye, in world units.
    pub bob: Vec3,
}

impl Camera {
    pub fn new(eye: Vec3, yaw: f32, pitch: f32, aspect: f32) -> Camera {
        Camera {
            eye,
            yaw,
            pitch,
            fov_y: 90.0f32.to_radians(),
            aspect,
            near: 0.5,
            far: 8192.0,
            bob: Vec3::ZERO,
        }
    }

    /// View direction unit vector.
    pub fn dir(&self) -> Vec3 {
        Vec3::from_angles(self.yaw, self.pitch)
    }

    /// Right vector on the horizontal plane.
    pub fn right(&self) -> Vec3 {
        let (s, c) = self.yaw.sin_cos();
        Vec3::new(-s, c, 0.0)
    }

    /// Up vector.
    pub fn up(&self) -> Vec3 {
        self.right().cross(self.dir()).normalized()
    }

    /// View-projection matrix.
    pub fn view_proj(&self) -> Mat4 {
        let eye = self.eye + self.bob;
        let target = eye + self.dir();
        Mat4::perspective(self.fov_y, self.aspect, self.near, self.far)
            * Mat4::look_at(eye, target, Vec3::Z)
    }

    /// View matrix only.
    pub fn view(&self) -> Mat4 {
        let eye = self.eye + self.bob;
        Mat4::look_at(eye, eye + self.dir(), Vec3::Z)
    }
}

/// Whether an adapter name is a software (CPU) rasterizer: lavapipe — which
/// wgpu reports under its llvmpipe driver name, e.g. `llvmpipe (LLVM 15.0.6,
/// 256 bits)` — or swiftshader, the two software Vulkan ICDs. A hardware
/// adapter (Metal, or a discrete/integrated GPU on any backend) never
/// carries these names. (Matching the literal "lavapipe" alone would
/// silently miss: the reported name is "llvmpipe".)
///
/// The engine's degrade rule rides on this: experimental GPU codegen on a
/// software rasterizer has crashed the process — lavapipe's LLVM aborted
/// building the mesh-shader pipeline (CI run 49291790666) — so
/// `engine::Capabilities::software_rasterizer` records the flag,
/// `Capabilities::mesh_shaded()` folds it in, and `render::meshpass`
/// declines to build where it is true. One pure fn, reused by the caps
/// fold, the mesh guard and the coverage tests' software skip.
pub fn software_rasterizer(name: &str) -> bool {
    let name = name.to_lowercase();
    name.contains("llvmpipe") || name.contains("lavapipe") || name.contains("swiftshader")
}

/// The GPU side of the engine: device, queue and the swapchain.
pub struct Gpu {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub surface: Option<wgpu::Surface<'static>>,
    pub surface_format: wgpu::TextureFormat,
    pub depth_format: wgpu::TextureFormat,
    pub size: wgpu::Extent3d,
    /// The MSAA sample count fixed at construction (1, 2 or 4; see
    /// [`supported_msaa_samples`]). The renderer threads it through every
    /// pipeline and target; at 1 the scene pass renders directly into
    /// the single-sample targets (no resolve).
    pub msaa_samples: u32,
    /// Swapchain present mode (the vsync policy): `Fifo` by default — frames
    /// cap at the display refresh. Set it through
    /// [`Gpu::set_present_mode`], which validates against the surface's
    /// capabilities and reconfigures; `configure` uses this field, so the
    /// choice survives resizes.
    pub present_mode: wgpu::PresentMode,
}

/// The MSAA sample counts the renderer can build attachments for: 1 (off),
/// 2 and 4. Anything else — including 8, which not every targeted
/// backend/format advertises as a renderable multisampled attachment —
/// falls back to 4 rather than failing construction (the engine degrades,
/// it does not panic). This is the single validation site:
/// [`Gpu::new_with_msaa`] applies it, and `Engine::new_with_msaa` uses it
/// to decide when to log the fallback.
#[must_use]
pub fn supported_msaa_samples(samples: u32) -> u32 {
    match samples {
        1 | 2 | 4 => samples,
        _ => 4,
    }
}

/// The sample count this adapter/device will actually build: the
/// statically supported count ([`supported_msaa_samples`]), except that
/// 2x additionally requires the device to have requested
/// `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` (see `Gpu::new_with_msaa`)
/// and every format the renderer multisamples — `Rgba16Float` (scene),
/// `Rg16Float` (velocity) and `Depth32Float` (depth) — to advertise 2x.
/// 1x and 4x are spec-guaranteed for those formats, so they pass
/// unconditionally. A 2x request that cannot be honoured degrades to 4
/// (logged on stderr, like the surface failures) rather than letting
/// pipeline creation panic on a validation error.
#[must_use]
pub fn effective_msaa_samples(
    adapter: &wgpu::Adapter,
    device_features: wgpu::Features,
    requested: u32,
) -> u32 {
    let wanted = supported_msaa_samples(requested);
    if wanted != 2 {
        return wanted;
    }
    let specific =
        device_features.contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES);
    let x2 = |format: wgpu::TextureFormat| {
        adapter
            .get_texture_format_features(format)
            .flags
            .contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X2)
    };
    if specific
        && x2(wgpu::TextureFormat::Rgba16Float)
        && x2(wgpu::TextureFormat::Rg16Float)
        && x2(wgpu::TextureFormat::Depth32Float)
    {
        2
    } else {
        eprintln!("quake3rs: 2x MSAA unsupported by this adapter; falling back to 4x");
        4
    }
}

impl Gpu {
    /// Create the backend at the default 4x MSAA. With `window` it makes a
    /// presentable surface; with `None` it renders offscreen, which is what
    /// the bench mode uses. `display` is the winit owned display handle,
    /// which wgpu needs in order to create a surface on some platforms.
    /// Equivalent to [`Gpu::new_with_msaa`] with 4 samples.
    pub fn new(
        window: Option<&winit::window::Window>,
        display: Option<winit::event_loop::OwnedDisplayHandle>,
        width: u32,
        height: u32,
    ) -> Gpu {
        Self::new_with_msaa(window, display, width, height, 4)
    }

    /// Create the backend with an explicit MSAA sample count.
    ///
    /// The count is fixed for the backend's lifetime: the renderer builds
    /// its pipelines and targets from `msaa_samples` at construction, so
    /// changing it later would mean rebuilding the renderer — there is no
    /// runtime MSAA switch. Supported counts are 1, 2 and 4 (see
    /// [`supported_msaa_samples`]); any other value falls back to 4.
    pub fn new_with_msaa(
        window: Option<&winit::window::Window>,
        display: Option<winit::event_loop::OwnedDisplayHandle>,
        width: u32,
        height: u32,
        msaa_samples: u32,
    ) -> Gpu {
        let mut descriptor = match display {
            Some(d) => wgpu::InstanceDescriptor::new_with_display_handle(Box::new(d)),
            None => wgpu::InstanceDescriptor::new_without_display_handle(),
        };
        descriptor.backends = wgpu::Backends::all();
        let instance = wgpu::Instance::new(descriptor);

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .expect("no wgpu adapter");

        // Device features the engine negotiates: the pipeline cache and the
        // count-based indirect draw the cull's compacted records consume
        // device-side. Request each where the adapter has it and degrade
        // without it elsewhere (the cull's compaction knob falls back to
        // fixed-slot records without it — `render::cull`). No shader uses
        // 64-bit integers (PRNG-32), so `SHADER_INT64` is not requested —
        // `Capabilities::shader_int64` reports the adapter's fact for the
        // demo's evidence line, not a requirement.
        let mut features = wgpu::Features::empty();
        if adapter.features().contains(wgpu::Features::PIPELINE_CACHE) {
            features |= wgpu::Features::PIPELINE_CACHE;
        }
        // Adapter-specific texture format features: the WebGPU spec only
        // guarantees 1x/4x MSAA for every format, so a 2x MSAA attachment
        // (the `video.msaa` 2x choice) validates only where the adapter
        // advertises 2x for the format AND this feature is requested —
        // the Metal adapter supports Rgba16Float [1, 2, 4] with it
        // (without it, pipeline creation at 2 samples is a validation
        // error). Requested additively like the others; where it is not
        // offered, `effective_msaa_samples` keeps 2x off (falls back to
        // 4) instead of letting the renderer build an invalid pipeline.
        // The feature only widens format validation — no 1x/4x frame
        // changes.
        if adapter
            .features()
            .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
        {
            features |= wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
        }
        if adapter
            .features()
            .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)
        {
            features |= wgpu::Features::MULTI_DRAW_INDIRECT_COUNT;
        }
        // The mesh-shading feature for the renderer's mesh-shader draw path
        // (`render::meshpass`): requested where the adapter answers it, so
        // the device can create mesh pipelines; adapters without it (lavapipe
        // CI) never see it requested and the path degrades to the raster
        // draw path. Additive like the three above — the raster path does
        // not depend on it.
        if adapter
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_MESH_SHADER)
        {
            features |= wgpu::Features::EXPERIMENTAL_MESH_SHADER;
        }
        // The ray-tracing features for the renderer's GPU RT path
        // (`render::gpu_rt`): acceleration structures ride
        // `EXPERIMENTAL_RAY_QUERY`, the ray-tracing pipeline
        // `EXPERIMENTAL_RAY_TRACING_PIPELINES`. Requested where the adapter
        // answers them, so the device can build structures and create the
        // probe pipeline; adapters without them (the Metal adapter answers
        // ray query only; lavapipe CI answers neither) never see the
        // pipeline feature requested and the CPU `render::rt` path remains
        // the behavior. Additive like the four above — the raster path does
        // not depend on either.
        if adapter
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
        {
            features |= wgpu::Features::EXPERIMENTAL_RAY_QUERY;
        }
        if adapter
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_TRACING_PIPELINES)
        {
            features |= wgpu::Features::EXPERIMENTAL_RAY_TRACING_PIPELINES;
        }
        // SAFETY: the experimental-features token is wgpu's acknowledgment
        // that experimental APIs may contain UB bugs. The engine's exposure
        // is bounded: only `EXPERIMENTAL_MESH_SHADER`,
        // `EXPERIMENTAL_RAY_QUERY` and `EXPERIMENTAL_RAY_TRACING_PIPELINES`
        // are experimental here, each requested only where the adapter
        // answers it; the mesh-shader draw path (`render::meshpass`) is
        // flag-gated off by default, pinned pixel-identical to the raster
        // path by `tests/coverage_mesh.rs`, and degrades to the untouched
        // raster path wherever the feature is missing; the GPU ray-tracing
        // path (`render::gpu_rt`) is flag-gated off by default, evidence-only
        // (the pixels always come from the raster forward pass), and degrades
        // to the CPU `render::rt` path wherever the feature is missing.
        let experimental = unsafe { wgpu::ExperimentalFeatures::enabled() };
        // The device's limits are exactly what is requested (wgpu-core
        // stores `desc.required_limits` as the device limits), and
        // `Limits::default()` zeroes the mesh/task fields and caps bind
        // groups at 4 — the mesh pipeline's layout has 6 groups. Where the
        // mesh feature is negotiated, request the adapter's own values for
        // the fields the mesh path touches; elsewhere the defaults stand
        // and `render::meshpass` declines to build.
        let mut required_limits = wgpu::Limits::default();
        if features.contains(wgpu::Features::EXPERIMENTAL_MESH_SHADER) {
            let al = adapter.limits();
            required_limits.max_bind_groups = al.max_bind_groups;
            required_limits.max_bind_groups_plus_vertex_buffers =
                al.max_bind_groups_plus_vertex_buffers;
            required_limits.max_task_workgroup_total_count = al.max_task_workgroup_total_count;
            required_limits.max_task_workgroups_per_dimension =
                al.max_task_workgroups_per_dimension;
            required_limits.max_mesh_workgroup_total_count = al.max_mesh_workgroup_total_count;
            required_limits.max_mesh_workgroups_per_dimension =
                al.max_mesh_workgroups_per_dimension;
            required_limits.max_task_invocations_per_workgroup =
                al.max_task_invocations_per_workgroup;
            required_limits.max_task_invocations_per_dimension =
                al.max_task_invocations_per_dimension;
            required_limits.max_mesh_invocations_per_workgroup =
                al.max_mesh_invocations_per_workgroup;
            required_limits.max_mesh_invocations_per_dimension =
                al.max_mesh_invocations_per_dimension;
            required_limits.max_task_payload_size = al.max_task_payload_size;
            required_limits.max_mesh_output_vertices = al.max_mesh_output_vertices;
            required_limits.max_mesh_output_primitives = al.max_mesh_output_primitives;
        }
        // The ray-tracing limits the GPU RT path (`render::gpu_rt`) needs:
        // `Limits::default()` zeroes them, and the device's limits are
        // exactly what is requested — where the feature is negotiated, ask
        // for the adapter's own values; elsewhere the defaults stand and
        // `render::gpu_rt` declines to build.
        if features.contains(wgpu::Features::EXPERIMENTAL_RAY_TRACING_PIPELINES) {
            let al = adapter.limits();
            required_limits.max_blas_primitive_count = al.max_blas_primitive_count;
            required_limits.max_blas_geometry_count = al.max_blas_geometry_count;
            required_limits.max_tlas_instance_count = al.max_tlas_instance_count;
            required_limits.max_acceleration_structures_per_shader_stage =
                al.max_acceleration_structures_per_shader_stage;
            required_limits.max_buffers_and_acceleration_structures_per_shader_stage =
                al.max_buffers_and_acceleration_structures_per_shader_stage;
            required_limits.max_ray_dispatch_count = al.max_ray_dispatch_count;
            required_limits.max_ray_recursion_depth = al.max_ray_recursion_depth;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("quake3rs device"),
            required_features: features,
            required_limits,
            experimental_features: experimental,
            ..Default::default()
        }))
        .expect("no device");

        // SAFETY: the caller keeps the window alive for as long as the surface
        // is used; App holds an `Rc<Window>` for the whole run.
        let surface = window.and_then(|w| {
            let target = match unsafe { wgpu::SurfaceTargetUnsafe::from_window(w) } {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("quake3rs: no window handle for the surface: {e:?}");
                    return None;
                }
            };
            match unsafe { instance.create_surface_unsafe(target) } {
                Ok(s) => Some(s),
                Err(e) => {
                    eprintln!("quake3rs: surface creation failed: {e:?}");
                    None
                }
            }
        });

        let surface_format = surface
            .as_ref()
            .map(|s| s.get_capabilities(&adapter).formats[0])
            .unwrap_or(wgpu::TextureFormat::Bgra8UnormSrgb);

        let depth_format = wgpu::TextureFormat::Depth32Float;

        let size = wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        };

        let effective_samples = effective_msaa_samples(&adapter, features, msaa_samples);

        Gpu {
            instance,
            adapter,
            device,
            queue,
            surface,
            surface_format,
            depth_format,
            size,
            msaa_samples: effective_samples,
            present_mode: wgpu::PresentMode::Fifo,
        }
    }

    /// Configure (or reconfigure) the swapchain for the current size.
    pub fn configure(&mut self, width: u32, height: u32) {
        self.size = wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        };
        if let Some(surface) = &self.surface {
            let caps = surface.get_capabilities(&self.adapter);
            surface.configure(
                &self.device,
                &wgpu::SurfaceConfiguration {
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    format: caps.formats[0],
                    color_space: wgpu::SurfaceColorSpace::Auto,
                    width: self.size.width,
                    height: self.size.height,
                    present_mode: self.present_mode,
                    desired_maximum_frame_latency: 2,
                    alpha_mode: wgpu::CompositeAlphaMode::Auto,
                    view_formats: vec![],
                },
            );
        }
    }

    /// Set the swapchain present mode and reconfigure at the current size.
    ///
    /// `AutoVsync`, `AutoNoVsync` and `Fifo` are accepted unconditionally —
    /// wgpu documents them as supported everywhere (the `Auto*` modes resolve
    /// to a concrete mode per surface; `AutoNoVsync` falls back Immediate →
    /// Mailbox → Fifo). An explicit mode (`Mailbox`, `Immediate`,
    /// `FifoRelaxed`) must be listed in the surface's capabilities; when it
    /// is not, the current mode is kept and false is returned. Without a
    /// surface (offscreen) the mode is simply stored and true returned —
    /// there is nothing to configure, and a later surface creation picks the
    /// stored mode up through `configure`.
    pub fn set_present_mode(&mut self, mode: wgpu::PresentMode) -> bool {
        if let Some(surface) = &self.surface {
            let accepted = matches!(
                mode,
                wgpu::PresentMode::AutoVsync
                    | wgpu::PresentMode::AutoNoVsync
                    | wgpu::PresentMode::Fifo
            ) || surface
                .get_capabilities(&self.adapter)
                .present_modes
                .contains(&mode);
            if !accepted {
                return false;
            }
        }
        self.present_mode = mode;
        if self.surface.is_some() {
            let (width, height) = (self.size.width, self.size.height);
            self.configure(width, height);
        }
        true
    }

    /// Create a depth texture of the given size.
    pub fn depth_texture(&self, width: u32, height: u32, samples: u32) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: samples,
            dimension: wgpu::TextureDimension::D2,
            format: self.depth_format,
            // COPY_SRC: the depth resolve is read back by the pre-pass
            // condition test; no existing consumer copies from a depth map.
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    }

    /// Create a colour render target.
    pub fn color_texture(
        &self,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        samples: u32,
    ) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("color target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: samples,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    }

    pub fn texture_view(texture: &wgpu::Texture) -> wgpu::TextureView {
        texture.create_view(&wgpu::TextureViewDescriptor::default())
    }

    /// Upload CPU RGBA8 texels as a texture with a generated mip chain and
    /// repeat sampling. `wgpu` expects every mip level in the upload, so the
    /// chain is built here.
    pub fn upload_texture(
        &self,
        width: u32,
        height: u32,
        rgba: &[u8],
        name: &str,
    ) -> (wgpu::Texture, wgpu::Sampler, wgpu::TextureView) {
        let data = build_mip_chain(width, height, rgba);
        let mip_count = data.levels as u32;
        let texture = self.device.create_texture_with_data(
            &self.queue,
            &wgpu::TextureDescriptor {
                label: Some(name),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: mip_count,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&data.bytes),
        );
        let sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some(name),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (texture, sampler, view)
    }

    /// Read the current swapchain texture.
    pub fn current_frame(&self) -> wgpu::CurrentSurfaceTexture {
        let surface = self.surface.as_ref().expect("no surface for current_frame");
        surface.get_current_texture()
    }

    /// Upload a cubemap: `levels[0]` is the base level's six RGBA8 faces in
    /// +X, -X, +Y, -Y, +Z, -Z order, `levels[1..]` the mip levels (each
    /// halved, floored at one texel). Every level is written through
    /// `write_texture`, which takes the face set in one call. Returns the
    /// texture, a linear clamp-to-edge sampler with linear mip filtering,
    /// and a cube view.
    pub fn upload_cubemap(
        &self,
        size: u32,
        levels: &[&[[u8; 4]]],
        name: &str,
    ) -> (wgpu::Texture, wgpu::Sampler, wgpu::TextureView) {
        let size = size.max(1);
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(name),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 6,
            },
            mip_level_count: levels.len().max(1) as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        // wgpu requires `bytes_per_row` to be a multiple of 256 for queue
        // writes, so every row is padded.
        for (mip, faces) in levels.iter().enumerate() {
            let level_size = (size >> mip).max(1);
            let bytes_per_row = (level_size * 4).div_ceil(256) * 256;
            let mut data = vec![0u8; (bytes_per_row * level_size * 6) as usize];
            for face in 0..6 {
                let face_off = face * level_size as usize * level_size as usize;
                let dst_face = face * bytes_per_row as usize * level_size as usize;
                for row in 0..level_size as usize {
                    let src = &faces[face_off + row * level_size as usize
                        ..face_off + (row + 1) * level_size as usize];
                    let dst = &mut data[dst_face + row * bytes_per_row as usize
                        ..dst_face + (row + 1) * bytes_per_row as usize];
                    dst[..level_size as usize * 4].copy_from_slice(bytemuck::cast_slice(src));
                }
            }
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: mip as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(level_size),
                },
                wgpu::Extent3d {
                    width: level_size,
                    height: level_size,
                    depth_or_array_layers: 6,
                },
            );
        }
        let sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some(name),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some(name),
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        (texture, sampler, view)
    }
}

/// A generated mip chain: level 0 plus every halving level down to 1x1.
pub struct MipChain {
    pub bytes: Vec<u8>,
    pub levels: usize,
}

/// Build a full mip chain from RGBA8 texels by box-averaging each 2x2 block.
/// `wgpu` requires every level to be present in the upload, so this is done on
/// the CPU once, at startup.
pub fn build_mip_chain(width: u32, height: u32, rgba: &[u8]) -> MipChain {
    let mut bytes = rgba.to_vec();
    let mut levels = 1;
    let (mut w, mut h) = (width as usize, height as usize);
    while w > 1 || h > 1 {
        let nw = (w / 2).max(1);
        let nh = (h / 2).max(1);
        let mut next = vec![0u8; nw * nh * 4];
        for y in 0..nh {
            for x in 0..nw {
                let mut sum = [0u32; 4];
                let mut count = 0u32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let sx = (x * 2 + dx).min(w - 1);
                        let sy = (y * 2 + dy).min(h - 1);
                        let i = (sy * w + sx) * 4;
                        if i + 3 < bytes.len() {
                            for c in 0..4 {
                                sum[c] += bytes[i + c] as u32;
                            }
                            count += 1;
                        }
                    }
                }
                let o = (y * nw + x) * 4;
                for c in 0..4 {
                    // `count` is zero only when no source texel fell inside the
                    // image, so the division is guarded rather than checked.
                    next[o + c] = (sum[c] / count.max(1)) as u8;
                }
            }
        }
        bytes.extend_from_slice(&next);
        w = nw;
        h = nh;
        levels += 1;
    }
    MipChain { bytes, levels }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mip chain built from a 4x4 checkerboard.
    fn checker(w: u32, h: u32) -> Vec<u8> {
        let mut v = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let on = (x + y) % 2 == 0;
                let c = if on { 255 } else { 0 };
                v.extend_from_slice(&[c, c, c, 255]);
            }
        }
        v
    }

    #[test]
    fn mip_chain_has_the_right_level_count() {
        let d = build_mip_chain(256, 256, &checker(256, 256));
        assert_eq!(d.levels, 9, "256 -> 9 levels");
        let d2 = build_mip_chain(4, 4, &checker(4, 4));
        assert_eq!(d2.levels, 3, "4 -> 3 levels");
        let d3 = build_mip_chain(1, 1, &checker(1, 1));
        assert_eq!(d3.levels, 1);
    }

    #[test]
    fn mip_chain_bytes_match_the_descriptor() {
        let d = build_mip_chain(64, 32, &checker(64, 32));
        // level 0: 64*32*4, level 1: 32*16*4, level 2: 16*8*4, ... down to 1x1.
        let mut expected = 0usize;
        let (mut w, mut h) = (64usize, 32usize);
        loop {
            expected += w * h * 4;
            if w == 1 && h == 1 {
                break;
            }
            w = (w / 2).max(1);
            h = (h / 2).max(1);
        }
        assert_eq!(d.bytes.len(), expected, "{} vs {}", d.bytes.len(), expected);
    }

    #[test]
    fn mip_chain_averages_down() {
        // A solid white level 0 stays white all the way down.
        let mut white = vec![0u8; 8 * 8 * 4];
        for p in white.chunks_mut(4) {
            p.copy_from_slice(&[255, 255, 255, 255]);
        }
        let d = build_mip_chain(8, 8, &white);
        assert_eq!(d.levels, 4);
        assert!(d.bytes.iter().all(|b| *b == 255));

        // A checkerboard averages to grey in every 2x2 block.
        let mut half = vec![0u8; 8 * 8 * 4];
        for (i, p) in half.chunks_mut(4).enumerate() {
            let x = (i % 8) as u32;
            let y = (i / 8) as u32;
            let c = if (x + y).is_multiple_of(2) { 255 } else { 0 };
            p.copy_from_slice(&[c, c, c, 255]);
        }
        let d2 = build_mip_chain(8, 8, &half);
        // Level 1 is 4x4 and every one of its texels averages a checkerboard.
        let l1 = 8 * 8 * 4;
        assert!((d2.bytes[l1] as i32 - 128).abs() <= 1, "averaged grey");
        assert_eq!(d2.bytes[l1 + 3], 255, "alpha stays opaque");
    }

    #[test]
    fn camera_basis_is_orthonormal() {
        let c = Camera::new(Vec3::ZERO, 0.7, 0.3, 1.5);
        let d = c.dir();
        let r = c.right();
        let u = c.up();
        assert!((d.length() - 1.0).abs() < 1e-4);
        assert!(d.dot(r).abs() < 1e-4);
        assert!(d.dot(u).abs() < 1e-4);
        assert!(r.dot(u).abs() < 1e-4);
        assert!((r.length() - 1.0).abs() < 1e-4);
    }

    #[test]
    fn camera_looks_along_its_direction() {
        let c = Camera::new(Vec3::new(0.0, 0.0, 50.0), 0.0, 0.0, 1.0);
        let vp = c.view_proj();
        // A point far along the view direction projects near the centre.
        let far = c.eye + c.dir() * 1000.0;
        let ndc = vp.transform_point4(far);
        assert!(ndc.x.abs() < 0.01 && ndc.y.abs() < 0.01, "{ndc:?}");
        // The eye itself is at the near plane.
        let near = vp.transform_point4(c.eye + c.dir() * c.near);
        assert!((near.z / near.w + 1.0).abs() < 0.01, "{near:?}");
    }

    #[test]
    fn camera_bob_moves_the_eye_only() {
        let mut c = Camera::new(Vec3::ZERO, 0.0, 0.0, 1.0);
        let still = c.view();
        c.bob = Vec3::new(0.0, 0.0, 4.0);
        let moved = c.view();
        assert_ne!(still.m, moved.m);
        // The eye position itself is untouched.
        assert_eq!(c.eye, Vec3::ZERO);
    }

    #[test]
    fn yaw_and_pitch_map_to_the_expected_directions() {
        let c = Camera::new(Vec3::ZERO, 0.0, 0.0, 1.0);
        assert!((c.dir() - Vec3::X).length() < 1e-4);
        let c2 = Camera::new(Vec3::ZERO, std::f32::consts::FRAC_PI_2, 0.0, 1.0);
        assert!((c2.dir() - Vec3::Y).length() < 1e-4);
        let c3 = Camera::new(Vec3::ZERO, 0.0, std::f32::consts::FRAC_PI_2, 1.0);
        assert!((c3.dir() - Vec3::Z).length() < 1e-4);
    }

    #[test]
    fn software_rasterizer_names_the_software_icds() {
        // The three software names, in the shapes wgpu/ash actually report
        // (lavapipe surfaces as "llvmpipe", never the literal "lavapipe").
        assert!(software_rasterizer("llvmpipe (LLVM 15.0.6, 256 bits)"));
        assert!(software_rasterizer("lavapipe"));
        assert!(software_rasterizer("SwiftShader Device (LLVM 15.0.6)"));
        // Hardware adapters never carry them — the equivalence test's
        // hardware path and the mesh guard's build path stay live there.
        assert!(!software_rasterizer("Apple M1 Max"));
        assert!(!software_rasterizer("NVIDIA GeForce RTX 5090/PCIe/SSE2"));
        assert!(!software_rasterizer("AMD Radeon RX 7900 XTX (RADV NAVI31)"));
    }
}
