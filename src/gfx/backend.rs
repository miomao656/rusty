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
    pub msaa_samples: u32,
}

impl Gpu {
    /// Create the backend. With `window` it makes a presentable surface; with
    /// `None` it renders offscreen, which is what the bench mode uses.
    pub fn new(window: Option<winit::window::Window>, width: u32, height: u32) -> Gpu {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            flags: wgpu::InstanceFlags::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            backend_options: wgpu::BackendOptions::default(),
            display: None,
        });

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .expect("no wgpu adapter");

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("quake3rs device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                ..Default::default()
            },
        ))
        .expect("no device");

        let surface = window.and_then(|w| instance.create_surface(w).ok());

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

        Gpu {
            instance,
            adapter,
            device,
            queue,
            surface,
            surface_format,
            depth_format,
            size,
            msaa_samples: 4,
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
                    present_mode: wgpu::PresentMode::Fifo,
                    desired_maximum_frame_latency: 2,
                    alpha_mode: wgpu::CompositeAlphaMode::Auto,
                    view_formats: vec![],
                },
            );
        }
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
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    }

    /// Create a colour render target.
    pub fn color_texture(&self, width: u32, height: u32, format: wgpu::TextureFormat, samples: u32) -> wgpu::Texture {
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

    /// Upload CPU RGBA8 texels as a texture with mipmaps and repeat sampling.
    pub fn upload_texture(&self, width: u32, height: u32, rgba: &[u8], name: &str) -> (wgpu::Texture, wgpu::Sampler, wgpu::TextureView) {
        let mip_count = (width.max(height) as f32).log2().floor() as u32 + 1;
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
            bytemuck::cast_slice(rgba),
        );
        let sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some(name),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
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
}

#[cfg(test)]
mod tests {
    use super::*;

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
}