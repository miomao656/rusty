//! The renderer: shadow pass, sky, lit scene, velocity buffer, post-processing.
//!
//! One frame is a fixed sequence of GPU passes:
//! 1. directional shadow map (depth only, 2048²),
//! 2. the single-sample depth pre-pass (only when DoF, SSAO or SSR runs),
//! 3. the procedural sky and the lit scene in one MSAA pass — the pass also
//!    resolves a velocity buffer (screen-space motion vectors) the TAA
//!    resolve reprojects with,
//! 4. the DoF gather, the SSAO occlusion multiply and the SSR ray march
//!    when enabled, then the TAA resolve when [`Renderer::taa_enabled`] is
//!    on (per-frame sub-pixel jitter on the view-projection, velocity
//!    reprojection with a neighborhood clamp and history accumulation),
//! 5. bloom extract + blur + ACES composite (+ FXAA resolve) into the
//!    swapchain.
//!
//! Plugin-registered [`crate::render::passes::RenderPass`]es run at their
//! declared stage boundaries inside this sequence (stage rank, then
//! registration order within a stage); with none registered the sequence is
//! exactly the built-in one.
//!
//! Shadow ceiling (A6, deliberate): the shadow pass is ONE fitted
//! orthographic map — [`fit_shadow_matrix`] fits a single ortho box to the
//! `shadow_draws` casters' world AABBs — sampled with PCF and front-face
//! culling. The map is 2048² by default (1024² under the Low quality preset;
//! see [`QualityPreset`]). There are no cascades and no distance fade, and
//! point lights cast no shadows (only the directional sun does). Casters
//! are exactly the app-provided `SceneView::shadow_draws`: the pass draws
//! every entry (up to its slot capacity) with no transparency filter, so
//! an app that wants transparent draws not to cast must keep them out of
//! `shadow_draws`. Fragments outside the fitted box take the unshadowed
//! path in the shader — the right answer for geometry that cannot cast.
//! At runtime [`Renderer::shadows_enabled`] skips the shadow pass and
//! uploads `shadows_on = 0` in the camera block, so `shadow_attenuation`
//! returns 1.0 before sampling (custom `shade_lit` shaders inherit this);
//! a shadows-off frame is exactly the no-caster frame. The MSAA sample
//! count is fixed at renderer creation (see `backend::Gpu`): at 1 sample
//! the scene pass renders directly into the single-sample targets instead
//! of resolving.
//!
//! Draw order and transparency: the scene pass partitions the view's draws
//! into opaque and transparent ([`is_transparent`]) sets. Opaque draws render
//! first, in submission order, exactly as before (mesh-shader routing, wind
//! pipeline and the GPU cull's indirect records all apply). Transparent draws
//! render afterwards through `scene_transparent_pipeline` — the scene
//! pipeline with depth writes off and `LessEqual` compare — sorted
//! back-to-front by the distance from the camera eye to each draw's model
//! translation (ties break by submission index, so the order is
//! deterministic). With no transparent draws the frame is byte-identical to
//! the pre-transparency-pass renderer. Recorded caveats: when any transparent
//! draw is present the cull's indirect records cannot be consumed (the
//! indirect list is contiguous and cannot skip transparent slots), so opaque
//! draws fall back to direct `draw_indexed` calls — the pixels are unchanged,
//! only the culling saving is lost for that frame; transparent wind-flagged
//! materials lose their sway (they draw through the transparent pipeline);
//! ordinary (non-custom) transparent draws through the instanced queue
//! keep the old behaviour (drawn, unsorted, in the instanced phase with
//! the scene pipeline — depth writes on, blending on the fragment alpha),
//! while transparent *custom* instanced draws use their pipeline's
//! transparent variant (depth writes off) but likewise stay unsorted in
//! the instanced phase;
//! transparent draws never enter the single-sample depth resolve, so DoF,
//! SSAO, SSR and the occlusion test see through them; and the sort key is the
//! draw's model translation, so baked world-space meshes (identity model)
//! sort by their distance to the origin.
//!
//! Custom shader materials (plan §A2, transparent routing §A2-blend): an
//! app or plugin registers WGSL through
//! [`Renderer::register_custom_shader`] (the source is
//! [`crate::render::custom_shader::PRELUDE`] plus the caller's entry
//! points) and a [`Material`] selects the resulting pipelines with
//! [`Material::custom_shader`]. Registration builds the opaque-phase
//! pipeline, a transparent variant mirroring `scene_transparent_pipeline`
//! (depth writes off, `LessEqual`), and — where the mesh path was
//! built — a mesh variant (the engine's task/mesh stages with the
//! custom `fs_main`, [`meshpass::MeshPass::build_custom_pipeline`]) — and
//! a draw whose material carries a *valid* custom handle routes by the
//! material alone: an opaque custom draw renders in the opaque phase
//! through the custom pipeline (same layout/targets/depth/MSAA as the
//! scene pipeline, group 3 flag-off, per-draw params at the draw's
//! original slot), or through its mesh variant when the mesh path is
//! armed and the draw is unblocked (see the mesh-path paragraph
//! below), while a transparent custom draw ([`is_transparent`]:
//! `blend`/alpha<1/tint alpha<1) joins the sorted transparent pass —
//! back-to-front by model translation, like ordinary transparent draws —
//! and renders through the custom transparent pipeline with depth writes
//! off, so the WGSL fragment alpha is the blend alpha. Both paths skip the
//! built-in wind and indirect-cull paths (a custom shader
//! can still apply the shared `wind_displace` sway itself); when any valid custom
//! draw is present (or any transparent draw) the cull's indirect records
//! are not consumed for the frame (pixels unchanged, only the culling
//! saving is lost), and transparent custom draws are skipped in the
//! depth pre-pass like ordinary transparent draws. `discard` remains the
//! cutout tool. An unknown/out-of-range
//! handle degrades to the ordinary forward path (the scene pipeline, or
//! the transparent pass when the material is transparent without the
//! custom handle) and does not count toward `has_custom`. The depth
//! pre-pass and shadow pass keep the engine's standard vertex path, so a
//! custom vertex stage must use the prelude's `std_vertex` (or
//! `std_vertex_wind` when it wants the opt-in sway) for depth,
//! shadows, SSAO, DoF and SSR to agree with the colour pass. The
//! instanced queue honours `custom_shader` (§A2-instancing): an entry
//! whose material carries a valid handle draws through the custom
//! pipeline (opaque variant, or the transparent variant when the material
//! is transparent — still unsorted in the instanced phase) with the
//! entry's instance group bound at group 3, so a vertex stage that passes
//! its `@builtin(instance_index)` to `std_vertex`/`std_vertex_wind` gets
//! the per-instance matrix; an unknown handle degrades to the ordinary
//! instanced scene pipeline.
//! Custom draws on the mesh-shader path: an **opaque** custom draw (a view
//! draw or an instanced entry) rides the mesh path when the path is armed,
//! the draw is not wind-flagged (the mesh stage mirrors the non-wind vertex
//! math — and a custom instanced material with wind on sways through
//! `std_vertex_wind` while a standard instanced entry never does), within
//! the draw-table capacity (and, for an instanced entry, the adapter's
//! task-grid limit), not transparent and carrying its mesh-data group; it
//! counts in `mesh_report.draws_routed` / `instanced_routed` +
//! `task_workgroups`. Everything else keeps the raster custom pipeline and
//! counts `draws_fallback` / `instanced_fallback` on an armed frame: wind-
//! flagged draws, transparent custom draws (the mesh path has no
//! transparent variant: a transparent draw stays on the custom transparent
//! pipeline in the sorted transparent pass, and a transparent instanced
//! entry stays on the custom transparent variant, still unsorted), skinned
//! draws, past-capacity slots, and adapters without the path
//! (`pipeline_mesh` is `None`). The pixels are identical either way — the
//! raster path is the reference.
//! Registration validates through wgpu error scopes: a shader
//! that fails to compile or link returns `Err` naming it and registers
//! nothing — the renderer stays usable and the caller never panics on bad
//! plugin WGSL.
//!
//! Skinned meshes (GPU skinning draw path): a mesh registered through
//! [`Renderer::add_skinned_mesh`] carries a
//! [`crate::render::anim::GpuSkin`] compute output buffer (the 64-byte skin
//! record, [`crate::render::mesh::skinned_vertex_layout`]) as its vertex
//! buffer — no CPU mirror, no readback. Skinned draws route through the
//! skinned pipeline variants (scene, transparent, depth pre-pass and
//! shadow — identical state and shaders, only the vertex layout differs).
//! Recorded degradations: a skinned draw ignores the wind pipeline and any
//! custom shader on its material (the custom pipeline expects the regular
//! layout and would misread the record; the skinned scene/transparent
//! pipeline draws it instead, and a transparent skinned+custom material
//! still joins the transparent pass); skinned meshes are skipped by the
//! mesh-shader path; when any skinned draw is present the cull's indirect
//! records are not consumed (direct draws, pixels unchanged); the instanced
//! queue does not support skinned meshes (documented unsupported — it
//! draws them through the regular scene pipeline); and the ray-tracing
//! path skips them (their CPU mirror is empty, so no BLAS is built). With
//! no skinned draws the frame is byte-identical to the pre-skinning-path
//! renderer. Colour alpha reads 1.0 on skinned vertices (the record
//! carries rgb only).
//!
//! GPU-generated meshes (`add_gpu_mesh`): a mesh whose vertex buffer a
//! compute pass rewrites in place — the GPU particle sim's expanded
//! billboard quads (`GpuSim::quad_buffer`, `Vertex` layout) are the
//! first consumer. Registration mirrors `add_skinned_mesh` (external
//! `VERTEX` buffer cloned, index buffer built from the caller's
//! slice, no CPU mirror, no mesh-data group) but stays the ordinary
//! non-skinned paths: scene/transparent/depth/shadow pipelines exactly
//! as a CPU-uploaded mesh, mesh-shader path falls back to raster, the
//! ray-tracing path skips it (empty CPU mirror). Rewriting the buffer
//! content (re-expanding the quads) needs no renderer call — the next
//! frame picks it up. The caller-supplied `bounds` feeds culling and
//! the shadow fit, so it must cover the live geometry.
//!
//! The HUD is drawn afterwards by [`crate::render::overlay`].

use crate::asset::server::{AssetServer, TextureHandle};
use crate::asset::texture::{TexId, TextureData};
use crate::engine::Capabilities;
use crate::math::{Aabb, Mat4, Vec2, Vec3};
use crate::render::anim::GpuSkin;
use crate::render::backend::{Camera, Gpu};
use crate::render::cull::{self, MAX_CULL_DRAWS, world_bounds};
use crate::render::gpu_rt;
use crate::render::lightgrid::{self, ClusterLightParams, MAX_CLUSTERED_LIGHTS};
use crate::render::material::MaterialDef;
use crate::render::mesh::{GpuMesh, Vertex, skinned_vertex_layout, vertex_layout};
use crate::render::meshpass::{self, MeshDrawRecord};
use crate::render::post::taa_jitter_offset;
use crate::render::rt;
use crate::render::sky::{SkySettings, build_irradiance, build_prefiltered};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

/// The four splat layers of a terrain material, blended by a splat-weights
/// texture. Layer order is `[grass, rock, dirt, snow]`, matching
/// [`crate::terrain::Heightfield::splat_weights`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SplatSpec {
    /// The four layer textures, in grass/rock/dirt/snow order.
    pub layers: [TexId; 4],
    /// Per-layer tint, multiplied into the layer albedo.
    pub tints: [[f32; 4]; 4],
    /// Multiplier on the mesh uv for the layer textures (the weights texture
    /// is always sampled by the raw 0..1 uv).
    pub uv_scale: f32,
}

impl SplatSpec {
    /// The terrain mapping: grass → [`TexId::Sand`] tinted green, rock →
    /// [`TexId::Rock`] untinted, dirt → [`TexId::ConcreteFloor`] tinted
    /// brown, snow → [`TexId::ConcreteWall`] tinted near-white. `TexId` has
    /// no grass or snow variant, so the tints carry the colour.
    #[must_use]
    pub fn terrain(uv_scale: f32) -> SplatSpec {
        SplatSpec {
            layers: [
                TexId::Sand,
                TexId::Rock,
                TexId::ConcreteFloor,
                TexId::ConcreteWall,
            ],
            tints: [
                [0.35, 0.45, 0.25, 1.0],
                [1.0, 1.0, 1.0, 1.0],
                [0.50, 0.36, 0.24, 1.0],
                [0.92, 0.94, 0.98, 1.0],
            ],
            uv_scale,
        }
    }
}

/// The per-layer uploaded texture pixels of a splat material: the four
/// albedo and the four normal `(rgba, width, height)` uploads, in
/// grass/rock/dirt/snow order. A `None` entry keeps that layer's [`TexId`]
/// texture, so the default — every entry `None` — registers exactly the
/// procedural splat material. The bytes travel to the renderer at
/// registration through [`Renderer::add_splat_material_layers`]; the def
/// itself carries only the [`SplatSpec`], like [`OverrideSpec`].
#[derive(Clone, Copy, Debug, Default)]
pub struct SplatLayerTextures<'a> {
    /// The four albedo uploads, grass/rock/dirt/snow order.
    pub albedo: [Option<(&'a [u8], u32, u32)>; 4],
    /// The four normal uploads, same order.
    pub normal: [Option<(&'a [u8], u32, u32)>; 4],
}

/// One material slot: textures plus the scalar shading parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    pub albedo: TexId,
    pub tint: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
    pub emissive: f32,
    pub alpha: f32,
    /// The terrain splat hookup; `None` is a plain material. Set through
    /// [`Material::splat`] and registered with
    /// [`Renderer::add_splat_material`], which uploads the weights texture.
    pub splat: Option<SplatSpec>,
    /// Wind sway `(enabled, amplitude, frequency, pad)`, uploaded to
    /// [`MaterialUniform::wind`]. Zero is off — the scene shader's
    /// flag-off branch leaves the vertex path byte-identical. Set through
    /// [`Material::wind`].
    pub wind: [f32; 4],
    /// Force the transparent pass: with `blend` on the material draws in
    /// the sorted transparent set even when `alpha` and `tint[3]` are both
    /// 1.0 (see [`is_transparent`]). The blend still uses the shader's
    /// computed alpha (`albedo.a * alpha`), so `blend` routes the pass —
    /// it does not invent opacity. Set through [`Material::blended`];
    /// `false` (the default) leaves every existing material's pass
    /// assignment unchanged.
    pub blend: bool,
    /// Absolute emissive colour: `Some(rgb)` makes the shader add
    /// `rgb * emissive` instead of the legacy albedo-tinted
    /// `albedo.rgb * emissive`. `None` (the default) is the legacy path,
    /// so every existing material's emissive term is unchanged. Set
    /// through [`Material::emissive_rgb`]; the scalar `emissive` field
    /// stays the strength multiplier either way.
    pub emissive_rgb: Option<[f32; 3]>,
    /// UV transform scale, uploaded to [`MaterialUniform::uv_transform`]
    /// and applied to the plain/override texture branches only (the splat
    /// branch keeps its own sampling untouched). `[1.0, 1.0]` (the
    /// default) is the identity. Set through
    /// [`Material::uv_transform`].
    pub uv_scale: [f32; 2],
    /// UV transform offset; `[0.0, 0.0]` (the default) is the identity.
    pub uv_offset: [f32; 2],
    /// The per-material texture override hookup: which slots the material
    /// replaces with uploaded bytes. Set through [`Material::override_textures`],
    /// [`Material::override_albedo`] or [`Material::override_normal`] and
    /// registered with [`Renderer::add_material_override`], which uploads the
    /// pixels. `None` is a plain material; a def registered through plain
    /// [`Renderer::add_material`] ignores the hookup (the flag stays off and
    /// the material renders its [`TexId`] slots).
    pub overrides: Option<OverrideSpec>,
    /// The custom-shader pipelines this material draws through: an index
    /// into [`Renderer::custom_shaders`], as returned by
    /// [`Renderer::register_custom_shader`]. `None` (the default) is the
    /// ordinary forward path. A valid handle routes the draw through the
    /// custom pipeline — the opaque variant in the opaque phase, or the
    /// transparent variant in the sorted transparent pass when the
    /// material [`is_transparent`] (see the module doc); an
    /// unknown/out-of-range handle degrades to the forward path. Set
    /// through [`Material::custom_shader`].
    pub custom_shader: Option<u32>,
}

/// Which texture slots a material override replaces. The pixels travel to the
/// renderer at registration through [`Renderer::add_material_override`]; the
/// def itself carries only the hookup, like [`SplatSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct OverrideSpec {
    /// Replace the albedo slot with uploaded bytes.
    pub albedo: bool,
    /// Replace the normal slot with uploaded bytes.
    pub normal: bool,
}

impl Material {
    pub fn new(albedo: TexId) -> Material {
        Material {
            albedo,
            tint: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.85,
            metallic: 0.0,
            emissive: 0.0,
            alpha: 1.0,
            splat: None,
            wind: [0.0; 4],
            blend: false,
            emissive_rgb: None,
            uv_scale: [1.0, 1.0],
            uv_offset: [0.0, 0.0],
            overrides: None,
            custom_shader: None,
        }
    }

    pub fn tinted(mut self, tint: [f32; 4]) -> Material {
        self.tint = tint;
        self
    }

    pub fn rough(mut self, r: f32) -> Material {
        self.roughness = r.clamp(0.0, 1.0);
        self
    }

    pub fn metal(mut self, m: f32) -> Material {
        self.metallic = m.clamp(0.0, 1.0);
        self
    }

    pub fn glow(mut self, e: f32) -> Material {
        self.emissive = e;
        self
    }

    pub fn faded(mut self, a: f32) -> Material {
        self.alpha = a.clamp(0.0, 1.0);
        self
    }

    /// Mark this material as a terrain splat material. The splat-weights
    /// texture is uploaded separately by
    /// [`Renderer::add_splat_material`]; registering the material through
    /// plain [`Renderer::add_material`] ignores the hookup (the flag stays
    /// off and the material renders plain). Per-layer file textures replace
    /// the layers' [`TexId`] slots through
    /// [`Renderer::add_splat_material_layers`].
    #[must_use]
    pub fn splat(mut self, spec: SplatSpec) -> Material {
        self.splat = Some(spec);
        self
    }

    /// Flag-gated wind sway for vegetation-like materials: the scene
    /// shader's vertex stage offsets the vertex by
    /// `amplitude · sin(time·frequency + hash(world_pos))` while the flag
    /// is on. `amplitude` is in world ups and carries the height factor
    /// (grass sways more than trees); `frequency` is in Hz. Off by
    /// default — the flag-off path is byte-identical to the pre-wind
    /// shader.
    #[must_use]
    pub fn wind(mut self, amplitude: f32, frequency: f32) -> Material {
        self.wind = [1.0, amplitude, frequency, 0.0];
        self
    }

    /// Mark both texture slots as overridden. The RGBA8 bytes are uploaded
    /// when the material is registered through
    /// [`Renderer::add_material_override`].
    #[must_use]
    pub fn override_textures(mut self) -> Material {
        self.overrides = Some(OverrideSpec {
            albedo: true,
            normal: true,
        });
        self
    }

    /// Mark the albedo slot as overridden; the normal slot keeps its
    /// [`TexId`] texture.
    #[must_use]
    pub fn override_albedo(mut self) -> Material {
        self.overrides = Some(OverrideSpec {
            albedo: true,
            normal: false,
        });
        self
    }

    /// Mark the normal slot as overridden; the albedo slot keeps its
    /// [`TexId`] texture.
    #[must_use]
    pub fn override_normal(mut self) -> Material {
        self.overrides = Some(OverrideSpec {
            albedo: false,
            normal: true,
        });
        self
    }

    /// Force this material into the transparent pass (see
    /// [`Material::blend`]): it sorts back-to-front with the other
    /// transparent draws even at full `alpha`/`tint[3]`.
    #[must_use]
    pub fn blended(mut self) -> Material {
        self.blend = true;
        self
    }

    /// Give this material an absolute emissive colour: the shader adds
    /// `rgb * emissive` (the [`Material::glow`] scalar stays the
    /// strength) instead of tinting the glow by the albedo.
    #[must_use]
    pub fn emissive_rgb(mut self, rgb: [f32; 3]) -> Material {
        self.emissive_rgb = Some(rgb);
        self
    }

    /// Scale and offset this material's texture UVs (plain and override
    /// branches; the terrain splat branch ignores the transform).
    #[must_use]
    pub fn uv_transform(mut self, scale: [f32; 2], offset: [f32; 2]) -> Material {
        self.uv_scale = scale;
        self.uv_offset = offset;
        self
    }

    /// Draw this material through a registered custom-shader pipeline
    /// (plan §A2): `handle` is the index [`Renderer::register_custom_shader`]
    /// returned for the shader's name (resolve a name any time with
    /// [`Renderer::custom_shader_handle`]). A valid handle routes draws
    /// through that pipeline — opaque materials in the opaque phase,
    /// transparent ones (`blend`/alpha<1/tint alpha<1) in the sorted
    /// transparent pass through the transparent variant (depth writes
    /// off). Instanced draws honour the handle too: an instanced entry
    /// with a valid handle draws through the custom pipeline (transparent
    /// variant for a transparent material, still unsorted) with its
    /// instance group bound, so `std_vertex(inst, input)` applies the
    /// per-instance matrix; a non-wind opaque entry also rides the mesh
    /// path when it is armed (its per-shader mesh variant), while a wind-
    /// flagged or transparent entry stays raster. An unknown handle
    /// degrades to the forward (scene, or scene-transparent) pipeline.
    #[must_use]
    pub fn custom_shader(mut self, handle: u32) -> Material {
        self.custom_shader = Some(handle);
        self
    }
}

/// Whether a material renders in the transparent pass: its `blend` flag is
/// set ([`Material::blended`]), its multiplied alpha (`alpha` field, set
/// through [`Material::faded`]) is below 1.0, or its tint alpha is below
/// 1.0. `blend` forces the pass even when both alphas are 1.0 — the colour
/// alpha still comes from `tint[3]`/texture, so `blend` alone changes
/// pass assignment and depth writes, not the blended result at full
/// alpha. Transparent draws are sorted back-to-front and drawn after the
/// opaque pass with no depth writes (see the module doc).
///
/// Recorded limitation: the alpha inside the albedo *texture* is not known on
/// the CPU, so a textured material whose texels carry alpha < 1.0 but whose
/// `alpha`/`tint[3]` are both 1.0 stays on the opaque pipeline and keeps
/// today's alpha-test behaviour (`scene.wgsl` discards texels whose final
/// alpha is < 0.02). The explicit [`Material::faded`]/tinted-alpha path is
/// what the sorted transparent pass covers.
#[must_use]
pub fn is_transparent(material: &Material) -> bool {
    material.blend || material.alpha < 1.0 || material.tint[3] < 1.0
}

/// The bind-group visibility for the per-draw velocity/params group
/// (`DrawParams`): `VERTEX | FRAGMENT` always, plus `MESH` only when the
/// device enabled `wgpu::Features::EXPERIMENTAL_MESH_SHADER`.
///
/// Declaring a stage's visibility for a feature the device did not enable
/// fails bind-group-layout creation ("Features(EXPERIMENTAL_MESH_SHADER)
/// are required but not enabled on the device"), which would make renderer
/// creation panic on every adapter without mesh shaders (Android/Adreno,
/// any non-mesh backend). The mesh pass itself is only built when the
/// feature is enabled (`meshpass::MeshPass::new` returns `None` otherwise),
/// so the raster scene and depth-resolve pipelines only ever need
/// `VERTEX | FRAGMENT`; with the feature enabled the layout is exactly what
/// the mesh pipelines bind in their `MESH` stage.
#[must_use]
pub fn velocity_layout_visibility(mesh_shaders: bool) -> wgpu::ShaderStages {
    let base = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
    if mesh_shaders {
        base | wgpu::ShaderStages::MESH
    } else {
        base
    }
}

/// GPU-side material: uploaded textures plus the parameter buffer.
pub struct MaterialGpu {
    pub albedo_view: wgpu::TextureView,
    pub normal_view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    pub params: wgpu::Buffer,
    pub bind_group: Option<wgpu::BindGroup>,
    pub def: Material,
    /// The splat-weights texture view; `None` for plain materials, whose
    /// bind group binds the albedo view in its place (never sampled while
    /// the flag is off).
    pub splat_view: Option<wgpu::TextureView>,
    /// The splat layer tints and uv scale; zeroed for plain materials.
    pub splat_params: wgpu::Buffer,
    /// The uploaded per-layer albedo views; a `None` entry binds the
    /// layer's [`TexId`] albedo through the splat slots. All `None` for
    /// plain materials (their splat slots bind dummies) and for splat
    /// materials registered without layer uploads.
    pub splat_albedo_overrides: [Option<wgpu::TextureView>; 4],
    /// The uploaded per-layer normal views; a `None` entry binds the
    /// layer's [`TexId`] normal. All `None` for plain materials and for
    /// splat materials registered without layer uploads.
    pub splat_normal_overrides: [Option<wgpu::TextureView>; 4],
    /// The overridden albedo texture view; `None` for plain materials, whose
    /// bind group binds the [`TexId`] albedo view in its place (never sampled
    /// while the flag is off).
    pub override_albedo_view: Option<wgpu::TextureView>,
    /// The overridden normal texture view; `None` keeps the [`TexId`] normal.
    pub override_normal_view: Option<wgpu::TextureView>,
}

/// A draw the game asks for: one mesh, one material, one world transform.
/// `model` is applied by the raster vertex stage (scene, wind, mesh, shadow);
/// identity means vertices are already in world space. Instanced draws ignore
/// `model` (the instance matrix wins).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Draw {
    pub mesh: u32,
    pub material: u32,
    pub model: Mat4,
}

/// A dynamic point light for the scene pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointLightGpu {
    pub position: Vec3,
    pub radius: f32,
    pub color: [f32; 3],
    pub intensity: f32,
}

/// Everything one frame needs. The lists are owned so the scene view can be
/// built and consumed without borrowing the engine twice.
pub struct SceneView {
    pub camera: Camera,
    pub sun_dir: Vec3,
    pub fog_color: [f32; 3],
    pub fog_density: f32,
    pub draws: Vec<Draw>,
    /// The subset of `draws` that casts shadows. Brushes flagged `no_shadow`
    /// (the arena ceiling) are left out so they do not darken the whole map.
    pub shadow_draws: Vec<Draw>,
    pub lights: Vec<PointLightGpu>,
    pub time: f32,
}

/// Camera uniform block, mirrored in WGSL.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct CameraUniform {
    pub view_proj: [f32; 16],
    pub view: [f32; 16],
    pub inv_view_proj: [f32; 16],
    pub camera_pos: [f32; 4],
    pub sun_dir: [f32; 4],
    pub fog: [f32; 4],
    pub time_res: [f32; 4],
    /// Point-light count for the forward loop (the WGSL `light_count`).
    pub light_count: u32,
    /// The runtime shadow toggle: 1 = the shadow map is sampled, 0 = no
    /// shadow contribution (the WGSL `shadows_on`; formerly the `pad3`
    /// slot, renamed in place — the block stays 336 B). Driven by
    /// [`Renderer::shadows_enabled`]; with it on, `shadow_attenuation`
    /// returns 1.0 immediately, so a shadows-off frame is exactly the
    /// no-caster frame.
    pub shadows_on: u32,
    /// Padding to the WGSL mirror (`pad3b`/`pad3c`).
    pub pad3b: u32,
    /// Padding to the WGSL mirror (`pad3b`/`pad3c`).
    pub pad3c: u32,
    /// The previous frame's (jittered) view-projection; the velocity
    /// output reprojects through it, so the motion vector carries camera
    /// motion and the per-draw translation delta alike.
    pub prev_view_proj: [f32; 16],
}

/// Slots in the light array. `scene.wgsl` loops `light_count` over exactly
/// this many, so the uploaded count must never exceed it — an unclamped count
/// is a WGSL out-of-bounds read.
const MAX_LIGHTS: usize = 16;

/// Light block, mirrored in WGSL.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct LightBlockUniform {
    pub shadow_view_proj: [f32; 16],
    pub lights: [[f32; 8]; MAX_LIGHTS],
}

/// Material parameter block, mirrored in WGSL. `splat_flag` is 1.0 for a
/// registered splat material and 0.0 for a plain one; the WGSL branch must
/// leave every plain-material draw pixel-identical.
///
/// `override_flag` is 1.0 for a material registered through
/// [`Renderer::add_material_override`] with at least one overridden slot;
/// the WGSL override branch reads the dedicated bindings only while it is
/// on.
///
/// `emissive_rgb` carries the absolute emissive colour in xyz with the
/// legacy switch in w: 1.0 keeps the albedo-tinted emissive term
/// (`Material::emissive_rgb` is `None`), 0.0 selects the absolute colour.
/// `uv_transform` is `(scale.x, scale.y, offset.x, offset.y)` for the
/// plain/override sampling branches. Both fields append after `wind`, so
/// every earlier offset — and the pre-existing shader reads — is
/// unchanged.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct MaterialUniform {
    pub tint: [f32; 4],
    pub params: [f32; 4],
    pub splat_flag: f32,
    pub override_flag: f32,
    pub _pad: [f32; 2],
    /// Wind sway `(enabled, amplitude, frequency, pad)`; zero is off.
    pub wind: [f32; 4],
    /// Absolute emissive colour `(r, g, b, legacy_switch)`; the switch is
    /// 1.0 for the albedo-tinted legacy path, 0.0 for absolute colour.
    pub emissive_rgb: [f32; 4],
    /// UV transform `(scale.x, scale.y, offset.x, offset.y)`; identity is
    /// `(1.0, 1.0, 0.0, 0.0)`.
    pub uv_transform: [f32; 4],
}

impl MaterialUniform {
    /// The uniform block for `def` with the registration's pass flags: the
    /// single construction site every material upload goes through, so the
    /// emissive/UV encoding (`Option` → `w` switch, identity defaults)
    /// cannot drift between registration paths.
    fn from_material(def: &Material, splat_flag: f32, override_flag: f32) -> MaterialUniform {
        // `None` encodes (black, w = 1.0): `albedo.rgb * 1.0 + 0.0` is the
        // legacy term bit-exactly. `Some(rgb)` encodes (rgb, w = 0.0): the
        // term is `rgb * emissive`.
        let emissive_rgb = match def.emissive_rgb {
            Some(c) => [c[0], c[1], c[2], 0.0],
            None => [0.0, 0.0, 0.0, 1.0],
        };
        MaterialUniform {
            tint: def.tint,
            params: [def.roughness, def.metallic, def.emissive, def.alpha],
            splat_flag,
            override_flag,
            _pad: [0.0; 2],
            wind: def.wind,
            emissive_rgb,
            uv_transform: [
                def.uv_scale[0],
                def.uv_scale[1],
                def.uv_offset[0],
                def.uv_offset[1],
            ],
        }
    }
}

/// Splat layer block, mirrored in WGSL: the four layer tints plus the layer
/// uv scale. Only read while `splat_flag` is on.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct SplatUniform {
    pub tints: [[f32; 4]; 4],
    pub uv_scale: f32,
    pub _pad: [f32; 3],
}

/// Sky uniform block, mirrored in WGSL.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct SkyUniform {
    pub inv_view_proj: [f32; 16],
    pub camera_pos: [f32; 4],
    pub sun_dir: [f32; 4],
    pub fog: [f32; 4],
    pub time_res: [f32; 4],
    /// Zenith / horizon / ground gradient colours, from `SkySettings`.
    pub zenith: [f32; 4],
    pub horizon: [f32; 4],
    pub ground: [f32; 4],
    /// Sun disk colour in xyz; `sun_intensity` in w.
    pub sun_color: [f32; 4],
    /// `sun_size`, `sun_softness`, `cloud_coverage`, `cloud_speed`.
    pub scalars: [f32; 4],
    /// `exposure` plus pads.
    pub scalars2: [f32; 4],
}

/// IBL uniform block, mirrored in WGSL (`IrradianceParams`). `enabled` is
/// 1.0 while image-based lighting runs; the flag-off branch of `scene.wgsl`
/// is pixel-identical to the pre-IBL shading.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct IblUniform {
    pub intensity: f32,
    pub enabled: f32,
    /// Highest mip level of the prefiltered cubemap; the shader maps
    /// roughness onto it linearly.
    pub max_lod: f32,
    pub _pad: f32,
}

/// The irradiance cubemap face size and the prefiltered mip count. The
/// prefiltered levels are `IBL_SIZE >> i`, so the shader's `max_lod` is
/// `IBL_MIPS - 1`.
const IBL_SIZE: u32 = 256;
const IBL_MIPS: u32 = 5;

/// The GPU side of the image-based lighting: the two cubemap views and the
/// sampler they share. Rebuilt whenever the sky settings change.
struct IblGpu {
    irradiance_view: wgpu::TextureView,
    prefiltered_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
}

/// Post uniform block, mirrored in WGSL. The field order must match
/// `PostParams` in post.wgsl exactly: resolution is a vec2, then five scalars.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct PostUniform {
    pub resolution: [f32; 2],
    pub exposure: f32,
    pub bloom_threshold: f32,
    pub bloom_intensity: f32,
    pub vignette: f32,
    pub desaturate: f32,
    pub tonemap_mode: u32,
}

/// DoF uniform block, mirrored in WGSL (`dof.wgsl`). The field order must
/// match exactly; the three trailing scalars pad the block to 32 bytes.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct DoFParams {
    pub focus: f32,
    pub aperture: f32,
    pub near: f32,
    pub far: f32,
    /// Maximum circle-of-confusion radius, in output pixels.
    pub max_coc: f32,
    pub _pad0: f32,
    pub _pad1: f32,
    pub _pad2: f32,
}

/// The DoF shader's maximum circle-of-confusion radius, in output pixels.
/// Kept small: the demo renders small frames in tests, where a large radius
/// would soften the whole image.
const MAX_COC: f32 = 6.0;

/// SSAO uniform block, mirrored in WGSL (`ssao.wgsl`). The field order must
/// match exactly; the block is 16 bytes, 16-aligned.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct SsaoParams {
    /// Hemisphere-kernel sample radius, in pixels.
    pub radius: f32,
    /// Occlusion strength; 0 makes the pass pixel-identical to off.
    pub intensity: f32,
    pub near: f32,
    pub far: f32,
}

/// The SSAO noise tile: 16 random unit rotation vectors as f32 pairs (a 4x4
/// tile, sampled by the shader as `coord & 3`), from a fixed PCG32 seed so
/// every run and every machine is identical.
fn ssao_noise_data() -> Vec<f32> {
    let mut rng = crate::rng::Rng::new(0x55A0_55A0);
    let mut out = Vec::with_capacity(32);
    for _ in 0..16 {
        let angle = rng.f32() * std::f32::consts::TAU;
        out.push(angle.cos());
        out.push(angle.sin());
    }
    out
}

/// SSR uniform block, mirrored in WGSL (`ssr.wgsl`). The field order must
/// match exactly; the block is 16 bytes, 16-aligned.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct SsrParams {
    /// Ray-march steps; fewer steps shorten the reachable reflection.
    pub steps: f32,
    /// Reflection strength; 0 makes the pass pixel-identical to off.
    pub intensity: f32,
    pub near: f32,
    pub far: f32,
}

/// TAA uniform block, mirrored in WGSL (`taa.wgsl`). The field order must
/// match exactly; the block is 16 bytes, 16-aligned.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct TaaParams {
    pub resolution: [f32; 2],
    /// Weight of the current frame in the history blend: `1 / min(frame,
    /// TAA_ACCUM_RAMP)`, so frame one is the untouched current image.
    pub accumulation: f32,
    pub _pad0: f32,
}

/// Per-draw params block, mirrored in WGSL (`DrawParams` in
/// `scene.wgsl`), bound through a dynamic offset in the scene pass.
/// `velocity.xyz` is the draw's world-space translation velocity in units
/// per second (zero for static draws), `velocity.w` the frame's dt.
/// `model` is the world transform (column-major), `model_on.x` is 1.0 when
/// non-identity else 0.0. The struct is padded to 256 bytes to match the
/// dynamic-offset stride (VELOCITY_STRIDE).
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C, align(256))]
pub struct DrawParams {
    pub velocity: [f32; 4],
    pub model: [f32; 16],
    pub model_on: [f32; 4],
    pub _pad: [f32; 40], // Padding to reach 256 bytes total.
}

/// The velocity buffer's per-draw stride in bytes (256 keeps the dynamic
/// offsets aligned wherever the adapter asks) and the draw capacity.
const VELOCITY_STRIDE: u64 = 256;
const VELOCITY_MAX_DRAWS: usize = 2048;
/// Shadow draws share the params buffer after view draws. Capacity matches
/// VELOCITY_MAX_DRAWS (1 MB total buffer); excess shadow draws are skipped.
const SHADOW_MAX_DRAWS: usize = VELOCITY_MAX_DRAWS;

/// Per-draw instance params block, mirrored in WGSL (`InstanceParams` in
/// `scene.wgsl`), bound at group 3. `enabled` is 1.0 while the draw fetches
/// its world transform from the instance buffer; 0.0 keeps the untouched
/// `world = input.pos` path, so non-instanced frames are byte-identical.
/// `count` is the number of valid entries in the buffer; the renderer never
/// issues a draw with count 0.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct InstanceParams {
    pub enabled: f32,
    pub count: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// One uploaded instance-transform buffer: `count` column-major [`Mat4`]s
/// (64 bytes each — the WGSL `mat4x4<f32>` layout), the params block, and
/// the group-3 bind group binding both. Created once by
/// [`Renderer::add_instance_transforms`] and never re-uploaded; the bind
/// group keeps the buffers alive.
struct InstanceGpu {
    bind_group: wgpu::BindGroup,
    /// The mesh path's variant of `bind_group` (same buffers, the mesh
    /// pipeline's MESH-visibility instance layout); `None` when the mesh
    /// path was not built.
    mesh_bind_group: Option<wgpu::BindGroup>,
    count: u32,
}

/// The TAA accumulation ramp: the history weight settles at
/// `1 / TAA_ACCUM_RAMP` and holds. Eight frames is the decision record's
/// default.
const TAA_ACCUM_RAMP: u64 = 8;

/// Per-draw world velocity clamp, units per second: a degenerate dt would
/// otherwise divide a sub-unit delta into an unbounded velocity.
const MAX_DRAW_VELOCITY: f32 = 100_000.0;

/// Apply a sub-pixel NDC translation to a view-projection, the TAA jitter.
///
/// The offset lands in clip space as `clip.xy += ndc * clip.w`, which is
/// exactly an NDC translation: every consumer of the returned matrix (the
/// camera uniform, the inverse, the shadow fit's inputs, the velocity
/// reprojection) sees the same jittered projection, consistent by
/// construction. Pure so a test can assert the NDC shift directly.
#[must_use]
pub fn jitter_view_proj(vp: Mat4, ndc_x: f32, ndc_y: f32) -> Mat4 {
    let mut m = vp.m;
    for c in 0..4 {
        let w = m[c * 4 + 3];
        m[c * 4] += ndc_x * w;
        m[c * 4 + 1] += ndc_y * w;
    }
    Mat4 { m }
}

/// Decode one half-float (IEEE 754 binary16) bit pattern, the velocity
/// buffer's `Rg16Float` channels. Subnormals decode through their exact
/// value (`man * 2^-24`); normals and infinities through the exponent
/// rebias; a half NaN stays a (widened) NaN.
fn half_to_f32(bits: u16) -> f32 {
    let b = u32::from(bits);
    let sign = (b & 0x8000) << 16;
    let exp = (b >> 10) & 0x1f;
    let man = b & 0x3ff;
    if exp == 0 {
        if man == 0 {
            return f32::from_bits(sign);
        }
        let mag = (man as f32) * (2.0f32).powi(-24);
        return if sign != 0 { -mag } else { mag };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (man << 13));
    }
    let e = exp + 127 - 15;
    f32::from_bits(sign | (e << 23) | (man << 13))
}

/// Shadow uniform block, mirrored in WGSL.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct ShadowUniform {
    pub view_proj: [f32; 16],
}

/// Dynamic-resolution scale clamps: the controller never renders below half
/// resolution or above the surface's own.
pub const DYN_SCALE_MIN: f32 = 0.5;
pub const DYN_SCALE_MAX: f32 = 1.0;

/// The pure dynamic-resolution controller: maps frame times to a resolution
/// scale with hysteresis, so a frame time hovering at the target cannot
/// oscillate the scale. No GPU state lives here — the convergence test feeds
/// it a synthetic frame-time sequence directly.
///
/// The state machine has three states. In band it watches for an *entry*:
/// slower than `target_ms * slow_enter` enters `TooSlow`, faster than
/// `target_ms * fast_enter` enters `TooFast`. While `TooSlow` it keeps
/// dropping the scale by `step` until a frame is at or below
/// `target_ms * slow_exit`; while `TooFast` it keeps raising it until a frame
/// reaches `target_ms * fast_exit`. The exit thresholds sit strictly inside
/// the entry thresholds — that gap is the hysteresis: once slow, the scale
/// only climbs back after frames are clearly *under* budget, and vice versa.
/// [`DynamicRes::update`] returns `Some(new_scale)` only on a frame that
/// actually moved the scale, `None` when the controller is stable (in band,
/// or clamped at a limit).
#[derive(Clone, Copy, Debug)]
pub struct DynamicRes {
    /// The current scale, within `[min, max]`.
    pub scale: f32,
    /// Lower clamp.
    pub min: f32,
    /// Upper clamp.
    pub max: f32,
    /// The frame-time budget in milliseconds.
    pub target_ms: f32,
    /// The scale step, in units of full resolution.
    pub step: f32,
    /// Enter `TooSlow` above `target_ms * slow_enter`.
    slow_enter: f32,
    /// Leave `TooSlow` at or below `target_ms * slow_exit`.
    slow_exit: f32,
    /// Enter `TooFast` below `target_ms * fast_enter`.
    fast_enter: f32,
    /// Leave `TooFast` at or above `target_ms * fast_exit`.
    fast_exit: f32,
    too_slow: bool,
    too_fast: bool,
}

impl Default for DynamicRes {
    fn default() -> Self {
        Self {
            scale: DYN_SCALE_MAX,
            min: DYN_SCALE_MIN,
            max: DYN_SCALE_MAX,
            // 60 fps: the budget every knob table quotes.
            target_ms: 1000.0 / 60.0,
            step: 0.1,
            slow_enter: 1.2,
            slow_exit: 1.05,
            fast_enter: 0.8,
            fast_exit: 0.95,
            too_slow: false,
            too_fast: false,
        }
    }
}

impl DynamicRes {
    /// Feed one frame time; returns the new scale when this frame moved it.
    pub fn update(&mut self, frame_ms: f32) -> Option<f32> {
        let t = self.target_ms;
        if self.too_slow {
            if frame_ms > t * self.slow_exit {
                return self.move_scale(-self.step);
            }
            self.too_slow = false;
        } else if self.too_fast {
            if frame_ms < t * self.fast_exit {
                return self.move_scale(self.step);
            }
            self.too_fast = false;
        }
        // In band: only the entry thresholds act here, so a frame between an
        // exit and its entry threshold moves nothing (the hysteresis gap).
        if frame_ms > t * self.slow_enter {
            self.too_slow = true;
            return self.move_scale(-self.step);
        }
        if frame_ms < t * self.fast_enter {
            self.too_fast = true;
            return self.move_scale(self.step);
        }
        None
    }

    /// Move the scale by `d`, clamped; `None` when the clamp held it.
    fn move_scale(&mut self, d: f32) -> Option<f32> {
        let next = (self.scale + d).clamp(self.min, self.max);
        if next == self.scale {
            return None;
        }
        self.scale = next;
        Some(next)
    }
}

/// A documented quality preset: a fixed knob set plus the renderer's
/// resolution scale. Presets are pure data ([`QualityPreset::knobs`]) and an
/// explicit [`QualityPreset::apply`]; nothing applies one unless the caller
/// does, so default frames stay on the renderer's own defaults.
///
/// | preset | scale | shadow | bloom | ssr steps | taa | ssao |
/// | --- | --- | --- | --- | --- | --- | --- |
/// | Low | 0.75 | 1024 | 1 | 8 | off | off |
/// | Medium | 0.9 | 2048 | 2 | 16 | on | on |
/// | High | 1.0 | 2048 | 1 | 32 | off | off |
/// | Ultra | 1.0 | 2048 | 4 | 32 | on | on |
///
/// High is the renderer's shipped default knob set exactly, so applying it
/// is a no-op and default frames are byte-identical to the pre-preset path.
/// MSAA stays fixed at 4 samples on every preset (`backend.rs`); a preset
/// does not touch it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum QualityPreset {
    Low,
    Medium,
    #[default]
    High,
    Ultra,
}

impl QualityPreset {
    /// Every preset, in menu order.
    pub const ALL: [QualityPreset; 4] = [
        QualityPreset::Low,
        QualityPreset::Medium,
        QualityPreset::High,
        QualityPreset::Ultra,
    ];

    /// The preset's knob set, pure data — the same values [`apply`] writes.
    #[must_use]
    pub const fn knobs(self) -> QualityKnobs {
        match self {
            Self::Low => QualityKnobs {
                resolution_scale: 0.75,
                shadow_size: 1024,
                bloom_iterations: 1,
                ssr_steps: 8,
                taa_enabled: false,
                ssao_enabled: false,
            },
            Self::Medium => QualityKnobs {
                resolution_scale: 0.9,
                shadow_size: 2048,
                bloom_iterations: 2,
                ssr_steps: 16,
                taa_enabled: true,
                ssao_enabled: true,
            },
            Self::High => QualityKnobs {
                resolution_scale: 1.0,
                shadow_size: 2048,
                bloom_iterations: 1,
                ssr_steps: 32,
                taa_enabled: false,
                ssao_enabled: false,
            },
            Self::Ultra => QualityKnobs {
                resolution_scale: 1.0,
                shadow_size: 2048,
                bloom_iterations: 4,
                ssr_steps: 32,
                taa_enabled: true,
                ssao_enabled: true,
            },
        }
    }

    /// The preset's index in [`QualityPreset::ALL`], for menu cycling.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Low => 0,
            Self::Medium => 1,
            Self::High => 2,
            Self::Ultra => 3,
        }
    }

    /// The preset at `index` in [`QualityPreset::ALL`], wrapping.
    #[must_use]
    pub const fn from_index(index: usize) -> Self {
        Self::ALL[index % Self::ALL.len()]
    }

    /// Apply the knob set to `renderer`: the plain knobs are written, the
    /// shadow map is recreated when its size differs, and the resolution
    /// scale goes through the setter that recreates the internal targets on
    /// a change. Calling it twice is idempotent.
    pub fn apply(self, renderer: &mut Renderer) {
        let k = self.knobs();
        renderer.bloom_iterations = k.bloom_iterations;
        renderer.ssr_steps = k.ssr_steps;
        renderer.taa_enabled = k.taa_enabled;
        renderer.ssao_enabled = k.ssao_enabled;
        if renderer.shadow_size != k.shadow_size {
            renderer.recreate_shadow(k.shadow_size);
        }
        renderer.set_resolution_scale(k.resolution_scale);
        renderer.quality = self;
    }
}

/// One preset's documented knob values (see [`QualityPreset`]'s table).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QualityKnobs {
    pub resolution_scale: f32,
    pub shadow_size: u32,
    pub bloom_iterations: u32,
    pub ssr_steps: u32,
    pub taa_enabled: bool,
    pub ssao_enabled: bool,
}

/// The renderer.
pub struct Renderer {
    pub gpu: Gpu,
    pub scene_pipeline: wgpu::RenderPipeline,
    /// The wind-sway variant of `scene_pipeline` (same state, the
    /// `scene_wind.wgsl` vertex stage): routed per draw for materials whose
    /// `wind` flag is on.
    pub scene_wind_pipeline: wgpu::RenderPipeline,
    /// The transparent variant of `scene_pipeline`: identical state (same
    /// module, layout, targets and blend) except depth writes are off and the
    /// compare is `LessEqual`, so back-to-front transparent draws blend over
    /// the opaque pass without occluding each other. Routed per draw for
    /// materials [`is_transparent`] reports transparent.
    pub scene_transparent_pipeline: wgpu::RenderPipeline,
    /// The skinned variant of `scene_pipeline`: identical state (same
    /// module and layout) with the 64-byte skin-record vertex layout
    /// ([`skinned_vertex_layout`]). Routed per draw for meshes registered
    /// through [`Self::add_skinned_mesh`]; skinned draws ignore wind and
    /// custom shaders (see the module doc).
    pub scene_skinned_pipeline: wgpu::RenderPipeline,
    /// The skinned variant of `scene_transparent_pipeline` (depth writes
    /// off, `LessEqual`, skinned vertex layout): the transparent-skinned
    /// draws' pipeline.
    pub scene_transparent_skinned_pipeline: wgpu::RenderPipeline,
    /// The scene pipeline's layout (globals, material, per-draw params,
    /// instance group), stored so [`Self::register_custom_shader`] can
    /// build custom pipelines against the exact bind-group layouts the
    /// scene pass binds.
    pub scene_pipeline_layout: wgpu::PipelineLayout,
    /// The registered custom-shader pipelines, in registration order; a
    /// material's `custom_shader` field is an index into this list. Empty
    /// unless an app/plugin registered one — frames without custom
    /// materials are unchanged.
    pub custom_shaders: Vec<crate::render::custom_shader::CustomShader>,
    pub shadow_pipeline: wgpu::RenderPipeline,
    /// The skinned variant of `shadow_pipeline` (same state and module,
    /// skinned vertex layout): skinned shadow casters draw through it so
    /// their posed (compute-output) geometry casts the shadow.
    pub shadow_skinned_pipeline: wgpu::RenderPipeline,
    pub sky_pipeline: wgpu::RenderPipeline,
    pub composite_pipeline: wgpu::RenderPipeline,
    /// The composite variant that writes the Rgba16Float intermediate when
    /// the FXAA resolve runs; a pipeline's target format must match the
    /// pass's attachment, and the two differ exactly when FXAA is on.
    pub composite_fxaa_pipeline: wgpu::RenderPipeline,
    pub bright_pipeline: wgpu::RenderPipeline,
    pub blur_pipeline: wgpu::RenderPipeline,
    pub blur_v_pipeline: wgpu::RenderPipeline,
    pub global_layout: wgpu::BindGroupLayout,
    pub material_layout: wgpu::BindGroupLayout,
    pub camera_buffer: wgpu::Buffer,
    pub light_buffer: wgpu::Buffer,
    pub sky_buffer: wgpu::Buffer,
    pub post_buffer: wgpu::Buffer,
    pub shadow_buffer: wgpu::Buffer,
    pub global_bind_group: wgpu::BindGroup,
    pub sky_bind_group: wgpu::BindGroup,
    pub post_bind_group: wgpu::BindGroup,
    pub post_bind_composite: wgpu::BindGroup,
    pub post_bind_bloom_a: wgpu::BindGroup,
    pub post_bind_bloom_b: wgpu::BindGroup,
    pub shadow_bind_group: wgpu::BindGroup,
    pub materials: Vec<MaterialGpu>,
    pub meshes: Vec<GpuMesh>,
    pub shadow_texture: wgpu::Texture,
    pub shadow_view: wgpu::TextureView,
    pub shadow_sampler: wgpu::Sampler,
    pub scene_texture: wgpu::Texture,
    pub scene_view: wgpu::TextureView,
    pub msaa_texture: wgpu::Texture,
    pub msaa_view: wgpu::TextureView,
    pub bloom_a: wgpu::Texture,
    pub bloom_a_view: wgpu::TextureView,
    pub bloom_b: wgpu::Texture,
    pub bloom_b_view: wgpu::TextureView,
    /// The intermediate the composite writes when FXAA runs, at the internal
    /// (scaled) size; the resolve reads it and writes the full-size final target.
    pub fxaa_texture: wgpu::Texture,
    pub fxaa_view: wgpu::TextureView,
    pub fxaa_pipeline: wgpu::RenderPipeline,
    pub fxaa_bind_group: wgpu::BindGroup,
    /// Single-sample depth written by the pre-pass; DoF (and later SSAO/SSR)
    /// sample it. MSAA depth can be neither resolved nor sampled, hence the
    /// fragment-less pre-pass instead of a resolve.
    pub depth_resolve_texture: wgpu::Texture,
    pub depth_resolve_view: wgpu::TextureView,
    pub depth_pipeline: wgpu::RenderPipeline,
    /// The skinned variant of `depth_pipeline` (same vertex-only state,
    /// skinned vertex layout): skinned draws' depth-resolve entries.
    pub depth_skinned_pipeline: wgpu::RenderPipeline,
    /// The DoF output: full-resolution linear colour the post chain reads
    /// when DoF runs.
    pub dof_texture: wgpu::Texture,
    pub dof_view: wgpu::TextureView,
    pub dof_pipeline: wgpu::RenderPipeline,
    pub dof_layout: wgpu::BindGroupLayout,
    pub dof_buffer: wgpu::Buffer,
    pub dof_bind_group: wgpu::BindGroup,
    /// Whether the post chain currently reads the DoF output; the bind groups
    /// are rebuilt when the flag flips, so a runtime toggle is safe (once per
    /// flip, not per frame).
    post_dof_state: bool,
    /// The SSAO output: full-resolution `scene * occlusion` the post chain
    /// reads when SSAO runs.
    pub ssao_texture: wgpu::Texture,
    pub ssao_view: wgpu::TextureView,
    pub ssao_pipeline: wgpu::RenderPipeline,
    pub ssao_layout: wgpu::BindGroupLayout,
    pub ssao_buffer: wgpu::Buffer,
    pub ssao_bind_group: wgpu::BindGroup,
    /// The 4x4 random-rotation tile the hemisphere kernel is oriented by.
    ssao_noise_view: wgpu::TextureView,
    /// Whether the post chain currently reads the SSAO output; like
    /// `post_dof_state`, the bind groups are rebuilt once per flip.
    post_ssao_state: bool,
    /// The SSR output: full-resolution scene + reflections the post chain
    /// reads when SSR runs.
    pub ssr_texture: wgpu::Texture,
    pub ssr_view: wgpu::TextureView,
    pub ssr_pipeline: wgpu::RenderPipeline,
    pub ssr_layout: wgpu::BindGroupLayout,
    pub ssr_buffer: wgpu::Buffer,
    pub ssr_bind_group: wgpu::BindGroup,
    pub taa_layout: wgpu::BindGroupLayout,
    /// Whether the post chain currently reads the SSR output; like
    /// `post_dof_state`, the bind groups are rebuilt once per flip.
    post_ssr_state: bool,
    /// The velocity buffer: screen-space motion vectors (Rg16Float — the
    /// 16-bit format the MSAA pass can resolve; the motion values are small
    /// UV offsets, so half precision is ample) the scene pass writes and the
    /// TAA resolve reprojects with. Always written — the colour path never
    /// reads it, so a TAA-off frame is pixel-identical to the pre-TAA path.
    pub velocity_texture: wgpu::Texture,
    pub velocity_view: wgpu::TextureView,
    pub msaa_velocity_texture: wgpu::Texture,
    pub msaa_velocity_view: wgpu::TextureView,
    /// Per-draw velocity uniforms, uploaded each frame and bound through a
    /// dynamic offset in the scene pass.
    velocity_buffer: wgpu::Buffer,
    velocity_bind_group: wgpu::BindGroup,
    /// CPU scratch for the per-frame velocity upload.
    velocity_scratch: Vec<DrawParams>,
    /// The group-3 instance layout: the per-draw params block plus the
    /// transform array, referenced by the scene and depth-resolve pipelines.
    instance_layout: wgpu::BindGroupLayout,
    /// The flag-off instance bind group: `enabled = 0` plus one identity row.
    /// Every non-instanced scene/depth draw binds it — the pipeline layout
    /// requires the group, and the shader's gated branch never reads the
    /// matrices while the flag is off.
    instance_bind_group: wgpu::BindGroup,
    /// The uploaded instance-transform buffers, indexed by handle.
    instances: Vec<InstanceGpu>,
    /// The per-frame instanced draw queue: `(mesh, material, instance
    /// handle)` entries drawn after `SceneView::draws` in the scene and
    /// depth-resolve passes; cleared every frame.
    instanced_queue: Vec<(u32, u32, u32)>,
    /// Total instance-transform uploads since construction. The buffers are
    /// uploaded once and never re-uploaded; the counter is the lifecycle
    /// test's seam.
    instance_upload_count: u64,
    /// The previous frame's draw list, for matching draws to compute the
    /// per-draw translation delta.
    prev_draws: Vec<Draw>,
    /// The previous frame's (jittered) view-projection; `None` before the
    /// first frame, where the velocity is zero by construction.
    last_vp: Option<Mat4>,
    /// The previous frame's `SceneView::time`, for the velocity dt.
    last_time: f32,
    /// The GPU frustum cull pass: a compute pass that tests the frame's
    /// draws against the camera frustum and writes one indirect draw record
    /// per draw slot — or, compacted ([`Renderer::cull_compaction_enabled`]),
    /// a visible-only list (`render::cull`).
    pub cull: cull::GpuCull,
    /// Whether the scene and depth passes draw through the cull pass's
    /// indirect records. Off by default, so frames stay byte-identical to
    /// the pre-culling path. `Feature::GpuCulling` reports the feature as
    /// shipped (implemented, active where compute exists); this knob is what
    /// turns the pass on.
    pub cull_enabled: bool,
    /// Whether the adapter supports indirect execution; without it the knob
    /// degrades to direct draws (the engine never fails a frame over it).
    /// Caps-derived (`INDIRECT_EXECUTION`); public so a test can simulate an
    /// adapter's answer and exercise the degrade paths.
    pub cull_supported: bool,
    /// Whether the cull compacts its records into a visible-only list (a
    /// count, the compacted args and a parallel source-slot buffer) instead
    /// of one fixed-slot record per draw. Off by default: the fixed-slot
    /// records are the byte-identical baseline. The scene and depth passes
    /// issue one indirect draw per visible slot at its compacted position,
    /// with per-draw state keyed by the source slot (`render::cull`).
    pub cull_compaction_enabled: bool,
    /// Whether the adapter exposes `MULTI_DRAW_INDIRECT_COUNT` (wgpu 31's
    /// count-based indirect draw, negotiated additively in `render::backend`);
    /// without it the compaction knob degrades to fixed-slot records (the
    /// card's degrade rule — the Metal adapter never has it, the Vulkan one
    /// gates on `VK_EXT_draw_indirect_count`).
    compaction_supported: bool,
    /// Whether the occlusion half of the cull runs: the depth-based test
    /// (`render::cull::GpuCull::record_with_occlusion`) flags draws fully
    /// hidden behind this frame's depth resolve, and the cull's frustum test
    /// ANDs the flags — so fully-hidden draws never reach the indirect list.
    /// Conservative by construction (every doubt keeps the draw); the depth
    /// pre-pass runs whenever it is on. Off by default, so frames stay
    /// byte-identical to the frustum-only path. `Feature::GpuCulling` reports
    /// the feature as shipped; this knob is what turns the half on.
    pub cull_occlusion_enabled: bool,
    /// Whether the occlusion mechanism is supported (the gate's `supported`
    /// fold: indirect execution for the cull dispatch + compute for the test;
    /// depth sampling in compute is backend-universal in wgpu 31). Without it
    /// the knob degrades to the frustum-only path — the engine never fails a
    /// frame over it.
    occlusion_supported: bool,
    /// Evidence: how many draws the last frame's occlusion test flagged as
    /// fully hidden (`culled_by_occlusion` on the evidence line). Zero while
    /// the knob is off or degraded.
    pub culled_by_occlusion: u32,
    /// CPU scratch for the per-frame cull input.
    cull_scratch: Vec<(Aabb, u32)>,
    /// The clustered-lighting light-list pass: a compute pass that builds
    /// per-cluster light lists from the frame's point lights
    /// (`render::lightgrid`).
    pub light_grid: lightgrid::GpuLightGrid,
    /// Whether the scene pass reads the clustered light lists instead of the
    /// fixed ≤16-light forward loop. Off by default, so frames stay
    /// byte-identical to the pre-clustered path. `Feature::ClusteredLighting`
    /// reports the feature as shipped (implemented, active where compute
    /// exists); this knob is what turns the path on.
    pub clustered_lighting_enabled: bool,
    /// Whether the renderer's ray-tracing path runs: build the frame's
    /// acceleration structures from the draws' meshes and evaluate
    /// ray-traced shadow occlusion and reflection hits against them
    /// (`render::rt`) — the `raytracing` example's path, generalised into
    /// the renderer. Off by default, so frames stay byte-identical to the
    /// raster path. The report is evidence/stats — the pixels always come
    /// from the raster forward pass. `Feature::RayTracing` /
    /// `Feature::RayQuery` report the feature as shipped (implemented,
    /// active where the adapter supports it); this knob is what turns the
    /// path on.
    pub rt_enabled: bool,
    /// Whether the adapter exposes ray tracing (the gate's `supported`
    /// fold); without it the knob degrades to a no-op, so unsupported
    /// frames are byte-identical either way. (the Metal adapter
    /// answers `ray_query=true`, so the path runs here; a CPU-only adapter
    /// never has it.)
    rt_supported: bool,
    /// The frame's ray-tracing acceleration structures, rebuilt each frame
    /// while the path runs.
    pub rt: rt::RtStructures,
    /// The latest frame's ray-traced evaluation (evidence/stats).
    pub rt_report: rt::RtReport,
    /// The GPU ray-tracing path (`render::gpu_rt`): acceleration structures
    /// built through wgpu + a ray-tracing-pipeline probe tracing the same
    /// rays as `rt_report`. `None` where the device lacks
    /// `EXPERIMENTAL_RAY_TRACING_PIPELINES` (the Metal adapter, lavapipe CI)
    /// — the CPU path above remains the behavior there.
    gpu_rt: Option<gpu_rt::GpuRt>,
    /// The latest frame's GPU ray-tracing probe (evidence/stats; `ran` is
    /// true exactly when a probe traced rays and read counts back).
    pub gpu_rt_report: gpu_rt::GpuRtReport,
    /// Whether the scene pass draws through the mesh-shader path
    /// (`render::meshpass`): task+mesh stages producing the same pixels as
    /// the raster vertex+fragment path for the same draws. Off by default,
    /// so frames stay byte-identical to the raster path. `Feature::MeshShaders`
    /// reports the feature as shipped (implemented, active where the adapter
    /// supports it); this knob is what turns the path on.
    pub mesh_enabled: bool,
    /// Whether the adapter exposes mesh shading (the gate's `supported`
    /// fold — which also folds in the software-rasterizer guard, so a
    /// software adapter never arms the path even where its caps advertise
    /// the feature); without it the knob degrades to the raster path, so
    /// unsupported frames are byte-identical either way. (the Metal adapter
    /// adapter answers `mesh_shaders=true`; lavapipe CI is guarded off.)
    mesh_supported: bool,
    /// The mesh-shader draw path: `None` where the device lacks
    /// `EXPERIMENTAL_MESH_SHADER` or the adapter's mesh-output limits are
    /// smaller than the shader's workgroup arrays.
    mesh_pass: Option<meshpass::MeshPass>,
    /// The latest frame's mesh-path evidence (evidence/stats: `ran` is true
    /// exactly when mesh tasks were dispatched).
    pub mesh_report: meshpass::MeshReport,
    /// Per-mesh mesh-data bind groups (the mesh stage's vertex/index
    /// storage group), parallel to `meshes`; `None` entries mean the path
    /// was not built (the device lacks the feature) and the draw falls back
    /// to raster.
    mesh_data_groups: Vec<Option<wgpu::BindGroup>>,
    /// The flag-off instance group for the mesh path (the mesh stage's
    /// group 3): `None` when the path was not built.
    mesh_instance_bind_group: Option<wgpu::BindGroup>,
    /// CPU scratch for the per-frame mesh-table upload.
    mesh_table_scratch: Vec<MeshDrawRecord>,
    /// Whether the temporal resolve runs. Mirrors `PostSettings::taa_enabled`;
    /// off by default, so the pre-TAA frame stays the baseline.
    pub taa_enabled: bool,
    /// Jitter amplitude scale in texels; mirrors `PostSettings::taa_jitter`.
    /// 0 disables the sub-pixel motion (the resolve still runs).
    pub taa_jitter: f32,
    /// The frame counter the jitter sequence and the accumulation ramp read;
    /// advances only while TAA runs, so an off frame is bit-identical to the
    /// pre-TAA path.
    taa_frame: u64,
    /// The TAA output the bloom/composite read when the resolve runs.
    pub taa_texture: wgpu::Texture,
    pub taa_view: wgpu::TextureView,
    /// The history ping-pong: the resolve reads one and writes the other
    /// (beside the `taa_view` output), swapping every frame.
    taa_history: [wgpu::Texture; 2],
    taa_history_views: [wgpu::TextureView; 2],
    taa_phase: usize,
    pub taa_pipeline: wgpu::RenderPipeline,
    taa_buffer: wgpu::Buffer,
    /// One bind group per history phase (the group binds the textures the
    /// pass reads); rebuilt on every post-chain flip and on resize.
    taa_bind_groups: Vec<wgpu::BindGroup>,
    /// Whether the post chain currently reads the TAA output; like
    /// `post_dof_state`, the bind groups are rebuilt once per flip.
    post_taa_state: bool,
    pub depth_view: wgpu::TextureView,
    pub font_view: wgpu::TextureView,
    pub font_sampler: wgpu::Sampler,
    pub size: wgpu::Extent3d,
    /// The internal target size: `size` (the surface) times
    /// [`Self::resolution_scale`], at least 1px. Every scene/post target is
    /// created at this size; only the final composite/FXAA resolve and the
    /// offscreen target are full surface size. Equal to `size` at the default
    /// scale of 1.0.
    internal_size: wgpu::Extent3d,
    /// Internal render scale in `[DYN_SCALE_MIN, DYN_SCALE_MAX]`; 1.0 (the
    /// default) renders at the surface's own resolution. Change it through
    /// [`Self::set_resolution_scale`], which recreates the internal targets
    /// when the scaled size actually moves.
    resolution_scale: f32,
    /// Whether the dynamic-resolution controller drives the scale from frame
    /// times. Off by default; the engine feeds [`Self::update_dynamic_res`]
    /// each frame while it is on.
    pub dynamic_resolution: bool,
    /// The dynamic-resolution controller state (pure; see [`DynamicRes`]).
    dynamic_res: DynamicRes,
    /// The quality preset last applied; [`QualityPreset::default`] (High) is
    /// the renderer's shipped knob set, so nothing is applied by default.
    quality: QualityPreset,
    /// The shadow map's edge length in pixels. Fixed at 2048 unless a preset
    /// shrinks it ([`QualityPreset::apply`]).
    shadow_size: u32,
    /// Whether the directional shadow map affects the frame. On (the
    /// default) the shadow pass draws `SceneView::shadow_draws` and the
    /// scene shaders sample the map. Off skips the shadow pass entirely
    /// and uploads `shadows_on = 0` in the camera block, so
    /// `shadow_attenuation` returns 1.0 before sampling: the frame is
    /// exactly the no-caster frame, at any moment — no pass rebuilds, no
    /// stale-map hazard (the map is simply never read). Custom shaders
    /// calling `shade_lit` inherit the toggle through the same flag.
    /// `Engine::apply_video_settings` drives this from `video.shadows`.
    pub shadows_enabled: bool,
    /// The offscreen colour target, in the swapchain format. Created lazily by
    /// `ensure_offscreen` so the offscreen path matches the composite pass.
    pub offscreen: Option<wgpu::Texture>,
    /// The view of `offscreen`, cached beside it: `offscreen_view` used to
    /// build a fresh `TextureView` every frame.
    offscreen_view_cached: Option<wgpu::TextureView>,
    /// The post bind-group layout, created once. It is immutable; rebuilding
    /// it on every resize re-created an identical object.
    pub post_layout: wgpu::BindGroupLayout,
    /// Plugin-registered render passes. The frame path runs them at their
    /// declared stage boundaries ([`Renderer::render`]); [`Renderer::run_passes`]
    /// drives them directly with a context that carries no GPU resources.
    pub passes: Vec<Box<dyn crate::render::passes::RenderPass>>,
    /// The frame number handed to registered passes ([`crate::render::passes::PassContext::frame`]).
    pass_frame: u64,
    /// Scratch space the registered passes share within one frame.
    pass_scratch: Vec<u8>,
    /// The serialized pipeline cache every pipeline was created through,
    /// or `None` when the device lacks the PIPELINE_CACHE feature.
    pub pipeline_cache: Option<wgpu::PipelineCache>,
    pub exposure: f32,
    pub bloom_threshold: f32,
    pub bloom_intensity: f32,
    /// Horizontal+vertical blur pairs per frame. 0 skips the blur entirely;
    /// the demo drives this from `PostSettings::bloom_iterations`.
    pub bloom_iterations: u32,
    /// Which tonemap the composite applies (`Tonemap::mode`).
    pub tonemap_mode: u32,
    /// Whether the FXAA edge-antialiasing resolve runs after the composite.
    pub fxaa_enabled: bool,
    /// Whether the depth-of-field pass runs.
    pub dof_enabled: bool,
    /// Focus distance in world units; what lands in focus stays sharp.
    pub dof_focus: f32,
    /// Circle-of-confusion growth in pixels per world unit from the focus
    /// plane, clamped to [`MAX_COC`].
    pub dof_aperture: f32,
    /// Whether the screen-space ambient occlusion pass runs. Mirrors
    /// `PostSettings::ssao_enabled`; off by default, so the pre-SSAO frame
    /// stays the baseline.
    pub ssao_enabled: bool,
    /// Hemisphere-kernel sample radius in pixels; mirrors
    /// `PostSettings::ssao_radius`.
    pub ssao_radius: f32,
    /// How strongly the occlusion term darkens the scene; mirrors
    /// `PostSettings::ssao_intensity`. 0 is a pixel-identical pass-through.
    pub ssao_intensity: f32,
    /// Whether the screen-space reflections pass runs. Mirrors
    /// `PostSettings::ssr_enabled`; off by default, so the pre-SSR frame
    /// stays the baseline.
    pub ssr_enabled: bool,
    /// Ray-march steps; mirrors `PostSettings::ssr_steps`.
    pub ssr_steps: u32,
    /// How strongly reflections brighten the scene; mirrors
    /// `PostSettings::ssr_intensity`. 0 is a pixel-identical pass-through.
    pub ssr_intensity: f32,
    pub vignette: f32,
    pub desaturate: f32,
    /// The sky settings the sky shader reads and the IBL cubemaps are built
    /// from. Change through [`Renderer::set_sky_settings`], which invalidates
    /// the cubemaps so the next frame rebuilds them.
    sky_settings: SkySettings,
    /// Whether the scene pass samples the irradiance and prefiltered
    /// cubemaps. Off (the default) renders pixel-identically to the pre-IBL
    /// shading; the cubemaps are built lazily on first enable.
    pub ibl_enabled: bool,
    /// Multiplier on the IBL ambient and specular terms.
    pub ibl_intensity: f32,
    /// The built cubemaps; `None` until IBL is first enabled, and back to
    /// `None` after a sky-settings change invalidates them.
    ibl: Option<IblGpu>,
    pub ibl_buffer: wgpu::Buffer,
    /// The 1x1 cube texture and filtering sampler bound in the global group
    /// while the cubemaps are unbuilt; never sampled with the flag off.
    dummy_cube_view: wgpu::TextureView,
    cube_sampler: wgpu::Sampler,
}

impl Renderer {
    /// Build the renderer, upload every texture and create every pipeline.
    pub fn new(gpu: Gpu, texture_size: u32) -> Renderer {
        Self::with_pipeline_cache(gpu, texture_size, None)
    }

    /// Build the renderer with a serialized pipeline cache.
    ///
    /// `cache_data` must come from a previous
    /// [`Renderer::pipeline_cache_data`] on a comparable driver; blobs are
    /// driver-specific, and the fallback makes a blob from another driver or
    /// an older wgpu start an empty cache instead of failing. Persist the
    /// extracted blob between runs to skip driver-side compilation at
    /// startup.
    pub fn with_pipeline_cache(gpu: Gpu, texture_size: u32, cache_data: Option<&[u8]>) -> Renderer {
        // Clone the handles so `gpu` can be moved into the struct at the end.
        let device = gpu.device.clone();
        let _queue = gpu.queue.clone();
        let shadow_size = 2048u32;

        // Every pipeline below is created through this cache, so the blob
        // extracted after construction contains all of them. Creating a
        // cache needs the device's PIPELINE_CACHE feature; the backend
        // requests it where the adapter has it. Without it there is no
        // cache to seed or extract, and the pipelines simply run uncached.
        //
        // SAFETY: wgpu requires `data` to have come from a previous
        // `PipelineCache::get_data`; callers pass exactly that, or None,
        // and `fallback: true` downgrades anything else to an empty cache.
        let pipeline_cache = if device.features().contains(wgpu::Features::PIPELINE_CACHE) {
            Some(unsafe {
                device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                    label: Some("pipeline cache"),
                    data: cache_data,
                    fallback: true,
                })
            })
        } else {
            None
        };

        // The cull pass: capabilities from the adapter (the workgroup clamp)
        // and the indirect-execution check the knob degrades on.
        let caps = Capabilities::from_gpu(&gpu);
        // The ray-tracing knob degrades on adapters without ray tracing.
        let rt_supported = caps.ray_traced();
        // The GPU ray-tracing path builds where the device exposes ray-
        // tracing pipelines (wgpu 31: Vulkan); elsewhere it is `None` and the
        // CPU `render::rt` path remains the behavior.
        let gpu_rt = gpu_rt::GpuRt::new(&gpu);
        let cull_supported = gpu
            .adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::INDIRECT_EXECUTION);
        let compaction_supported = gpu
            .adapter
            .features()
            .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT);
        // The occlusion half degrades on adapters without indirect execution
        // (its flags feed the cull dispatch) or compute; the depth sampling
        // itself is backend-universal in wgpu 31.
        let occlusion_supported = cull_supported && caps.compute;
        let cull = cull::GpuCull::new(&device, &_queue, &caps);
        // The clustered-lighting pass: same capability clamp as the cull.
        let light_grid = lightgrid::GpuLightGrid::new(&device, &_queue, &caps);

        // ---- textures ----------------------------------------------------
        let mut materials = Vec::new();
        // One zeroed splat block shared by every plain material: the splat
        // slots of their bind groups point here and are never sampled.
        let empty_splat = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("empty splat params"),
            contents: bytemuck::bytes_of(&SplatUniform {
                tints: [[0.0; 4]; 4],
                uv_scale: 0.0,
                _pad: [0.0; 3],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        for id in TexId::ALL {
            let albedo: TextureData = crate::asset::texture::albedo(*id, texture_size);
            let normal: TextureData = crate::asset::texture::normal(*id, texture_size);
            let (a_tex, sampler, a_view) =
                gpu.upload_texture(albedo.width, albedo.height, &albedo.rgba, id.name());
            let (_, _, n_view) = gpu.upload_texture(
                normal.width,
                normal.height,
                &normal.rgba,
                &format!("{}_normal", id.name()),
            );
            let params = MaterialUniform::from_material(&Material::new(*id), 0.0, 0.0);
            let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("material params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            materials.push(MaterialGpu {
                albedo_view: a_view,
                normal_view: n_view,
                sampler,
                params: params_buffer,
                bind_group: None,
                def: Material::new(*id),
                splat_view: None,
                splat_params: empty_splat.clone(),
                splat_albedo_overrides: core::array::from_fn(|_| None),
                splat_normal_overrides: core::array::from_fn(|_| None),
                override_albedo_view: None,
                override_normal_view: None,
            });
            let _ = a_tex;
        }

        let font = crate::asset::font::build();
        let (font_tex, _, font_view) =
            gpu.upload_texture(font.width, font.height, &font.rgba, "font");
        let _ = font_tex;
        // Glyphs must stay crisp: the font sampler is nearest, not linear.
        let font_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("font sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        // ---- uniform buffers --------------------------------------------
        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let light_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lights"),
            size: std::mem::size_of::<LightBlockUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sky_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sky"),
            size: std::mem::size_of::<SkyUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let post_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("post"),
            size: std::mem::size_of::<PostUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow"),
            size: std::mem::size_of::<ShadowUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ibl_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ibl"),
            size: std::mem::size_of::<IblUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // The global group's IBL slots need a binding before the cubemaps
        // exist (they are built lazily, on first enable): a 1x1 dummy cube
        // and a filtering sampler. The flag in the parameter block gates
        // every sample, so nothing reads them while IBL is off.
        let dummy_cube = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ibl dummy"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let dummy_cube_view = dummy_cube.create_view(&wgpu::TextureViewDescriptor {
            label: Some("ibl dummy"),
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let cube_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("cube sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let _ = dummy_cube;

        // ---- bind group layouts -----------------------------------------
        let global_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("global layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                // IBL slots: the parameter block, the irradiance and
                // prefiltered cubemaps and their sampler. Bound to a 1x1
                // dummy cube until the maps are built; the flag in the
                // parameter block gates every sample, so plain scenes are
                // untouched.
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // Clustered-lighting slots: the flag block, the light records
                // and the per-cluster light lists. Bound unconditionally; the
                // flag in the parameter block gates every read, so a
                // clustered-off frame never samples them.
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        // The material group: albedo, normal, sampler and the parameter
        // block, then the terrain splat slots — four (albedo, normal) layer
        // textures, the weights texture and the layer block. Plain materials
        // bind dummy views in the splat slots; the flag in the parameter
        // block gates every splat sample. The parameter block is the one
        // entry the vertex stage also reads (the wind flag).
        let mut material_entries = vec![
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                // The vertex stage reads `material.wind` (the flag-gated
                // vegetation sway); the fragment stage reads the rest.
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ];
        // 4..=11: the four layer albedos and normals; 12: the weights
        // texture; 13: the layer tints and uv scale.
        for binding in 4..=13 {
            material_entries.push(wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: if binding <= 12 {
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    }
                } else {
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    }
                },
                count: None,
            });
        }
        // 14..=15: the per-material override albedo and normal textures. A
        // plain material binds its `TexId` views here; the flag in the
        // parameter block gates every override sample.
        for binding in 14..=15 {
            material_entries.push(wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            });
        }
        let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("material layout"),
            entries: &material_entries,
        });

        // The per-draw velocity group: one dynamic-offset uniform slot,
        // bound in the scene pass at a 256-byte stride (the alignment every
        // backend's `min_uniform_buffer_offset_alignment` allows). Created
        // here because the scene pipeline below references it.
        // MESH visibility only where the device enabled mesh shaders: the
        // mesh pass binds this group in its MESH stage, while every other
        // adapter (Android/Adreno, any non-mesh device) would fail layout
        // creation if the stage were declared without the feature.
        let mesh_stage_enabled = device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_MESH_SHADER);
        let velocity_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("velocity layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: velocity_layout_visibility(mesh_stage_enabled),
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: Some(std::num::NonZeroU64::new(256).unwrap()),
                },
                count: None,
            }],
        });

        // The per-draw instance group: the params block plus the transform
        // array, bound at group 3 in the scene and depth-resolve passes.
        // Created here because the scene pipelines below reference it.
        let instance_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("instance layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        // The mesh-shader draw path (`render::meshpass`): built only where
        // the device runs mesh pipelines — the backend requests
        // `EXPERIMENTAL_MESH_SHADER` where the adapter answers it, and
        // `MeshPass::new` also declines on a software-rasterizer adapter
        // (lavapipe's LLVM aborted the build, CI run 49291790666) and
        // checks the adapter's mesh-output limits against the shader's
        // workgroup arrays. `None` ⇒ the scene pass stays on the raster
        // path (the degrade rule).
        let mesh_pass = meshpass::MeshPass::new(
            &gpu,
            &global_layout,
            &material_layout,
            &velocity_layout,
            &camera_buffer,
            &light_buffer,
            pipeline_cache.as_ref(),
        );
        let mesh_supported = caps.mesh_shaded();

        // ---- shadow map ---------------------------------------------------
        let shadow_texture = gpu.depth_texture(shadow_size, shadow_size, 1);
        let shadow_view = shadow_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::Less),
            ..Default::default()
        });

        // ---- render targets ------------------------------------------------
        let size = gpu.size;
        // Construction is always scale 1.0, so the internal size equals the
        // surface size here; `resize` recomputes it from the live scale.
        let internal = size;
        let scene_texture = gpu.color_texture(
            internal.width,
            internal.height,
            wgpu::TextureFormat::Rgba16Float,
            1,
        );
        let scene_view = scene_texture.create_view(&wgpu::TextureViewDescriptor::default());
        // The intermediate the composite writes when FXAA runs (at the
        // internal size); the resolve reads it and writes the full-size final
        // target.
        let fxaa_texture = gpu.color_texture(
            internal.width,
            internal.height,
            wgpu::TextureFormat::Rgba16Float,
            1,
        );
        let fxaa_view = fxaa_texture.create_view(&wgpu::TextureViewDescriptor::default());
        // Single-sample depth for the DoF pre-pass: MSAA depth can be neither
        // resolved nor sampled, so a fragment-less pass writes this directly.
        let depth_resolve_texture = gpu.depth_texture(internal.width, internal.height, 1);
        let depth_resolve_view =
            depth_resolve_texture.create_view(&wgpu::TextureViewDescriptor::default());
        // The DoF output: internal-resolution linear colour, read by the post
        // chain when DoF runs.
        let dof_texture = gpu.color_texture(
            internal.width,
            internal.height,
            wgpu::TextureFormat::Rgba16Float,
            1,
        );
        let dof_view = dof_texture.create_view(&wgpu::TextureViewDescriptor::default());
        // The SSAO output: internal-resolution `scene * occlusion`, read by the
        // post chain when SSAO runs.
        let ssao_texture = gpu.color_texture(
            internal.width,
            internal.height,
            wgpu::TextureFormat::Rgba16Float,
            1,
        );
        let ssao_view = ssao_texture.create_view(&wgpu::TextureViewDescriptor::default());
        // The SSR output: internal-resolution scene + reflections, read by the
        // post chain when SSR runs.
        let ssr_texture = gpu.color_texture(
            internal.width,
            internal.height,
            wgpu::TextureFormat::Rgba16Float,
            1,
        );
        let ssr_view = ssr_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let msaa_texture = gpu.color_texture(
            internal.width,
            internal.height,
            wgpu::TextureFormat::Rgba16Float,
            gpu.msaa_samples,
        );
        let msaa_view = msaa_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_texture = gpu.depth_texture(internal.width, internal.height, gpu.msaa_samples);
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bloom_w = (internal.width / 2).max(1);
        let bloom_h = (internal.height / 2).max(1);
        let bloom_a = gpu.color_texture(bloom_w, bloom_h, wgpu::TextureFormat::Rgba16Float, 1);
        let bloom_a_view = bloom_a.create_view(&wgpu::TextureViewDescriptor::default());
        let bloom_b = gpu.color_texture(bloom_w, bloom_h, wgpu::TextureFormat::Rgba16Float, 1);
        let bloom_b_view = bloom_b.create_view(&wgpu::TextureViewDescriptor::default());

        // ---- global bind group --------------------------------------------
        let global_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("global"),
            layout: &global_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: light_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ibl_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&dummy_cube_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&dummy_cube_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::Sampler(&cube_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: light_grid.params_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: light_grid.lights_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: light_grid.lists_buffer().as_entire_binding(),
                },
            ],
        });

        // ---- sky and post bind groups --------------------------------------
        // The sky samples no texture: its clouds are the pure-WGSL
        // `value_noise2` in sky.wgsl. (It used to declare a noise texture and
        // sampler it never read, and the renderer uploaded and bound one.)
        let sky_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let sky_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky"),
            layout: &sky_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: sky_buffer.as_entire_binding(),
            }],
        });

        let post_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let post_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post scene"),
            layout: &post_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: post_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&scene_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&bloom_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&materials[0].sampler),
                },
            ],
        });
        // The composite reads the finished bloom out of bloom_a.
        let post_bind_composite = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post composite"),
            layout: &post_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: post_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&scene_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&bloom_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&materials[0].sampler),
                },
            ],
        });
        // The FXAA resolve reads the intermediate and leaves binding 2 (the
        // post layout requires it) pointed at a bloom target it never samples.
        let fxaa_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post fxaa"),
            layout: &post_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: post_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&fxaa_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&bloom_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&materials[0].sampler),
                },
            ],
        });
        // The blur chain reads one bloom target and writes the other, so each
        // pass needs its own bind group: a texture cannot be both a colour
        // attachment and a sampled texture in the same pass.
        let post_bind_bloom_a = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post bloom a"),
            layout: &post_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: post_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&bloom_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&bloom_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&materials[0].sampler),
                },
            ],
        });
        let post_bind_bloom_b = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post bloom b"),
            layout: &post_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: post_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&bloom_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&bloom_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&materials[0].sampler),
                },
            ],
        });

        let shadow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let shadow_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow"),
            layout: &shadow_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: shadow_buffer.as_entire_binding(),
            }],
        });

        // ---- pipelines ------------------------------------------------------
        // One shader module per file, shared by both stages: the old code
        // built two modules per pipeline from the same source, duplicating
        // the compiled shaders at startup.
        // `scene.wgsl` is assembled after the shared lighting chunk
        // (`scene_lighting.wgsl`: group-0 interface + `shade_lit`), the
        // single source of truth shared with `scene_wind.wgsl` and the
        // custom-shader prelude.
        let scene_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene shaders"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(concat!(
                include_str!("shaders/scene_lighting.wgsl"),
                include_str!("shaders/scene.wgsl")
            ))),
        });
        // The scene pipeline layout, stored on the renderer so custom
        // shader pipelines (`register_custom_shader`) build against the
        // exact bind-group layouts the scene pass binds. The wind variant
        // carries no instance group (instanced draws route to the scene
        // pipeline — the two features are mutually exclusive).
        let scene_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("scene"),
                bind_group_layouts: &[
                    Some(&global_layout),
                    Some(&material_layout),
                    Some(&velocity_layout),
                    Some(&instance_layout),
                ],
                immediate_size: 0,
            });
        let scene_wind_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene wind"),
            bind_group_layouts: &[
                Some(&global_layout),
                Some(&material_layout),
                Some(&velocity_layout),
                None,
            ],
            immediate_size: 0,
        });
        // The scene pipeline is built through a closure so the wind-sway
        // variant (`scene_wind.wgsl` — identical to `scene.wgsl` except for
        // the flag-gated vertex sway) shares every layout, target, blend,
        // depth and MSAA state: off-flag draws keep the untouched scene
        // shader, so their frames stay byte-identical by construction. The
        // skinned variants pass `skinned_vertex_layout()` instead of
        // `vertex_layout()` — the only difference (the attribute locations
        // are identical; stride/offsets differ), so every other state bit
        // matches its regular counterpart by construction.
        let make_scene_pipeline = |module: &wgpu::ShaderModule,
                                   label: &'static str,
                                   layout: &wgpu::PipelineLayout,
                                   depth_write_enabled: bool,
                                   depth_compare: wgpu::CompareFunction,
                                   buffers: wgpu::VertexBufferLayout<'static>|
         -> wgpu::RenderPipeline {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(buffers)],
                },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[
                        Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba16Float,
                            blend: Some(wgpu::BlendState {
                                color: wgpu::BlendComponent {
                                    src_factor: wgpu::BlendFactor::SrcAlpha,
                                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                    operation: wgpu::BlendOperation::Add,
                                },
                                alpha: wgpu::BlendComponent {
                                    src_factor: wgpu::BlendFactor::One,
                                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                    operation: wgpu::BlendOperation::Add,
                                },
                            }),
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            // The velocity attachment: written unblended,
                            // resolved to the single-sample velocity buffer.
                            format: wgpu::TextureFormat::Rg16Float,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                    ],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: gpu.depth_format,
                    depth_write_enabled: Some(depth_write_enabled),
                    depth_compare: Some(depth_compare),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: gpu.msaa_samples,
                    mask: !0,
                    ..Default::default()
                },
                multiview_mask: None,
                cache: pipeline_cache.as_ref(),
            })
        };
        // The scene pipeline carries the instance group; the wind variant
        // does not — instanced draws route to the scene pipeline (the two
        // features are mutually exclusive; the instance branch lives in
        // `scene.wgsl`).
        let scene_pipeline = make_scene_pipeline(
            &scene_module,
            "scene",
            &scene_pipeline_layout,
            true,
            wgpu::CompareFunction::Less,
            vertex_layout(),
        );
        // The wind-sway variant: routed per draw below, only for materials
        // whose `wind` flag is on.
        // Same assembly as `scene_module`: shared lighting chunk first.
        let scene_wind_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene wind shaders"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(concat!(
                include_str!("shaders/scene_lighting.wgsl"),
                include_str!("shaders/scene_wind.wgsl")
            ))),
        });
        let scene_wind_pipeline = make_scene_pipeline(
            &scene_wind_module,
            "scene wind",
            &scene_wind_layout,
            true,
            wgpu::CompareFunction::Less,
            vertex_layout(),
        );
        // The transparent variant: the same module and state as the scene
        // pipeline, but no depth writes and a `LessEqual` compare, so the
        // back-to-front transparent phase blends over the opaque geometry
        // without any transparent draw depth-occluding another (or an
        // equal-depth coplanar overlay).
        let scene_transparent_pipeline = make_scene_pipeline(
            &scene_module,
            "scene transparent",
            &scene_pipeline_layout,
            false,
            wgpu::CompareFunction::LessEqual,
            vertex_layout(),
        );
        // The skinned variants: same modules/layouts/depth state as the
        // scene and transparent pipelines, the skin-record vertex layout.
        let scene_skinned_pipeline = make_scene_pipeline(
            &scene_module,
            "scene skinned",
            &scene_pipeline_layout,
            true,
            wgpu::CompareFunction::Less,
            skinned_vertex_layout(),
        );
        let scene_transparent_skinned_pipeline = make_scene_pipeline(
            &scene_module,
            "scene transparent skinned",
            &scene_pipeline_layout,
            false,
            wgpu::CompareFunction::LessEqual,
            skinned_vertex_layout(),
        );
        // The depth-resolve pre-pass: the scene's vertex stage with no
        // fragment stage and no colour targets, writing single-sample depth.
        // The scene's vertices are already world-space, so the pre-pass needs
        // only the camera/light globals — no material bindings. Wind draws
        // resolve their depth unswayed (the pre-pass runs the untouched
        // `scene.wgsl` vertex stage); at vegetation amplitudes the mismatch
        // is sub-pixel.
        let depth_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("depth resolve layout"),
                // The scene vertex stage reads the instance group; the
                // pre-pass binds the flag-off group (or the instanced
                // queue's) exactly as the scene pass does. The layout
                // entry sits at index 3 — wgpu maps entries to group
                // indices positionally.
                bind_group_layouts: &[
                    Some(&global_layout),
                    None,
                    Some(&velocity_layout),
                    Some(&instance_layout),
                ],
                immediate_size: 0,
            });
        // The depth pre-pass pipeline through a closure so the skinned
        // variant shares its exact state, differing only in the vertex
        // layout (see `make_scene_pipeline`).
        let make_depth_pipeline = |label: &'static str,
                                   buffers: wgpu::VertexBufferLayout<'static>|
         -> wgpu::RenderPipeline {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&depth_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &scene_module,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(buffers)],
                },
                fragment: None,
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: gpu.depth_format,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: pipeline_cache.as_ref(),
            })
        };
        let depth_pipeline = make_depth_pipeline("depth resolve", vertex_layout());
        let depth_skinned_pipeline =
            make_depth_pipeline("depth resolve skinned", skinned_vertex_layout());

        let shadow_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow shaders"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!(
                "shaders/shadow.wgsl"
            ))),
        });
        let shadow_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("shadow layout"),
                bind_group_layouts: &[
                    Some(&shadow_layout),
                    Some(&material_layout),
                    Some(&velocity_layout),
                ],
                immediate_size: 0,
            });
        // The shadow pipeline through a closure so the skinned variant
        // shares its exact state (front-face culling included), differing
        // only in the vertex layout (`shadow.wgsl` reads locations 0..3,
        // identical in both layouts). Skinned casters draw their posed
        // compute-output geometry through the variant.
        let make_shadow_pipeline = |label: &'static str,
                                    buffers: wgpu::VertexBufferLayout<'static>|
         -> wgpu::RenderPipeline {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&shadow_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shadow_module,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(buffers)],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shadow_module,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    // Front faces toward the light are culled (a standard acne
                    // strategy paired with the small constant bias in
                    // `shadow_attenuation`). The trade: a single-sided caster
                    // whose front faces point away from the light contributes
                    // nothing to the map. Two-sided casters need `None` here or
                    // a per-draw flag; the demo's banners are single-sided.
                    cull_mode: Some(wgpu::Face::Front),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: gpu.depth_format,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: pipeline_cache.as_ref(),
            })
        };
        let shadow_pipeline = make_shadow_pipeline("shadow", vertex_layout());
        let shadow_skinned_pipeline =
            make_shadow_pipeline("shadow skinned", skinned_vertex_layout());

        let sky_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sky shaders"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!(
                "shaders/sky.wgsl"
            ))),
        });
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("sky layout"),
                    bind_group_layouts: &[Some(&sky_layout)],
                    immediate_size: 0,
                }),
            ),
            vertex: wgpu::VertexState {
                module: &sky_module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &sky_module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        // The sky shares the scene pass, whose attachments now
                        // include the velocity buffer; the sky writes a zero
                        // motion vector to match the pass layout.
                        format: wgpu::TextureFormat::Rg16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: gpu.depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: gpu.msaa_samples,
                mask: !0,
                ..Default::default()
            },
            multiview_mask: None,
            cache: pipeline_cache.as_ref(),
        });

        // One shader module and one pipeline layout for all four post
        // pipelines: the same file, the same bind-group interface. The old
        // code built two modules and a fresh layout per call — eight copies
        // of the same shaders and four identical layouts.
        let post_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("post shaders"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!(
                "shaders/post.wgsl"
            ))),
        });
        let post_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post pipeline layout"),
            bind_group_layouts: &[Some(&post_layout)],
            immediate_size: 0,
        });
        // The bright and blur passes work in the HDR format; only the composite
        // writes to the swapchain.
        let hdr = wgpu::TextureFormat::Rgba16Float;
        let mk_post = |label: &'static str, entry: &'static str, target: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&post_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &post_module,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &post_module,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: pipeline_cache.as_ref(),
            })
        };
        let composite_pipeline = mk_post("composite", "fs_composite", gpu.surface_format);
        let composite_fxaa_pipeline = mk_post(
            "composite fxaa",
            "fs_composite",
            wgpu::TextureFormat::Rgba16Float,
        );
        let bright_pipeline = mk_post("bright", "fs_bright", hdr);
        let blur_pipeline = mk_post("blur", "fs_blur", hdr);
        let blur_v_pipeline = mk_post("blur_v", "fs_blur_v", hdr);
        // FXAA runs on the composited (tonemapped) image and writes the final
        // target, so unlike the bloom passes it renders in the swapchain format.
        let fxaa_pipeline = mk_post("fxaa", "fs_fxaa", gpu.surface_format);

        // The DoF pass has its own module and layout: it samples a depth
        // texture the post layout has no slot for.
        let dof_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dof shaders"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!(
                "shaders/dof.wgsl"
            ))),
        });
        let dof_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dof layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let dof_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dof pipeline layout"),
            bind_group_layouts: &[Some(&dof_layout)],
            immediate_size: 0,
        });
        let dof_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("dof"),
            layout: Some(&dof_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &dof_module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &dof_module,
                entry_point: Some("fs_dof"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: pipeline_cache.as_ref(),
        });
        let dof_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dof params"),
            size: std::mem::size_of::<DoFParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dof_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dof"),
            layout: &dof_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: dof_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&scene_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&depth_resolve_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&materials[0].sampler),
                },
            ],
        });

        // The SSAO pass has its own module and layout: it samples the depth
        // resolve and the noise tile the post layout has no slot for. The
        // camera block rides in the global group (group 1), as in the depth
        // pre-pass.
        let ssao_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ssao shaders"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!(
                "shaders/ssao.wgsl"
            ))),
        });
        let ssao_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ssao layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // The noise tile is only ever `textureLoad`ed: R32Float is
                // not filterable, and the slot does not need to be.
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let ssao_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ssao pipeline layout"),
            bind_group_layouts: &[Some(&ssao_layout), Some(&global_layout)],
            immediate_size: 0,
        });
        let ssao_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ssao"),
            layout: Some(&ssao_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &ssao_module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &ssao_module,
                entry_point: Some("fs_ssao"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: pipeline_cache.as_ref(),
        });
        let ssao_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ssao params"),
            size: std::mem::size_of::<SsaoParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // The 4x4 random-rotation tile: R32Float pairs from the fixed-seed
        // PCG32 stream, uploaded once.
        let ssao_noise_data = ssao_noise_data();
        let ssao_noise_texture = device.create_texture_with_data(
            &gpu.queue,
            &wgpu::TextureDescriptor {
                label: Some("ssao noise"),
                size: wgpu::Extent3d {
                    width: 4,
                    height: 4,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&ssao_noise_data),
        );
        let ssao_noise_view =
            ssao_noise_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let ssao_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ssao"),
            layout: &ssao_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ssao_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&scene_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&depth_resolve_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&ssao_noise_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&materials[0].sampler),
                },
            ],
        });

        // The SSR pass has its own module and layout, shaped exactly like the
        // DoF one (uniform, scene colour, depth resolve, sampler): the march
        // needs the same four slots the DoF gather does, and the camera block
        // rides in the global group (group 1), as in the depth pre-pass.
        let ssr_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ssr shaders"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!(
                "shaders/ssr.wgsl"
            ))),
        });
        let ssr_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ssr layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let ssr_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ssr pipeline layout"),
            bind_group_layouts: &[Some(&ssr_layout), Some(&global_layout)],
            immediate_size: 0,
        });
        let ssr_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ssr"),
            layout: Some(&ssr_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &ssr_module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &ssr_module,
                entry_point: Some("fs_ssr"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: pipeline_cache.as_ref(),
        });
        let ssr_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ssr params"),
            size: std::mem::size_of::<SsrParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ssr_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ssr"),
            layout: &ssr_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ssr_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&scene_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&depth_resolve_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&materials[0].sampler),
                },
            ],
        });

        // ---- TAA + velocity resources ------------------------------------
        // The velocity buffer: screen-space motion vectors, written by the
        // scene pass's MSAA attachment and resolved here (single sample,
        // sampleable by the TAA resolve and copyable for the tests).
        let velocity_texture = gpu.color_texture(
            internal.width,
            internal.height,
            wgpu::TextureFormat::Rg16Float,
            1,
        );
        let velocity_view = velocity_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let msaa_velocity_texture = gpu.color_texture(
            internal.width,
            internal.height,
            wgpu::TextureFormat::Rg16Float,
            gpu.msaa_samples,
        );
        let msaa_velocity_view =
            msaa_velocity_texture.create_view(&wgpu::TextureViewDescriptor::default());
        // The TAA output the bloom/composite read, and the history
        // ping-pong the resolve alternates between.
        let taa_texture = gpu.color_texture(
            internal.width,
            internal.height,
            wgpu::TextureFormat::Rgba16Float,
            1,
        );
        let taa_view = taa_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let taa_history = [
            gpu.color_texture(
                internal.width,
                internal.height,
                wgpu::TextureFormat::Rgba16Float,
                1,
            ),
            gpu.color_texture(
                internal.width,
                internal.height,
                wgpu::TextureFormat::Rgba16Float,
                1,
            ),
        ];
        let taa_history_views = [
            taa_history[0].create_view(&wgpu::TextureViewDescriptor::default()),
            taa_history[1].create_view(&wgpu::TextureViewDescriptor::default()),
        ];
        // The per-draw velocity uniforms: one 256-byte slot per draw, bound
        // through a dynamic offset (the layout is created above, beside the
        // scene pipeline that references it).
        let velocity_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("velocity"),
            size: VELOCITY_STRIDE * (VELOCITY_MAX_DRAWS + SHADOW_MAX_DRAWS) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let velocity_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("velocity"),
            layout: &velocity_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                // A dynamic-offset uniform binds a `min_binding_size` window,
                // not the whole buffer (the whole 512 KiB would exceed the
                // `max_uniform_buffer_binding_size` limit). The per-draw
                // offset is supplied at `set_bind_group`.
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &velocity_buffer,
                    offset: 0,
                    size: Some(std::num::NonZeroU64::new(256).unwrap()),
                }),
            }],
        });
        let velocity_scratch = vec![
            DrawParams {
                velocity: [0.0; 4],
                model: [0.0; 16],
                model_on: [0.0; 4],
                _pad: [0.0; 40]
            };
            VELOCITY_MAX_DRAWS + SHADOW_MAX_DRAWS
        ];
        // The flag-off instance group: `enabled = 0` and one identity row.
        // Every non-instanced scene/depth draw binds it; the shader's gated
        // branch never reads the matrices while the flag is off, so those
        // frames stay byte-identical to the pre-seam path. The one-row
        // buffer keeps the bind group valid for every draw.
        let instance_params_off = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instance params (off)"),
            size: std::mem::size_of::<InstanceParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        _queue.write_buffer(
            &instance_params_off,
            0,
            bytemuck::bytes_of(&InstanceParams {
                enabled: 0.0,
                count: 0,
                _pad0: 0,
                _pad1: 0,
            }),
        );
        let instance_matrices_dummy = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instance matrices (dummy)"),
            size: std::mem::size_of::<Mat4>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        _queue.write_buffer(
            &instance_matrices_dummy,
            0,
            bytemuck::bytes_of(&Mat4::IDENTITY.m),
        );
        let instance_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("instance (off)"),
            layout: &instance_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: instance_params_off.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: instance_matrices_dummy.as_entire_binding(),
                },
            ],
        });
        // The mesh path's flag-off instance group: the same two buffers
        // against the mesh pipeline's MESH-visibility layout. `None` when
        // the mesh path was not built.
        let mesh_instance_bind_group = mesh_pass.as_ref().map(|mp| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mesh instance (off)"),
                layout: &mp.instance_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: instance_params_off.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: instance_matrices_dummy.as_entire_binding(),
                    },
                ],
            })
        });
        // The TAA group: params, the flip-chain input, the velocity buffer,
        // the history the pass reads, and the sampler. One group per phase.
        let taa_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("taa layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let taa_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("taa params"),
            size: std::mem::size_of::<TaaParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let taa_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("taa shaders"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!(
                "shaders/taa.wgsl"
            ))),
        });
        let taa_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("taa"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("taa layout"),
                    bind_group_layouts: &[Some(&taa_layout)],
                    immediate_size: 0,
                }),
            ),
            vertex: wgpu::VertexState {
                module: &taa_module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &taa_module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: pipeline_cache.as_ref(),
        });

        let mut renderer = Renderer {
            gpu,
            scene_pipeline,
            scene_wind_pipeline,
            scene_transparent_pipeline,
            scene_skinned_pipeline,
            scene_transparent_skinned_pipeline,
            scene_pipeline_layout,
            custom_shaders: Vec::new(),
            shadow_pipeline,
            shadow_skinned_pipeline,
            sky_pipeline,
            composite_pipeline,
            composite_fxaa_pipeline,
            bright_pipeline,
            blur_pipeline,
            blur_v_pipeline,
            global_layout,
            material_layout,
            camera_buffer,
            light_buffer,
            sky_buffer,
            post_buffer,
            shadow_buffer,
            global_bind_group,
            sky_bind_group,
            post_bind_group,
            post_bind_composite,
            post_bind_bloom_a,
            post_bind_bloom_b,
            shadow_bind_group,
            materials,
            meshes: Vec::new(),
            shadow_texture,
            shadow_view,
            shadow_sampler,
            scene_texture,
            scene_view,
            msaa_texture,
            msaa_view,
            bloom_a,
            bloom_a_view,
            bloom_b,
            bloom_b_view,
            fxaa_texture,
            fxaa_view,
            fxaa_pipeline,
            fxaa_bind_group,
            depth_resolve_texture,
            depth_resolve_view,
            depth_pipeline,
            depth_skinned_pipeline,
            dof_texture,
            dof_view,
            dof_pipeline,
            dof_layout,
            dof_buffer,
            dof_bind_group,
            post_dof_state: false,
            ssao_texture,
            ssao_view,
            ssao_pipeline,
            ssao_layout,
            ssao_buffer,
            ssao_bind_group,
            ssao_noise_view,
            post_ssao_state: false,
            ssr_texture,
            ssr_view,
            ssr_pipeline,
            ssr_layout,
            ssr_buffer,
            ssr_bind_group,
            post_ssr_state: false,
            taa_layout,
            velocity_texture,
            velocity_view,
            msaa_velocity_texture,
            msaa_velocity_view,
            velocity_buffer,
            velocity_bind_group,
            velocity_scratch,
            instance_layout,
            instance_bind_group,
            instances: Vec::new(),
            instanced_queue: Vec::new(),
            instance_upload_count: 0,
            prev_draws: Vec::new(),
            last_vp: None,
            last_time: 0.0,
            cull,
            cull_enabled: false,
            cull_supported,
            cull_occlusion_enabled: false,
            occlusion_supported,
            culled_by_occlusion: 0,
            cull_compaction_enabled: false,
            compaction_supported,
            cull_scratch: Vec::new(),
            light_grid,
            clustered_lighting_enabled: false,
            rt: rt::RtStructures::default(),
            rt_report: rt::RtReport::default(),
            gpu_rt,
            gpu_rt_report: gpu_rt::GpuRtReport::default(),
            rt_enabled: false,
            rt_supported,
            mesh_enabled: false,
            mesh_supported,
            mesh_pass,
            mesh_report: meshpass::MeshReport::default(),
            mesh_data_groups: Vec::new(),
            mesh_instance_bind_group,
            mesh_table_scratch: Vec::new(),
            taa_enabled: false,
            taa_jitter: 1.0,
            taa_frame: 0,
            taa_texture,
            taa_view,
            taa_history,
            taa_history_views,
            taa_phase: 0,
            taa_pipeline,
            taa_buffer,
            taa_bind_groups: Vec::new(),
            post_taa_state: false,
            depth_view,
            font_view,
            font_sampler,
            size,
            internal_size: internal,
            resolution_scale: 1.0,
            dynamic_resolution: false,
            dynamic_res: DynamicRes::default(),
            quality: QualityPreset::default(),
            shadow_size,
            shadows_enabled: true,
            offscreen: None,
            offscreen_view_cached: None,
            post_layout,
            passes: Vec::new(),
            pass_frame: 0,
            pass_scratch: Vec::new(),
            pipeline_cache,
            exposure: 1.1,
            bloom_threshold: 0.85,
            bloom_intensity: 0.35,
            bloom_iterations: 1,
            tonemap_mode: 0,
            fxaa_enabled: false,
            dof_enabled: false,
            dof_focus: 600.0,
            dof_aperture: 0.8,
            ssao_enabled: false,
            ssao_radius: 16.0,
            ssao_intensity: 1.0,
            ssr_enabled: false,
            ssr_steps: 32,
            ssr_intensity: 1.0,
            vignette: 0.35,
            desaturate: 0.0,
            sky_settings: SkySettings::default(),
            ibl_enabled: false,
            ibl_intensity: 1.0,
            ibl: None,
            ibl_buffer,
            dummy_cube_view,
            cube_sampler,
        };

        // Material bind groups need the layouts, so they are built last.
        for i in 0..renderer.materials.len() {
            let bind_group = renderer.material_bind_group(&renderer.materials[i]);
            renderer.materials[i].bind_group = Some(bind_group);
        }

        // Every post bind group — including the two TAA phase groups — is
        // rebuilt once here, so they all exist before the first frame.
        renderer.rebuild_post_bind_group();

        // The occlusion entry samples the depth resolve: install the real
        // view (the pass was built against a 1×1 dummy at construction).
        renderer
            .cull
            .set_occlusion_source(&renderer.depth_resolve_view);

        renderer
    }

    /// Source slot -> compacted position (`u32::MAX` = culled or past the
    /// cap): the per-draw state lookup stays keyed by the source slot, while
    /// the indirect draw addresses the compacted record by position.
    fn cull_slot_map(compacted_list: Option<&(u32, Vec<u32>)>, draw_len: usize) -> Vec<u32> {
        let mut map = vec![u32::MAX; draw_len.min(MAX_CULL_DRAWS)];
        if let Some((_, slots)) = compacted_list {
            for (k, &slot) in slots.iter().enumerate() {
                if (slot as usize) < map.len() {
                    map[slot as usize] = k as u32;
                }
            }
        }
        map
    }

    /// Register a mesh and return its index.
    pub fn add_mesh(&mut self, mesh: GpuMesh) -> u32 {
        self.meshes.push(mesh);
        let id = (self.meshes.len() - 1) as u32;
        // The mesh path's per-mesh data group (the mesh stage's vertex/index
        // storage bindings): built where the path exists, `None` otherwise.
        // The buffers are fixed for the mesh's lifetime (dynamic meshes
        // rewrite contents, not handles), so the group is built once.
        let group = self.mesh_pass.as_ref().map(|mp| {
            let m = &self.meshes[id as usize];
            self.gpu
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mesh draw data"),
                    layout: &mp.mesh_data_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: m.vertex_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: m.index_buffer.as_entire_binding(),
                        },
                    ],
                })
        });
        self.mesh_data_groups.push(group);
        id
    }

    /// Whether the mesh at `mesh_id` is a skinned mesh (its vertex buffer
    /// is a [`GpuSkin`] compute output). Out-of-range ids are not skinned:
    /// frame routing asks per draw and degrades to the ordinary paths.
    fn mesh_is_skinned(&self, mesh_id: u32) -> bool {
        self.meshes.get(mesh_id as usize).is_some_and(|m| m.skinned)
    }

    /// Register a GPU-skinned mesh and return its index (a normal
    /// `Draw.mesh`): the vertex buffer is `skin`'s compute output
    /// ([`GpuSkin::vertex_buffer`], cloned — build the mesh after the
    /// skin's vertex/weights/bones uploads), the index buffer is created
    /// from `indices` (u32), and `bounds` is the caller-supplied AABB of
    /// the posed geometry (the shadow fit and cull scratch read it; the
    /// CPU mirror stays empty because the geometry never leaves the GPU).
    ///
    /// Run the skin (`skin.skin()`) before the frame that draws the mesh;
    /// re-posing is `set_bones` + `skin()` again — the buffer handle never
    /// changes, so no re-registration is needed. Empty `indices` register
    /// a mesh with `index_count` 0: draws against it issue nothing.
    ///
    /// Skinned meshes are skipped by the mesh-shader path (no mesh-data
    /// group is built, exactly like a device without the feature), are
    /// ignored by the ray-tracing path (empty CPU mirror ⇒ no BLAS), and
    /// are unsupported in the instanced queue (documented). See the module
    /// doc for the full routing and degradations.
    pub fn add_skinned_mesh(&mut self, indices: &[u32], skin: &GpuSkin, bounds: Aabb) -> u32 {
        let device = self.gpu.device.clone();
        let queue = self.gpu.queue.clone();
        let index_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("skinned mesh indices"),
            // STORAGE rides along for parity with `GpuMesh::new` (the mesh
            // path never binds a skinned mesh's buffers, but the usage is
            // harmless); `.max(4)` keeps an empty slice's buffer valid.
            size: ((indices.len() * 4) as u64).max(4),
            usage: wgpu::BufferUsages::INDEX
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !indices.is_empty() {
            queue.write_buffer(&index_buffer, 0, bytemuck::cast_slice(indices));
        }
        self.meshes.push(GpuMesh {
            vertex_buffer: skin.vertex_buffer().clone(),
            index_buffer,
            index_count: indices.len() as u32,
            bounds,
            cpu_positions: Vec::new(),
            cpu_indices: Vec::new(),
            skinned: true,
        });
        let id = (self.meshes.len() - 1) as u32;
        // No mesh-data group: the mesh-shader path skips skinned meshes
        // (its `None` entry degrades that draw to the raster skinned
        // pipeline, exactly like an unsupported device). The slot keeps
        // `mesh_data_groups` parallel to `meshes`.
        self.mesh_data_groups.push(None);
        id
    }

    /// Register a GPU-generated mesh and return its index (a normal
    /// `Draw.mesh`): the vertex buffer is the caller's own
    /// `VERTEX`-usage buffer in [`vertex_layout`] layout (60 B
    /// `Vertex` records — e.g. a [`GpuSim`](crate::render::particles::GpuSim)
    /// quad buffer cloned from
    /// [`GpuSim::quad_buffer`](crate::render::particles::GpuSim::quad_buffer)),
    /// the index buffer is created from `indices` (u32), and `bounds`
    /// is the caller-supplied AABB of the live geometry (the shadow
    /// fit and the cull scratch read it; the CPU mirror stays empty
    /// because the geometry never leaves the GPU).
    ///
    /// The buffer's *content* may be rewritten between frames (the
    /// particle sim's `expand_quads` does exactly that): the handle
    /// never changes, so the next frame picks the rewrite up with no
    /// renderer call and no re-registration. The buffer must carry
    /// `VERTEX` usage and match `vertex_layout()` — feeding a
    /// differently-packed record (the 64-byte skin record, say) reads
    /// garbage through the ordinary pipelines; use
    /// [`Self::add_skinned_mesh`] for those. Empty `indices` register
    /// a mesh with `index_count` 0: draws against it issue nothing.
    ///
    /// `bounds` must cover the live vertices: with culling on
    /// (`cull_enabled`), a too-small or far-away bounds culls the
    /// whole draw even though the vertices are on screen, and the
    /// shadow fit sizes its frustum from the same box (only for draws
    /// the app lists in `shadow_draws` — the quads are world-space and
    /// normally drawn with `Mat4::IDENTITY` identity model, outside
    /// `shadow_draws` unless the app wants them casting).
    ///
    /// Routing is the ordinary non-skinned one: the scene,
    /// transparent, depth-prepass and shadow pipelines draw it like a
    /// CPU-uploaded mesh (blending and alpha behaviour come from the
    /// draw's material — the vertex colour multiplies albedo incl.
    /// alpha in `scene.wgsl`); no mesh-data group is built, so the
    /// mesh-shader path falls back to raster for these draws exactly
    /// like a device without the feature; the ray-tracing path skips
    /// it (empty CPU mirror ⇒ no BLAS).
    pub fn add_gpu_mesh(
        &mut self,
        vertex_buffer: &wgpu::Buffer,
        indices: &[u32],
        bounds: Aabb,
    ) -> u32 {
        let device = self.gpu.device.clone();
        let queue = self.gpu.queue.clone();
        let index_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu mesh indices"),
            // STORAGE rides along for parity with `GpuMesh::new` (the mesh
            // path never binds a GPU-generated mesh's buffers — no
            // mesh-data group is built — but the usage is harmless);
            // `.max(4)` keeps an empty slice's buffer valid.
            size: ((indices.len() * 4) as u64).max(4),
            usage: wgpu::BufferUsages::INDEX
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !indices.is_empty() {
            queue.write_buffer(&index_buffer, 0, bytemuck::cast_slice(indices));
        }
        self.meshes.push(GpuMesh {
            vertex_buffer: vertex_buffer.clone(),
            index_buffer,
            index_count: indices.len() as u32,
            bounds,
            cpu_positions: Vec::new(),
            cpu_indices: Vec::new(),
            skinned: false,
        });
        let id = (self.meshes.len() - 1) as u32;
        // No mesh-data group: the mesh-shader path skips GPU-generated
        // meshes (its `None` entry degrades that draw to the raster
        // scene pipeline, exactly like an unsupported device). The slot
        // keeps `mesh_data_groups` parallel to `meshes`.
        self.mesh_data_groups.push(None);
        id
    }

    /// Upload N instance transforms once and return their handle. The
    /// transforms are column-major [`Mat4`]s (64 bytes each — the WGSL
    /// `mat4x4<f32>` layout, translation in column 3); the buffer is written
    /// here and never touched again — renders fetch their transform per
    /// vertex through `@builtin(instance_index)`. An empty slice is a valid
    /// handle with `count = 0`; the renderer never issues a 0-count draw.
    /// Handles are never invalidated (there is no removal API).
    pub fn add_instance_transforms(&mut self, transforms: &[Mat4]) -> u32 {
        let device = self.gpu.device.clone();
        let queue = self.gpu.queue.clone();
        let count = transforms.len() as u32;
        let params = InstanceParams {
            enabled: 1.0,
            count,
            _pad0: 0,
            _pad1: 0,
        };
        let params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instance params"),
            size: std::mem::size_of::<InstanceParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&params_buffer, 0, bytemuck::bytes_of(&params));
        // `max(count, 1)` rows: a 0-count handle still binds a valid array
        // (the renderer skips its draws), so no bind group ever binds a
        // zero-size storage buffer.
        let rows = count.max(1) as usize;
        let matrices_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instance matrices"),
            size: (rows * std::mem::size_of::<Mat4>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !transforms.is_empty() {
            let mut data = Vec::with_capacity(transforms.len() * 16);
            for t in transforms {
                data.extend_from_slice(&t.m);
            }
            queue.write_buffer(&matrices_buffer, 0, bytemuck::cast_slice(&data));
        }
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("instance"),
            layout: &self.instance_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: matrices_buffer.as_entire_binding(),
                },
            ],
        });
        // The mesh path's variant: the same two buffers against the mesh
        // pipeline's MESH-visibility instance layout. `None` when the path
        // was not built.
        let mesh_bind_group = self.mesh_pass.as_ref().map(|mp| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mesh instance"),
                layout: &mp.instance_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: matrices_buffer.as_entire_binding(),
                    },
                ],
            })
        });
        self.instances.push(InstanceGpu {
            bind_group,
            mesh_bind_group,
            count,
        });
        self.instance_upload_count += 1;
        (self.instances.len() - 1) as u32
    }

    /// Queue one instanced draw for the next rendered frame: a `mesh` and
    /// `material` index plus the handle from
    /// [`add_instance_transforms`](Self::add_instance_transforms). The draw
    /// is issued after `SceneView::draws` in the scene and depth-resolve
    /// passes, and the queue clears every frame. A 0-count handle (or an
    /// out-of-range mesh, material or handle) is skipped — the renderer
    /// never issues it. Ordinary instanced draws use the scene pipeline:
    /// instancing and wind sway are mutually exclusive for standard
    /// materials, and the instance branch lives in `scene.wgsl`. An entry
    /// whose material carries a valid [`Material::custom_shader`] handle
    /// instead draws through that shader's pipeline with this entry's
    /// instance group bound at group 3 — the `vs_main` must pass its
    /// `@builtin(instance_index)` to `std_vertex` (or `std_vertex_wind`
    /// for instance-transform-then-sway) so the instance matrix applies;
    /// a transparent custom material uses the transparent variant (depth
    /// writes off) but stays unsorted in the instanced phase, while an
    /// ordinary transparent instanced material keeps the legacy scene
    /// pipeline (depth writes on). A non-wind opaque custom entry rides the
    /// mesh path through the shader's mesh variant when it is armed and
    /// fits the adapter's task-grid limit (`instanced_routed`); a
    /// wind-flagged or transparent custom entry stays raster
    /// (`instanced_fallback` when armed). An unknown handle degrades to
    /// the scene pipeline. Instanced draws are not frustum-culled (the
    /// cull pass tests the view's own draws) and contribute no
    /// per-instance velocity (their velocity slot is zeroed).
    pub fn queue_instanced_draw(&mut self, mesh: u32, material: u32, instances: u32) {
        self.instanced_queue.push((mesh, material, instances));
    }

    /// The handle's contract: `(count, buffer bytes)` — `count` transforms
    /// of 64 bytes each (a 0-count handle still reports the one-row dummy
    /// buffer). `None` for an out-of-range handle.
    pub fn instance_info(&self, handle: u32) -> Option<(u32, u64)> {
        self.instances
            .get(handle as usize)
            .map(|i| (i.count, i.count.max(1) as u64 * 64))
    }

    /// Total instance-transform uploads since construction. The buffers are
    /// uploaded once by [`add_instance_transforms`](Self::add_instance_transforms)
    /// and never re-uploaded; the counter is the lifecycle test's seam.
    pub fn instance_upload_count(&self) -> u64 {
        self.instance_upload_count
    }

    /// Register or update a material and return its index.
    pub fn add_material(&mut self, def: Material) -> u32 {
        // Reuse the slot for this texture when one exists. Splatted slots
        // are excluded: a plain def must never hijack (and silently
        // disable) a registered splat material.
        // Override defs are excluded too: the hookup is ignored here (the
        // flag stays off) — it is registered through `add_material_override`.
        if let Some(idx) = self.materials.iter().position(|m| {
            m.def.splat.is_none()
                && m.def.overrides.is_none()
                && def.overrides.is_none()
                && m.def.custom_shader == def.custom_shader
                && m.def.albedo == def.albedo
                && m.def.tint == def.tint
        }) {
            self.update_material(idx as u32, def);
            return idx as u32;
        }
        let device = &self.gpu.device;
        let params = MaterialUniform::from_material(&def, 0.0, 0.0);
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("material params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let splat_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("empty splat params"),
            contents: bytemuck::bytes_of(&SplatUniform::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let source = self.materials[def.albedo.index()].clone_views();
        self.materials.push(MaterialGpu {
            albedo_view: source.albedo,
            normal_view: source.normal,
            sampler: source.sampler,
            params: params_buffer,
            bind_group: None,
            def,
            splat_view: None,
            splat_params,
            splat_albedo_overrides: core::array::from_fn(|_| None),
            splat_normal_overrides: core::array::from_fn(|_| None),
            override_albedo_view: None,
            override_normal_view: None,
        });
        let idx = (self.materials.len() - 1) as u32;
        let bind_group = self.material_bind_group(&self.materials[idx as usize]);
        self.materials[idx as usize].bind_group = Some(bind_group);
        idx
    }

    /// Push new scalar parameters for an existing material slot.
    pub fn update_material(&mut self, index: u32, def: Material) {
        let Some(m) = self.materials.get_mut(index as usize) else {
            return;
        };
        // The override flag follows the def only while the slot really
        // carries uploaded views; a plain def on an override slot keeps
        // the slot's uploaded textures sampled (the flag stays on).
        let override_flag = if def.overrides.is_some()
            && (m.override_albedo_view.is_some() || m.override_normal_view.is_some())
        {
            1.0
        } else {
            0.0
        };
        let params = MaterialUniform::from_material(
            &def,
            if def.splat.is_some() { 1.0 } else { 0.0 },
            override_flag,
        );
        self.gpu
            .queue
            .write_buffer(&m.params, 0, bytemuck::bytes_of(&params));
        m.def = def;
    }

    /// Register a terrain splat material: uploads `splat_rgba` — the
    /// grid×grid RGBA8 weights from [`crate::terrain::Heightfield::splat_rgba`]
    /// through the standard texture path — and builds the bind group around
    /// `def.splat`'s four layers. A def without a splat hookup degrades to
    /// [`Self::add_material`].
    pub fn add_splat_material(&mut self, def: Material, splat_rgba: &[u8], splat_size: u32) -> u32 {
        self.add_splat_material_layers(def, splat_rgba, splat_size, SplatLayerTextures::default())
    }

    /// Register a terrain splat material whose layers sample uploaded file
    /// textures: every `Some` entry of `layers` replaces that layer's
    /// [`TexId`] albedo/normal slot with the uploaded RGBA8 bytes — the
    /// per-layer override seam, the splat analogue of
    /// [`Self::add_material_override`]. The tints in `def.splat` still
    /// multiply the layer albedo, so a file-texture registration normally
    /// pairs with neutral tints. The default — every entry `None` —
    /// registers exactly the procedural splat material, byte-identically.
    pub fn add_splat_material_layers(
        &mut self,
        def: Material,
        splat_rgba: &[u8],
        splat_size: u32,
        layers: SplatLayerTextures,
    ) -> u32 {
        let Some(spec) = def.splat else {
            return self.add_material(def);
        };
        let device = &self.gpu.device;
        let (_, _, weights_view) =
            self.gpu
                .upload_texture(splat_size, splat_size, splat_rgba, "terrain splat");
        let mut splat_albedo_overrides: [Option<wgpu::TextureView>; 4] =
            core::array::from_fn(|_| None);
        let mut splat_normal_overrides: [Option<wgpu::TextureView>; 4] =
            core::array::from_fn(|_| None);
        for i in 0..4 {
            if let Some((rgba, w, h)) = layers.albedo[i] {
                let (_, _, view) =
                    self.gpu
                        .upload_texture(w, h, rgba, &format!("splat layer {i} albedo"));
                splat_albedo_overrides[i] = Some(view);
            }
            if let Some((rgba, w, h)) = layers.normal[i] {
                let (_, _, view) =
                    self.gpu
                        .upload_texture(w, h, rgba, &format!("splat layer {i} normal"));
                splat_normal_overrides[i] = Some(view);
            }
        }
        // A splat material never carries an override hookup: the splat
        // path owns the albedo/normal slots, so the override flag stays
        // off even if the def set one.
        let params = MaterialUniform::from_material(&def, 1.0, 0.0);
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("material params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let splat_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("splat params"),
            contents: bytemuck::bytes_of(&SplatUniform {
                tints: spec.tints,
                uv_scale: spec.uv_scale,
                _pad: [0.0; 3],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let source = self.materials[def.albedo.index()].clone_views();
        self.materials.push(MaterialGpu {
            albedo_view: source.albedo,
            normal_view: source.normal,
            sampler: source.sampler,
            params: params_buffer,
            bind_group: None,
            def,
            splat_view: Some(weights_view),
            splat_params,
            splat_albedo_overrides,
            splat_normal_overrides,
            override_albedo_view: None,
            override_normal_view: None,
        });
        let idx = (self.materials.len() - 1) as u32;
        let bind_group = self.material_bind_group(&self.materials[idx as usize]);
        self.materials[idx as usize].bind_group = Some(bind_group);
        idx
    }

    /// Register a material whose texture slots are replaced by uploaded
    /// bytes — the per-material override seam. `albedo` and `normal` are
    /// `(rgba, width, height)` of decoded RGBA8 texels; `None` keeps the
    /// def's [`TexId`] slot for that texture. A def without an override
    /// hookup degrades to [`Self::add_material`].
    pub fn add_material_override(
        &mut self,
        def: Material,
        albedo: Option<(&[u8], u32, u32)>,
        normal: Option<(&[u8], u32, u32)>,
    ) -> u32 {
        if def.overrides.is_none() {
            return self.add_material(def);
        }
        let device = &self.gpu.device;
        let override_albedo_view = albedo.map(|(rgba, w, h)| {
            let (_, _, view) = self
                .gpu
                .upload_texture(w, h, rgba, "material override albedo");
            view
        });
        let override_normal_view = normal.map(|(rgba, w, h)| {
            let (_, _, view) = self
                .gpu
                .upload_texture(w, h, rgba, "material override normal");
            view
        });
        // A hookup that uploaded nothing renders its `TexId` slots.
        let flag = if override_albedo_view.is_some() || override_normal_view.is_some() {
            1.0
        } else {
            0.0
        };
        let params = MaterialUniform::from_material(&def, 0.0, flag);
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("material params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let splat_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("empty splat params"),
            contents: bytemuck::bytes_of(&SplatUniform::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let source = self.materials[def.albedo.index()].clone_views();
        self.materials.push(MaterialGpu {
            albedo_view: source.albedo,
            normal_view: source.normal,
            sampler: source.sampler,
            params: params_buffer,
            bind_group: None,
            def,
            splat_view: None,
            splat_params,
            splat_albedo_overrides: core::array::from_fn(|_| None),
            splat_normal_overrides: core::array::from_fn(|_| None),
            override_albedo_view,
            override_normal_view,
        });
        let idx = (self.materials.len() - 1) as u32;
        let bind_group = self.material_bind_group(&self.materials[idx as usize]);
        self.materials[idx as usize].bind_group = Some(bind_group);
        idx
    }

    /// Register a [`MaterialDef`] — the RON library's runtime bridge: maps
    /// the def to a [`Material`] ([`MaterialDef::to_material`]) and
    /// resolves its `texture`/`normal_texture` names against `assets`
    /// (the first slot registered under each name, via
    /// [`AssetServer::find`]). A def with no texture overrides registers
    /// through [`Self::add_material`]; a def with overrides uploads the
    /// resolved pixels through [`Self::add_material_override`].
    ///
    /// # Errors
    ///
    /// Returns a message naming the material def and the texture when a
    /// named texture is not registered in `assets`, or its pixels cannot
    /// be produced (e.g. a PNG that has gone missing). Nothing is
    /// registered on the error path.
    pub fn add_material_def(
        &mut self,
        def: &MaterialDef,
        assets: &mut AssetServer,
    ) -> Result<u32, String> {
        let material = def.to_material();
        if def.texture.is_none() && def.normal_texture.is_none() {
            return Ok(self.add_material(material));
        }
        // Resolve the names first: a missing name errors before any pixel
        // fetch or registration.
        let albedo_handle = match &def.texture {
            Some(name) => Some(assets.find(name).ok_or_else(|| {
                format!(
                    "material '{}': albedo texture '{name}' is not registered in the asset server",
                    def.name
                )
            })?),
            None => None,
        };
        let normal_handle = match &def.normal_texture {
            Some(name) => Some(assets.find(name).ok_or_else(|| {
                format!(
                    "material '{}': normal texture '{name}' is not registered in the asset server",
                    def.name
                )
            })?),
            None => None,
        };
        // Copy the pixels out: `texture()` takes `&mut` (lazy generation),
        // so two slots cannot hold live borrows at once. Registration-time
        // copy only — the uploaded GPU texture owns its bytes after this.
        let fetch = |assets: &mut AssetServer, handle: Option<TextureHandle>| {
            handle.and_then(|h| {
                assets
                    .texture(h)
                    .map(|d| (d.rgba.clone(), d.width, d.height))
            })
        };
        let albedo_pixels = fetch(assets, albedo_handle);
        let normal_pixels = fetch(assets, normal_handle);
        if def.texture.is_some() && albedo_pixels.is_none() {
            return Err(format!(
                "material '{}': albedo texture '{}' has no pixels",
                def.name,
                def.texture.as_deref().unwrap_or_default()
            ));
        }
        if def.normal_texture.is_some() && normal_pixels.is_none() {
            return Err(format!(
                "material '{}': normal texture '{}' has no pixels",
                def.name,
                def.normal_texture.as_deref().unwrap_or_default()
            ));
        }
        Ok(self.add_material_override(
            material,
            albedo_pixels
                .as_ref()
                .map(|(rgba, w, h)| (rgba.as_slice(), *w, *h)),
            normal_pixels
                .as_ref()
                .map(|(rgba, w, h)| (rgba.as_slice(), *w, *h)),
        ))
    }

    /// Register a custom shader (plan §A2, §A2-blend): build the pipelines
    /// for `wgsl` — the full source, conventionally
    /// `format!("{PRELUDE}\n{body}")` with
    /// [`crate::render::custom_shader::PRELUDE`] — with the scene
    /// pipeline's layout, vertex buffers, colour targets (colour +
    /// velocity), depth state and MSAA, and store them under `name`. Two
    /// raster variants are built from the same module: the opaque-phase
    /// pipeline and a transparent one (depth writes off, `LessEqual`
    /// compare, mirroring `scene_transparent_pipeline`'s state exactly —
    /// same targets/blend/vertex layout/layout/MSAA/pipeline cache). Where
    /// the mesh-shader path was built ([`Self::mesh_pass`] is `Some`), a
    /// third pipeline joins them: the engine's task/mesh stages with this
    /// module's `fs_main` as the fragment stage
    /// ([`meshpass::MeshPass::build_custom_pipeline`]), so opaque custom
    /// draws can ride the mesh path; it is `None` where the adapter lacks
    /// the path. Returns the registration index a material selects through
    /// [`Material::custom_shader`].
    ///
    /// Semantics are replace-by-name: registering an already-registered
    /// name swaps all three in place and returns the same index;
    /// a new name appends. Validation runs under wgpu error scopes around
    /// both shader-module and pipeline creation (all raster/mesh variants
    /// under one
    /// scope), so invalid WGSL, a missing `vs_main`/`fs_main` entry point,
    /// or a layout mismatch in either variant returns
    /// `Err("custom shader '<name>': <validation error>")` instead of the
    /// uncaptured-error panic — and registers nothing: an existing
    /// same-name pair is left untouched and the renderer stays usable for
    /// the next frame.
    ///
    /// # Errors
    ///
    /// See above: the error message names the shader.
    pub fn register_custom_shader(&mut self, name: &str, wgsl: &str) -> Result<u32, String> {
        let device = &self.gpu.device;
        let module_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("custom shader '{name}'")),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(wgsl)),
        });
        if let Some(err) = pollster::block_on(module_scope.pop()) {
            return Err(format!("custom shader '{name}': {err}"));
        }
        // Both raster variants share every state bit except depth — the same
        // factoring as `make_scene_pipeline` in `Renderer::new`, so the
        // transparent variant mirrors `scene_transparent_pipeline` by
        // construction. All three variants are created under one error scope
        // below: a validation error in any of them registers nothing.
        let make_pipeline = |variant: &str,
                             depth_write_enabled: bool,
                             depth_compare: wgpu::CompareFunction|
         -> wgpu::RenderPipeline {
            let label = format!("custom shader '{name}' {variant}");
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(&label),
                layout: Some(&self.scene_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(vertex_layout())],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[
                        Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba16Float,
                            blend: Some(wgpu::BlendState {
                                color: wgpu::BlendComponent {
                                    src_factor: wgpu::BlendFactor::SrcAlpha,
                                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                    operation: wgpu::BlendOperation::Add,
                                },
                                alpha: wgpu::BlendComponent {
                                    src_factor: wgpu::BlendFactor::One,
                                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                    operation: wgpu::BlendOperation::Add,
                                },
                            }),
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rg16Float,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                    ],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: self.gpu.depth_format,
                    depth_write_enabled: Some(depth_write_enabled),
                    depth_compare: Some(depth_compare),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: self.gpu.msaa_samples,
                    mask: !0,
                    ..Default::default()
                },
                multiview_mask: None,
                cache: self.pipeline_cache.as_ref(),
            })
        };
        let pipeline_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = make_pipeline("opaque", true, wgpu::CompareFunction::Less);
        let pipeline_transparent =
            make_pipeline("transparent", false, wgpu::CompareFunction::LessEqual);
        // The mesh variant: the engine's task/mesh stages with this module's
        // fragment stage, built on the mesh path's own layout. `None` where
        // the adapter lacks the path — the opaque custom draws then stay on
        // the raster pipeline (same pixels).
        let pipeline_mesh = self
            .mesh_pass
            .as_ref()
            .map(|mp| mp.build_custom_pipeline(device, &module, self.pipeline_cache.as_ref()));
        if let Some(err) = pollster::block_on(pipeline_scope.pop()) {
            return Err(format!("custom shader '{name}': {err}"));
        }
        if let Some(idx) = self
            .custom_shaders
            .iter()
            .position(|shader| shader.name == name)
        {
            self.custom_shaders[idx].pipeline = pipeline;
            self.custom_shaders[idx].pipeline_transparent = pipeline_transparent;
            self.custom_shaders[idx].pipeline_mesh = pipeline_mesh;
            return Ok(idx as u32);
        }
        self.custom_shaders
            .push(crate::render::custom_shader::CustomShader {
                name: name.to_owned(),
                pipeline,
                pipeline_transparent,
                pipeline_mesh,
            });
        Ok((self.custom_shaders.len() - 1) as u32)
    }

    /// The registration index for a custom shader name, as
    /// [`Material::custom_shader`] expects — `None` when no shader is
    /// registered under it.
    #[must_use]
    pub fn custom_shader_handle(&self, name: &str) -> Option<u32> {
        self.custom_shaders
            .iter()
            .position(|shader| shader.name == name)
            .map(|idx| idx as u32)
    }

    /// The valid custom-shader index a material selects: its handle when
    /// the handle is in range, `None` for a plain material or an
    /// unknown/out-of-range handle (which degrades to the forward path).
    fn custom_pipeline_index(&self, material: &Material) -> Option<u32> {
        material
            .custom_shader
            .filter(|id| (*id as usize) < self.custom_shaders.len())
    }

    /// Build one material bind group. A splat material binds its four layer
    /// textures plus the weights texture; a plain material binds its own
    /// albedo/normal views in the splat slots — the same dummy pattern the
    /// FXAA bind group uses for the binding it never samples. The override
    /// slots follow the same rule: an uploaded view when the material
    /// registered one, the `TexId` view otherwise.
    fn material_bind_group(&self, m: &MaterialGpu) -> wgpu::BindGroup {
        let device = &self.gpu.device;
        let mut albedos: [wgpu::TextureView; 4] = core::array::from_fn(|_| m.albedo_view.clone());
        let mut normals: [wgpu::TextureView; 4] = core::array::from_fn(|_| m.normal_view.clone());
        let weights = m
            .splat_view
            .clone()
            .unwrap_or_else(|| m.albedo_view.clone());
        let override_albedo = m
            .override_albedo_view
            .clone()
            .unwrap_or_else(|| m.albedo_view.clone());
        let override_normal = m
            .override_normal_view
            .clone()
            .unwrap_or_else(|| m.normal_view.clone());
        if let Some(spec) = m.def.splat {
            for (i, layer) in spec.layers.iter().enumerate() {
                let views = self.materials[layer.index()].clone_views();
                // A registered layer upload wins over the `TexId` slot; a
                // `None` entry keeps it, so the procedural path is unchanged.
                albedos[i] = m.splat_albedo_overrides[i]
                    .clone()
                    .unwrap_or_else(|| views.albedo.clone());
                normals[i] = m.splat_normal_overrides[i]
                    .clone()
                    .unwrap_or_else(|| views.normal.clone());
            }
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("material"),
            layout: &self.material_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&m.albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&m.normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&m.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: m.params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&albedos[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&albedos[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&albedos[2]),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&albedos[3]),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&normals[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&normals[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(&normals[2]),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::TextureView(&normals[3]),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: wgpu::BindingResource::TextureView(&weights),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: m.splat_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(&override_albedo),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: wgpu::BindingResource::TextureView(&override_normal),
                },
            ],
        })
    }

    /// Resize every render target.
    pub fn resize(&mut self, width: u32, height: u32) {
        self.gpu.configure(width, height);
        self.size = wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        };
        // The internal targets follow the surface times the live scale; at
        // the default 1.0 they are the surface size itself.
        self.internal_size = wgpu::Extent3d {
            width: ((self.size.width as f32) * self.resolution_scale)
                .round()
                .max(1.0) as u32,
            height: ((self.size.height as f32) * self.resolution_scale)
                .round()
                .max(1.0) as u32,
            depth_or_array_layers: 1,
        };
        let iw = self.internal_size.width;
        let ih = self.internal_size.height;
        let device = &self.gpu.device;
        self.scene_texture = self
            .gpu
            .color_texture(iw, ih, wgpu::TextureFormat::Rgba16Float, 1);
        self.scene_view = self
            .scene_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.fxaa_texture = self
            .gpu
            .color_texture(iw, ih, wgpu::TextureFormat::Rgba16Float, 1);
        self.fxaa_view = self
            .fxaa_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.depth_resolve_texture = self.gpu.depth_texture(iw, ih, 1);
        self.depth_resolve_view = self
            .depth_resolve_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        // The occlusion entry samples the new resolve: reinstall the view
        // (the bind group freezes it at creation).
        self.cull.set_occlusion_source(&self.depth_resolve_view);
        self.dof_texture = self
            .gpu
            .color_texture(iw, ih, wgpu::TextureFormat::Rgba16Float, 1);
        self.dof_view = self
            .dof_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.ssao_texture = self
            .gpu
            .color_texture(iw, ih, wgpu::TextureFormat::Rgba16Float, 1);
        self.ssao_view = self
            .ssao_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.ssr_texture = self
            .gpu
            .color_texture(iw, ih, wgpu::TextureFormat::Rgba16Float, 1);
        self.ssr_view = self
            .ssr_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        // The velocity buffer and the TAA targets follow the swapchain; the
        // history ping-pong is recreated with them, and the accumulation
        // ramp restarts so the first frame after a resize is the untouched
        // current image (the old history is gone with the old size).
        self.velocity_texture = self
            .gpu
            .color_texture(iw, ih, wgpu::TextureFormat::Rg16Float, 1);
        self.velocity_view = self
            .velocity_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.msaa_velocity_texture = self.gpu.color_texture(
            iw,
            ih,
            wgpu::TextureFormat::Rg16Float,
            self.gpu.msaa_samples,
        );
        self.msaa_velocity_view = self
            .msaa_velocity_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.taa_texture = self
            .gpu
            .color_texture(iw, ih, wgpu::TextureFormat::Rgba16Float, 1);
        self.taa_view = self
            .taa_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.taa_history = [
            self.gpu
                .color_texture(iw, ih, wgpu::TextureFormat::Rgba16Float, 1),
            self.gpu
                .color_texture(iw, ih, wgpu::TextureFormat::Rgba16Float, 1),
        ];
        self.taa_history_views = [
            self.taa_history[0].create_view(&wgpu::TextureViewDescriptor::default()),
            self.taa_history[1].create_view(&wgpu::TextureViewDescriptor::default()),
        ];
        self.taa_frame = 0;
        self.msaa_texture = self.gpu.color_texture(
            iw,
            ih,
            wgpu::TextureFormat::Rgba16Float,
            self.gpu.msaa_samples,
        );
        self.msaa_view = self
            .msaa_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let depth = self.gpu.depth_texture(iw, ih, self.gpu.msaa_samples);
        self.depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
        let bw = (iw / 2).max(1);
        let bh = (ih / 2).max(1);
        self.bloom_a = self
            .gpu
            .color_texture(bw, bh, wgpu::TextureFormat::Rgba16Float, 1);
        self.bloom_a_view = self
            .bloom_a
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.bloom_b = self
            .gpu
            .color_texture(bw, bh, wgpu::TextureFormat::Rgba16Float, 1);
        self.bloom_b_view = self
            .bloom_b
            .create_view(&wgpu::TextureViewDescriptor::default());
        let _ = device;
        // The offscreen target follows the swapchain format, because the
        // composite pass writes to it in that format.
        self.offscreen = Some(self.gpu.color_texture(
            self.size.width,
            self.size.height,
            self.gpu.surface_format,
            1,
        ));
        self.offscreen_view_cached = self
            .offscreen
            .as_ref()
            .map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()));
        self.rebuild_post_bind_group();
    }

    /// Make sure the offscreen target exists and matches the current size.
    pub fn ensure_offscreen(&mut self) {
        let want = self.gpu.surface_format;
        if self.offscreen.is_none() {
            self.offscreen =
                Some(
                    self.gpu
                        .color_texture(self.size.width, self.size.height, want, 1),
                );
            self.offscreen_view_cached = self
                .offscreen
                .as_ref()
                .map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()));
        }
    }

    /// The internal target size (surface × [`Self::resolution_scale`]).
    #[must_use]
    pub fn internal_size(&self) -> (u32, u32) {
        (self.internal_size.width, self.internal_size.height)
    }

    /// The current resolution scale, in `[DYN_SCALE_MIN, DYN_SCALE_MAX]`.
    #[must_use]
    pub fn resolution_scale(&self) -> f32 {
        self.resolution_scale
    }

    /// Set the resolution scale, clamped to `[DYN_SCALE_MIN, DYN_SCALE_MAX]`.
    /// When the scaled internal size actually moves, every internal target is
    /// recreated (a `resize` at the current surface size); the offscreen and
    /// swapchain targets stay at the surface size. The dynamic controller's
    /// current scale follows the new value, so a manual change and the
    /// controller never fight over it.
    pub fn set_resolution_scale(&mut self, scale: f32) {
        let s = scale.clamp(DYN_SCALE_MIN, DYN_SCALE_MAX);
        if s == self.resolution_scale {
            return;
        }
        self.resolution_scale = s;
        self.dynamic_res.scale = s;
        self.resize(self.size.width, self.size.height);
    }

    /// The quality preset last applied (High by default — the renderer's own
    /// shipped knobs).
    #[must_use]
    pub fn quality(&self) -> QualityPreset {
        self.quality
    }

    /// Apply a quality preset's knob set (see [`QualityPreset`]'s table).
    pub fn set_quality(&mut self, preset: QualityPreset) {
        preset.apply(self);
    }

    /// The shadow map's current edge length in pixels.
    #[must_use]
    pub fn shadow_size(&self) -> u32 {
        self.shadow_size
    }

    /// Feed one frame time to the dynamic-resolution controller. Only acts
    /// while [`Self::dynamic_resolution`] is on; returns true when the scale
    /// moved, in which case the internal targets were already recreated at
    /// the new size (the controller applies at frame boundaries, and a scale
    /// step is rare — the recreation cost is one resize, not per frame).
    pub fn update_dynamic_res(&mut self, frame_ms: f32) -> bool {
        if !self.dynamic_resolution {
            return false;
        }
        match self.dynamic_res.update(frame_ms) {
            Some(s) => {
                self.resolution_scale = s;
                self.resize(self.size.width, self.size.height);
                true
            }
            None => false,
        }
    }

    /// Recreate the shadow map at `size`, rebuilding the global bind group
    /// that carries its view. A preset's smaller shadow map is the only
    /// caller; window resizes never touch it. The rebuild is the IBL-aware
    /// one the cubemap builder uses, so a built IBL survives the swap.
    fn recreate_shadow(&mut self, size: u32) {
        let size = size.max(1);
        self.shadow_texture = self.gpu.depth_texture(size, size, 1);
        self.shadow_view = self
            .shadow_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.shadow_size = size;
        self.rebuild_global_bind_group();
    }

    /// Rebuild every post-processing bind group against the current textures.
    ///
    /// There are four: the bright extract reads the scene, the two blur passes
    /// read and write the bloom chain, and the composite reads the scene plus
    /// whichever bloom target is final. `resize` replaces all of those textures,
    /// so rebuilding only one left the other three pointing at views that had
    /// been dropped — the composite then sampled a dead texture and the whole
    /// frame came out black. Nothing showed it because the offscreen path never
    /// resizes, so every screenshot in the repository was taken on a renderer
    /// whose bind groups had never gone stale.
    fn rebuild_post_bind_group(&mut self) {
        let layout = self.post_layout.clone();
        let device = self.gpu.device.clone();
        let buffer = self.post_buffer.clone();
        let sampler = self.materials[0].sampler.clone();
        let scene = if self.taa_enabled {
            // The post chain reads the TAA resolve's output when it runs.
            self.taa_view.clone()
        } else if self.ssr_enabled {
            // The post chain reads the SSR output when SSR runs.
            self.ssr_view.clone()
        } else if self.ssao_enabled {
            // The post chain reads the SSAO output when SSAO runs.
            self.ssao_view.clone()
        } else if self.dof_enabled {
            // … and the DoF output when only DoF runs.
            self.dof_view.clone()
        } else {
            self.scene_view.clone()
        };
        let bloom_a = self.bloom_a_view.clone();
        let bloom_b = self.bloom_b_view.clone();
        let fxaa = self.fxaa_view.clone();

        let make = |label: &'static str, a: &wgpu::TextureView, b: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(a),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(b),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                ],
            })
        };

        // The pairings match the groups `Renderer::new` builds.
        self.post_bind_group = make("post scene", &scene, &bloom_b);
        self.post_bind_composite = make("post composite", &scene, &bloom_a);
        self.post_bind_bloom_a = make("post bloom a", &bloom_a, &bloom_a);
        self.post_bind_bloom_b = make("post bloom b", &bloom_b, &bloom_b);
        self.fxaa_bind_group = make("post fxaa", &fxaa, &bloom_a);
        // The TAA resolve reads the same flip chain the post chain reads
        // with TAA off, plus the velocity buffer and one history slot per
        // phase (the group binds what the pass reads; the pass writes the
        // other slot beside the `taa_view` output).
        let taa_current = if self.ssr_enabled {
            self.ssr_view.clone()
        } else if self.ssao_enabled {
            self.ssao_view.clone()
        } else if self.dof_enabled {
            self.dof_view.clone()
        } else {
            self.scene_view.clone()
        };
        let taa_layout = self.taa_layout.clone();
        let taa_buffer = self.taa_buffer.clone();
        let velocity_view = self.velocity_view.clone();
        self.taa_bind_groups = [0usize, 1]
            .into_iter()
            .map(|phase| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("taa"),
                    layout: &taa_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: taa_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&taa_current),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&velocity_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(
                                &self.taa_history_views[phase],
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::Sampler(&sampler),
                        },
                    ],
                })
            })
            .collect();
        // DoF reads the raw scene — not the post chain's input — and the
        // pre-pass depth.
        let raw_scene = self.scene_view.clone();
        let depth_resolve = self.depth_resolve_view.clone();
        let dof_layout = self.dof_layout.clone();
        let dof_buffer = self.dof_buffer.clone();
        self.dof_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dof"),
            layout: &dof_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: dof_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&raw_scene),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&depth_resolve),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        // SSAO reads the DoF output when DoF runs (the chain composes
        // DoF → SSAO → post), else the raw scene.
        let ssao_input = if self.dof_enabled {
            self.dof_view.clone()
        } else {
            self.scene_view.clone()
        };
        let ssao_layout = self.ssao_layout.clone();
        let ssao_buffer = self.ssao_buffer.clone();
        let ssao_noise = self.ssao_noise_view.clone();
        self.ssao_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ssao"),
            layout: &ssao_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ssao_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&ssao_input),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&depth_resolve),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&ssao_noise),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        // SSR reads the SSAO output when SSAO runs (the chain composes
        // DoF → SSAO → SSR), then the DoF output when only DoF runs, else the
        // raw scene: mirrors reflect the image the post chain would show.
        let ssr_input = if self.ssao_enabled {
            self.ssao_view.clone()
        } else if self.dof_enabled {
            self.dof_view.clone()
        } else {
            self.scene_view.clone()
        };
        let ssr_layout = self.ssr_layout.clone();
        let ssr_buffer = self.ssr_buffer.clone();
        self.ssr_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ssr"),
            layout: &ssr_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ssr_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&ssr_input),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&depth_resolve),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
    }

    /// The serialized pipeline cache, for persisting between runs. `None`
    /// when the backend exposes no blob; hand the bytes back through
    /// [`Renderer::with_pipeline_cache`] to skip driver compilation.
    #[must_use]
    pub fn pipeline_cache_data(&self) -> Option<Vec<u8>> {
        self.pipeline_cache
            .as_ref()
            .and_then(wgpu::PipelineCache::get_data)
    }

    /// The current sky settings.
    #[must_use]
    pub fn sky_settings(&self) -> SkySettings {
        self.sky_settings
    }

    /// Replace the sky settings. The sky shader reads them through the sky
    /// uniform on the next frame; when the IBL cubemaps are built they are
    /// invalidated here and rebuilt on the next frame that runs with IBL on.
    pub fn set_sky_settings(&mut self, settings: SkySettings) {
        self.sky_settings = settings;
        self.ibl = None;
    }

    /// Build the irradiance and prefiltered cubemaps from the current sky
    /// settings, if they are not built. Pure CPU work over `sky.rs`'s
    /// builders plus one cubemap upload per map; the result is kept until
    /// the sky settings change. Cloud drift is sampled at `time = 0` — the
    /// maps are rebuilt on settings change, not per frame.
    fn ensure_ibl(&mut self) {
        if self.ibl.is_some() {
            return;
        }
        let settings = self.sky_settings;
        let irradiance = build_irradiance(&settings, IBL_SIZE, 0.0);
        let prefiltered = build_prefiltered(&settings, IBL_SIZE, IBL_MIPS, 0.0);
        let irr_levels: [&[[u8; 4]]; 1] = [irradiance.as_slice()];
        let pre_levels: Vec<&[[u8; 4]]> = prefiltered.iter().map(|l| l.as_slice()).collect();
        let (_, _, irradiance_view) = self.gpu.upload_cubemap(IBL_SIZE, &irr_levels, "irradiance");
        let (_, sampler, prefiltered_view) =
            self.gpu
                .upload_cubemap(IBL_SIZE, &pre_levels, "prefiltered");
        self.ibl = Some(IblGpu {
            irradiance_view,
            prefiltered_view,
            sampler,
        });
        self.rebuild_global_bind_group();
    }

    /// Rebuild the global bind group against the current IBL maps (or the
    /// dummy cube while they are unbuilt). The layout never changes, so
    /// neither pipeline does.
    fn rebuild_global_bind_group(&mut self) {
        let (irradiance, prefiltered, sampler) = match &self.ibl {
            Some(ibl) => (
                ibl.irradiance_view.clone(),
                ibl.prefiltered_view.clone(),
                ibl.sampler.clone(),
            ),
            None => (
                self.dummy_cube_view.clone(),
                self.dummy_cube_view.clone(),
                self.cube_sampler.clone(),
            ),
        };
        self.global_bind_group = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("global"),
                layout: &self.global_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.camera_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.light_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&self.shadow_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.ibl_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&irradiance),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(&prefiltered),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: self.light_grid.params_buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: self.light_grid.lights_buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: self.light_grid.lists_buffer().as_entire_binding(),
                    },
                ],
            });
    }

    /// Clone the GPU handles so the engine can hold them beside the renderer.
    /// The surface is not cloned — wgpu surfaces are not `Clone`, and the
    /// engine's copy only needs the device, queue and adapter.
    pub fn gpu_clone(&self) -> crate::render::backend::Gpu {
        crate::render::backend::Gpu {
            instance: self.gpu.instance.clone(),
            adapter: self.gpu.adapter.clone(),
            device: self.gpu.device.clone(),
            queue: self.gpu.queue.clone(),
            surface: None,
            surface_format: self.gpu.surface_format,
            depth_format: self.gpu.depth_format,
            size: self.gpu.size,
            msaa_samples: self.gpu.msaa_samples,
            present_mode: self.gpu.present_mode,
        }
    }

    /// The offscreen render target, used when there is no swapchain. It must
    /// match the swapchain format, because the composite pass writes to it in
    /// that format.
    pub fn offscreen_view(&self) -> wgpu::TextureView {
        self.offscreen_view_cached
            .clone()
            .unwrap_or_else(|| self.scene_view.clone())
    }

    /// The offscreen texture itself, for readback.
    pub fn offscreen_texture(&self) -> Option<wgpu::Texture> {
        self.offscreen.clone()
    }

    /// Copy a texture into a staging buffer and map it. Returns BGRA8 bytes,
    /// row-major, top row first, with `bytes_per_row` padding to 256 bytes as
    /// wgpu requires.
    pub fn readback(&mut self, texture: &wgpu::Texture, width: u32, height: u32) -> Vec<u8> {
        let bytes_per_row = (width * 4).div_ceil(256) * 256;
        let size = (bytes_per_row * height) as u64;
        let buffer = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.gpu.queue.submit([encoder.finish()]);

        let slice = buffer.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let _ = self.gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let _ = receiver.recv();
        let mapped = slice.get_mapped_range().expect("mapped readback buffer");
        let mut out = Vec::with_capacity(size as usize);
        for row in 0..height as usize {
            let start = row * bytes_per_row as usize;
            out.extend_from_slice(&mapped[start..start + width as usize * 4]);
        }
        out
    }

    /// Read the offscreen target back as BGRA8 bytes.
    pub fn readback_offscreen(&mut self) -> Option<Vec<u8>> {
        let texture = self.offscreen_texture()?;
        Some(self.readback(&texture, self.size.width, self.size.height))
    }

    /// Render `view` at an arbitrary size without a surface and return the
    /// frame as RGBA8 bytes, top row first, row-major.
    ///
    /// The public offscreen seam over the headless path: it resizes the
    /// renderer to `size` (each component clamped to at least 1px), renders
    /// into the offscreen target through the same composite pass a windowed
    /// frame uses, reads it back, swaps BGRA→RGBA and restores the previous
    /// size. The offscreen target stays in the swapchain format — the
    /// composite pass writes it in that format (see [`Self::resize`]) — and
    /// reads back as BGRA8 exactly as [`Self::readback_offscreen`] documents;
    /// the conversion to RGBA8 happens here, so callers never see the
    /// platform format.
    ///
    /// The resize runs on every call, even at the current size: it restarts
    /// the TAA accumulation ramp, so each call starts from a pristine
    /// accumulation state. Two calls over a static scene are therefore
    /// byte-identical, and a call at the current size matches the first
    /// frame of the ordinary [`Self::render`] path at that size — the parity
    /// `coverage_offscreen.rs` enforces. Later frames of the ordinary path
    /// accumulate differently by design and are not expected to match.
    ///
    /// The camera is used exactly as the view carries it — the aspect is
    /// **not** adjusted to `size`; a caller who wants undistorted framing at
    /// the new size builds the view's camera for it.
    ///
    /// Single-threaded with the renderer: the call resizes the shared
    /// targets, so it must not run concurrently with [`Self::render`],
    /// [`Self::resize`] or [`Self::present`] on the same `Renderer`.
    /// "Offscreen" here means without a window, not on a background thread.
    pub fn render_offscreen(&mut self, view: &SceneView, size: (u32, u32)) -> Vec<u8> {
        let (w, h) = (size.0.max(1), size.1.max(1));
        let prev = (self.size.width, self.size.height);
        self.resize(w, h);
        let target = self.offscreen_view();
        self.render(view, Some(&target));
        let mut rgba = self
            .readback_offscreen()
            .expect("offscreen target exists after resize");
        if (w, h) != prev {
            self.resize(prev.0, prev.1);
        }
        // The target is in the swapchain format and reads back as BGRA8;
        // the caller asked for RGBA8.
        rgba.as_chunks_mut::<4>()
            .0
            .iter_mut()
            .for_each(|px| px.swap(0, 2));
        rgba
    }

    /// Read the velocity buffer back as flat `x, y` pairs in UV units, one
    /// pair per texel, row-major. The buffer is `Rg16Float`, so each channel
    /// is decoded from its half-float bits. The velocity-content tests use
    /// it.
    pub fn readback_velocity(&mut self) -> Option<Vec<f32>> {
        let texture = self.velocity_texture.clone();
        let width = self.size.width;
        let height = self.size.height;
        // Rg16Float is four bytes a texel; the row stride pads to 256 as the
        // copy requires.
        let bytes_per_row = (width * 4).div_ceil(256) * 256;
        let size = (bytes_per_row * height) as u64;
        let buffer = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("velocity readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("velocity readback encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.gpu.queue.submit([encoder.finish()]);
        let slice = buffer.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let _ = self.gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let _ = receiver.recv();
        let mapped = slice.get_mapped_range().expect("mapped velocity buffer");
        let mut out = Vec::with_capacity((width * height * 2) as usize);
        for row in 0..height as usize {
            let start = row * bytes_per_row as usize;
            let row_bytes = &mapped[start..start + width as usize * 4];
            let mut i = 0;
            while i + 4 <= row_bytes.len() {
                let x = u16::from_le_bytes([row_bytes[i], row_bytes[i + 1]]);
                let y = u16::from_le_bytes([row_bytes[i + 2], row_bytes[i + 3]]);
                out.push(half_to_f32(x));
                out.push(half_to_f32(y));
                i += 4;
            }
        }
        Some(out)
    }

    /// Present an acquired swapchain texture.
    pub fn present(&self, texture: wgpu::SurfaceTexture) {
        self.gpu.queue.present(texture);
    }

    /// Build the per-frame scene view from the world and scene.
    ///
    /// NOT the world→view assembly: this returns an empty view with a fixed
    /// sun and fog, so the engine's own `build_scene_view`/`render` path draws
    /// a constant image. Every real consumer (the examples, the editor)
    /// builds its own `SceneView` and calls [`Renderer::render_view`]. Wiring
    /// the assembly up is the seam this stub marks; until then the honest
    /// state is a documented placeholder rather than a hidden one.
    pub fn scene_view(
        &mut self,
        _world: &mut crate::ecs::World,
        _scene: &crate::scene::SceneGraph,
        camera: &crate::render::backend::Camera,
    ) -> SceneView {
        SceneView {
            camera: *camera,
            sun_dir: crate::math::Vec3::new(-0.5, -0.4, -0.75).normalized(),
            fog_color: [0.42, 0.46, 0.52],
            fog_density: 0.00011,
            draws: Vec::new(),
            shadow_draws: Vec::new(),
            lights: Vec::new(),
            time: 0.0,
        }
    }

    /// Render one frame.
    pub fn render(&mut self, view: &SceneView, target: Option<&wgpu::TextureView>) {
        let device = self.gpu.device.clone();
        let queue = self.gpu.queue.clone();

        // The IBL cubemaps are built lazily on the first frame that runs with
        // the flag on, and rebuilt after a sky-settings change; never per
        // frame.
        if self.ibl_enabled {
            self.ensure_ibl();
        }
        let ibl_uniform = IblUniform {
            intensity: self.ibl_intensity,
            enabled: if self.ibl_enabled { 1.0 } else { 0.0 },
            max_lod: (IBL_MIPS - 1) as f32,
            _pad: 0.0,
        };
        queue.write_buffer(&self.ibl_buffer, 0, bytemuck::bytes_of(&ibl_uniform));

        // ---- uniforms ----------------------------------------------------
        let cam = view.camera;
        // One projection build per frame; the old code computed view_proj
        // twice (once for the inverse, once for the uniform).
        //
        // With TAA on, the deterministic per-frame sub-pixel jitter
        // translates the projection in NDC before any consumer sees it:
        // the camera uniform, its inverse and the velocity reprojection all
        // read the same jittered matrix, consistent by construction. With
        // TAA off the projection is exactly the pre-TAA one.
        let vp_raw = cam.view_proj();
        let vp = if self.taa_enabled {
            let jitter = taa_jitter_offset(
                self.taa_frame,
                // The jitter is sub-texel: the texel is the internal target's,
                // not the surface's (equal at the default scale of 1.0).
                Vec2::new(
                    self.internal_size.width as f32,
                    self.internal_size.height as f32,
                ),
            );
            jitter_view_proj(
                vp_raw,
                jitter.x * self.taa_jitter,
                jitter.y * self.taa_jitter,
            )
        } else {
            vp_raw
        };
        // The previous frame's jittered projection: the velocity output
        // reprojects through it, so motion vectors carry camera motion and
        // the per-draw translation delta alike. The first frame reprojects
        // through itself — zero velocity, and the resolve's first frame is
        // the untouched current image anyway.
        let prev_vp = self.last_vp.unwrap_or(vp);
        let inv_vp = vp.inverse();
        let camera_uniform = CameraUniform {
            view_proj: vp.m,
            view: cam.view().m,
            inv_view_proj: inv_vp.m,
            camera_pos: [cam.eye.x, cam.eye.y, cam.eye.z, 0.0],
            sun_dir: [view.sun_dir.x, view.sun_dir.y, view.sun_dir.z, 0.0],
            fog: [
                view.fog_color[0],
                view.fog_color[1],
                view.fog_color[2],
                view.fog_density,
            ],
            time_res: [
                view.time,
                self.internal_size.width as f32,
                self.internal_size.height as f32,
                0.0,
            ],
            light_count: view.lights.len().min(MAX_LIGHTS) as u32,
            shadows_on: if self.shadows_enabled { 1 } else { 0 },
            pad3b: 0,
            pad3c: 0,
            prev_view_proj: prev_vp.m,
        };
        queue.write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&camera_uniform));

        // ---- shadow matrix -------------------------------------------------
        //
        // The ortho box is fitted to the bounds of everything actually drawn,
        // not to a fixed extent around a fixed distance. Two failures follow
        // from a box that does not cover the casters:
        //
        //   * a box too small makes `shadow_attenuation` take its out-of-range
        //     early return for every fragment, so the map is rendered perfectly
        //     and never read — shadows silently off;
        //   * a box too large, such as one fitted to the camera's whole far
        //     plane, spreads the map so thin that a caster is smaller than a
        //     texel and its shadow disappears anyway.
        //
        // Fitting to the drawn geometry hits neither: the map covers exactly the
        // casters, at the resolution the map size allows.

        let shadow_vp = fit_shadow_matrix(view, &self.meshes);

        let mut lights = LightBlockUniform {
            shadow_view_proj: shadow_vp.m,
            lights: [[0.0; 8]; 16],
        };
        for (i, l) in view.lights.iter().take(MAX_LIGHTS).enumerate() {
            lights.lights[i] = [
                l.position.x,
                l.position.y,
                l.position.z,
                l.radius,
                l.color[0],
                l.color[1],
                l.color[2],
                l.intensity,
            ];
        }
        queue.write_buffer(&self.light_buffer, 0, bytemuck::bytes_of(&lights));
        queue.write_buffer(
            &self.shadow_buffer,
            0,
            bytemuck::bytes_of(&ShadowUniform {
                view_proj: shadow_vp.m,
            }),
        );

        // The sky's colours and sun come from the renderer's `SkySettings`,
        // not the per-frame `SceneView`: the sun direction is the settings'
        // (pointing towards the sun), used without the negation the
        // scene's direct-lighting sun needs.
        let sky = &self.sky_settings;
        let sky_uniform = SkyUniform {
            inv_view_proj: inv_vp.m,
            camera_pos: [cam.eye.x, cam.eye.y, cam.eye.z, 0.0],
            sun_dir: [sky.sun_dir.x, sky.sun_dir.y, sky.sun_dir.z, 0.0],
            fog: [
                view.fog_color[0],
                view.fog_color[1],
                view.fog_color[2],
                view.fog_density,
            ],
            time_res: [
                view.time,
                self.internal_size.width as f32,
                self.internal_size.height as f32,
                0.0,
            ],
            zenith: [sky.zenith[0], sky.zenith[1], sky.zenith[2], 0.0],
            horizon: [sky.horizon[0], sky.horizon[1], sky.horizon[2], 0.0],
            ground: [sky.ground[0], sky.ground[1], sky.ground[2], 0.0],
            sun_color: [1.0, 0.92, 0.78, sky.sun_intensity],
            scalars: [
                sky.sun_size,
                sky.sun_softness,
                sky.cloud_coverage,
                sky.cloud_speed,
            ],
            scalars2: [sky.exposure, 0.0, 0.0, 0.0],
        };
        queue.write_buffer(&self.sky_buffer, 0, bytemuck::bytes_of(&sky_uniform));

        // One encoder and one submit for the whole frame: the passes are
        // sequential and nothing between them needs a barrier a single
        // encoder could not express, so merging them removes two driver
        // round-trips per frame. Every uniform write above and below stays
        // queue-ordered ahead of the single submit.
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("frame encoder"),
        });

        // Registered passes at their stage boundaries: no pass declared for a
        // stage ⇒ the boundary is a no-op, and with no pass registered at all
        // the frame is exactly the built-in sequence (byte-identical).
        if let Some(t) = target {
            self.run_registered_at(
                crate::render::passes::PassStage::Shadow,
                &mut encoder,
                t,
                view,
                vp,
            );
        }

        // ---- GPU culling (knobs, default off) ------------------------------
        // The cull compute runs before the scene pass: per-draw world AABBs
        // against the six frustum planes. Fixed-slot mode (compaction off):
        // visible draws get their indirect record, culled draws zero records
        // that draw nothing. Compacted mode: a visible-only list (count +
        // compacted args + parallel source slots) the scene/depth passes
        // consume per visible slot — it needs the cull's own submit, because
        // the CPU-side slot readback must see the cull dispatch's writes
        // before the frame encoder's draws are recorded. Shadow draws are
        // never culled (the shadow fit box already bounds them) and draws
        // past MAX_CULL_DRAWS fall back to direct draws — the pass never
        // culls what it did not test.
        let culling = self.cull_enabled && self.cull_supported;
        let compacted = culling && self.cull_compaction_enabled && self.compaction_supported;
        // The occlusion half: the depth pre-pass below runs for it, the
        // occlusion+frustum compute runs after that pass (the flags test
        // against the resolve this frame's draws wrote into), and the
        // scene/depth passes consume the records it produces. Degrades to
        // the frustum-only path where the mechanism is unsupported.
        let occlusion = culling && self.cull_occlusion_enabled && self.occlusion_supported;
        // ---- transparency partition ---------------------------------------
        // Split the view's draws into opaque (drawn in submission order,
        // exactly as before) and transparent ([`is_transparent`]), keeping
        // the original indices so the per-draw velocity/params slots stay
        // keyed by submission index. Transparent draws render after the
        // opaque phase, sorted back-to-front by squared distance from the
        // camera eye to the draw's model translation (`model.m[12..15]`,
        // column-major), farthest first; equal distances break ties by
        // submission index, so the order is deterministic. The cull compute
        // above still runs, but when any transparent draw exists its indirect
        // records are not consumed anywhere (the indirect list is contiguous
        // and cannot skip transparent slots): opaque draws fall back to
        // direct draws. Pixels are unchanged — the culling knob is a pure
        // performance feature (see the module doc). A draw whose material
        // carries a *valid* custom-shader handle joins the transparent set
        // exactly like an ordinary draw when `is_transparent` its material
        // (it renders through the custom transparent pipeline there); an
        // opaque valid-custom draw stays in the opaque phase. Either way
        // its presence bypasses the cull's indirect records for the frame
        // exactly like a transparent draw (`has_custom` below — kept
        // alongside `has_transparent`, which a transparent custom draw
        // also sets). An unknown handle counts as neither — the draw
        // degrades to the ordinary forward classification.
        let (has_transparent, transparent_order, has_custom) = {
            let draw_transparent = |draw: &Draw| -> bool {
                self.materials
                    .get(draw.material as usize)
                    .is_some_and(|m| is_transparent(&m.def))
            };
            let mut order: Vec<usize> = view
                .draws
                .iter()
                .enumerate()
                .filter(|(_, d)| draw_transparent(d))
                .map(|(i, _)| i)
                .collect();
            let has_transparent = !order.is_empty();
            if order.len() > 1 {
                let eye = view.camera.eye;
                let dist_sq = |draw: &Draw| -> f32 {
                    let dx = draw.model.m[12] - eye.x;
                    let dy = draw.model.m[13] - eye.y;
                    let dz = draw.model.m[14] - eye.z;
                    dx * dx + dy * dy + dz * dz
                };
                order.sort_by(|&a, &b| {
                    dist_sq(&view.draws[b])
                        .partial_cmp(&dist_sq(&view.draws[a]))
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.cmp(&b))
                });
            }
            let has_custom = view.draws.iter().any(|draw| {
                self.materials
                    .get(draw.material as usize)
                    .is_some_and(|m| self.custom_pipeline_index(&m.def).is_some())
            });
            (has_transparent, order, has_custom)
        };
        // Any skinned draw (opaque or transparent) forces the direct path:
        // the cull's indirect records cannot carry the skinned pipeline
        // switch, exactly like `has_custom`/`has_transparent`. The cull AABB
        // scratch above still runs (its records go unused this frame).
        let has_skinned = view.draws.iter().any(|d| self.mesh_is_skinned(d.mesh));
        // The compacted list — (visible count, source slots in compacted
        // order) — read back before the passes; None outside compacted mode.
        let mut compacted_list: Option<(u32, Vec<u32>)> = None;
        // With occlusion on, the cull runs after the depth pre-pass (the
        // occlusion test needs the resolve this frame's draws wrote into),
        // so this block defers to the occlusion block below.
        if culling && !occlusion && !view.draws.is_empty() {
            self.cull_scratch.clear();
            for draw in view.draws.iter().take(MAX_CULL_DRAWS) {
                let (bounds, index_count) = match self.meshes.get(draw.mesh as usize) {
                    Some(mesh) => (world_bounds(&mesh.bounds, draw.model), mesh.index_count),
                    None => (Aabb::empty(), 0),
                };
                self.cull_scratch.push((bounds, index_count));
            }
            self.cull.set_compaction(compacted);
            if compacted {
                let mut cull_encoder =
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("cull compute"),
                    });
                self.cull.record(&mut cull_encoder, vp, &self.cull_scratch);
                queue.submit([cull_encoder.finish()]);
                compacted_list = Some(self.cull.read_compacted());
            } else {
                self.cull.record(&mut encoder, vp, &self.cull_scratch);
            }
        }
        // Source slot -> compacted position (`u32::MAX` = culled or past the
        // cap): the per-draw state lookup stays keyed by the source slot,
        // while the indirect draw addresses the compacted record by position.
        // With occlusion on, the list arrives after the depth pre-pass and
        // the map is rebuilt there; the pre-pass draws directly meanwhile
        // (no records exist yet).
        let mut cull_pos = Self::cull_slot_map(compacted_list.as_ref(), view.draws.len());

        // ---- clustered lighting (knob, default off) -----------------------
        // The light-list compute runs in the frame encoder before the scene
        // pass: per-cluster light lists from the frame's point lights, with
        // no 16-light clamp (the forward path's clamp stays for the
        // clustered-off path). The flag uniform gates the scene shader's
        // clustered point-light path; off, the forward loop runs unchanged
        // and the frame is byte-identical.
        let clustered = self.clustered_lighting_enabled;
        if clustered {
            let records: Vec<lightgrid::ClusterLightData> = view
                .lights
                .iter()
                .take(MAX_CLUSTERED_LIGHTS)
                .map(|l| lightgrid::ClusterLightData {
                    position: [l.position.x, l.position.y, l.position.z, l.radius],
                    color: [l.color[0], l.color[1], l.color[2], l.intensity],
                })
                .collect();
            self.light_grid.record(&mut encoder, vp, &records);
        }
        queue.write_buffer(
            self.light_grid.params_buffer(),
            0,
            bytemuck::bytes_of(&ClusterLightParams {
                enabled: if clustered { 1.0 } else { 0.0 },
                _pad: [0.0; 3],
            }),
        );

        // ---- ray tracing (knob, default off) ------------------------------
        // The renderer's ray-traced path: build the frame's acceleration
        // structures from the draws' meshes and evaluate ray-traced shadow
        // occlusion and reflection hits against them (`render::rt`) — the
        // `raytracing` example's path, generalised. Evidence and stats: the
        // pixels always come from the raster forward pass. Off by default,
        // and a no-op on an adapter without ray tracing (`rt_supported` is
        // false there), so frames stay byte-identical to the raster path
        // either way; the Metal adapter answers `ray_query=true`, so
        // the block runs here. The pure functions it calls are unit-tested
        // in `render::rt`, and `tests/coverage_rt.rs` proves the flag tracks
        // the adapter's answer. The GPU leg (`render::gpu_rt`) runs inside
        // the same block where the device exposes ray-tracing pipelines
        // (Vulkan adapter's Vulkan adapter does; the Metal adapter and lavapipe CI do
        // not, and the CPU path above is the behavior there).
        if self.rt_enabled && self.rt_supported {
            let geometry: Vec<rt::RtMeshGeometry> = self
                .meshes
                .iter()
                .map(rt::RtMeshGeometry::from_gpu_mesh)
                .collect();
            self.rt.sync(&geometry, &view.draws);
            self.rt_report = self.rt.evaluate(view.sun_dir, view.camera.eye);
            // The GPU probe: where the device exposes ray-tracing pipelines
            // (`render::gpu_rt`), build wgpu acceleration structures from the
            // same meshes and trace the same rays as the evaluation above —
            // evidence only, through its own encoder + submit (the cull's
            // pattern); the frame's pixels never change.
            if let Some(probe) = self.gpu_rt.as_mut()
                && self.rt.built()
            {
                self.gpu_rt_report = probe.run(
                    &self.gpu,
                    &self.meshes,
                    &view.draws,
                    self.rt.points(),
                    view.sun_dir,
                    view.camera.eye,
                );
            }
        }

        // ---- mesh-shader draws (knob, default off) --------------------------
        // The scene pass's draws go through the mesh-shader path
        // (`render::meshpass`) when the knob is on, the adapter supports it
        // and the path was built: one task per draw dispatching the draw's
        // mesh workgroups into the same MSAA target, pixel-identical to the
        // raster path (pinned by `tests/coverage_mesh.rs`). The table below
        // carries one record per draw slot; the dispatch loop reads each
        // slot's record through the table's dynamic offset. Armed-but-blocked
        // draws (wind materials, the cull knob, past-capacity slots) stay on
        // the raster path — the raster path is the reference, so every
        // fallback keeps the pixels correct.
        self.mesh_report = meshpass::MeshReport::default();
        let mesh_armed = self.mesh_enabled && self.mesh_supported && self.mesh_pass.is_some();
        // The mesh path does not consume the cull's indirect records: with
        // the cull knob on, the frame stays raster (documented degrade).
        let mesh_frame = mesh_armed && !culling;
        if mesh_armed {
            self.mesh_table_scratch.clear();
            for draw in view.draws.iter().take(meshpass::TABLE_MAX_DRAWS) {
                let (vertex_count, index_count) = match self.meshes.get(draw.mesh as usize) {
                    Some(m) => (m.cpu_positions.len() as u32, m.index_count),
                    None => (0, 0),
                };
                self.mesh_table_scratch.push(MeshDrawRecord {
                    vertex_count,
                    index_count,
                    instance_count: 0,
                    pad0: 0,
                });
            }
            let base = view.draws.len();
            for (k, &(mesh_id, _, instance_id)) in self.instanced_queue.iter().enumerate() {
                if base + k >= meshpass::TABLE_MAX_DRAWS {
                    break;
                }
                let (vertex_count, index_count) = match self.meshes.get(mesh_id as usize) {
                    Some(m) => (m.cpu_positions.len() as u32, m.index_count),
                    None => (0, 0),
                };
                let instance_count = self
                    .instances
                    .get(instance_id as usize)
                    .map(|i| i.count)
                    .unwrap_or(0);
                self.mesh_table_scratch.push(MeshDrawRecord {
                    vertex_count,
                    index_count,
                    instance_count,
                    pad0: 0,
                });
            }
            if let Some(mp) = self.mesh_pass.as_ref() {
                mp.sync_table(&queue, &self.mesh_table_scratch);
            }
        }

        // ---- pass 1: shadow map -------------------------------------------
        // Skipped outright when shadows are off: the camera block already
        // carries `shadows_on = 0`, so nothing reads the map this frame
        // and its (now stale) contents cannot leak into the image.
        if self.shadows_enabled {
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("shadow pass"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.shadow_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.shadow_pipeline);
                pass.set_bind_group(0, &self.shadow_bind_group, &[]);
                // Each shadow draw binds its own params slot at offset
                // (VELOCITY_MAX_DRAWS + j) * VELOCITY_STRIDE. Excess shadow
                // draws past SHADOW_MAX_DRAWS are skipped (the params buffer
                // has no slot for them). fit_shadow_matrix already transforms
                // caster bounds by model, so bounds and rendered caster agree.
                for (j, draw) in view.shadow_draws.iter().enumerate().take(SHADOW_MAX_DRAWS) {
                    let Some(mesh) = self.meshes.get(draw.mesh as usize) else {
                        continue;
                    };
                    let Some(material) = self.materials.get(draw.material as usize) else {
                        continue;
                    };
                    // Skinned casters draw their posed compute-output
                    // geometry through the skinned-layout variant; every
                    // other caster keeps the regular shadow pipeline. Set
                    // per draw (both ways) so a mixed caster list cannot
                    // leak the previous draw's pipeline.
                    pass.set_pipeline(if mesh.skinned {
                        &self.shadow_skinned_pipeline
                    } else {
                        &self.shadow_pipeline
                    });
                    // Bind per-shadow-draw velocity/model params at the correct offset.
                    let slot = VELOCITY_MAX_DRAWS + j;
                    pass.set_bind_group(
                        2,
                        &self.velocity_bind_group,
                        &[slot as u32 * VELOCITY_STRIDE as u32],
                    );
                    pass.set_bind_group(
                        1,
                        material.bind_group.as_ref().expect("material bind group"),
                        &[],
                    );
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
            }
        }

        // ---- pass 1b: depth resolve pre-pass ------------------------------
        // A fragment-less run of the same geometry into single-sample depth:
        // MSAA depth can be neither resolved nor sampled, and DoF (and later
        // SSAO/SSR) need one sample per pixel. The vertex stage applies the
        // per-draw model transform, so the depth resolve agrees with the colour
        // pass. Only the camera/light globals and velocity group are bound.
        // Draws the main pass would skip are skipped here too, so depth and
        // colour agree.
        // The condition covers every depth consumer — DoF, SSAO, SSR and the
        // occlusion test (which samples this resolve in the same encoder).
        if self.dof_enabled || self.ssao_enabled || self.ssr_enabled || occlusion {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("depth resolve"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_resolve_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.depth_pipeline);
            pass.set_bind_group(0, &self.global_bind_group, &[]);
            // The flag-off instance group; the instanced queue below
            // replaces it per draw, exactly as the scene pass does.
            pass.set_bind_group(3, &self.instance_bind_group, &[]);
            for (i, draw) in view.draws.iter().enumerate() {
                let Some(mesh) = self.meshes.get(draw.mesh as usize) else {
                    continue;
                };
                if self.materials.get(draw.material as usize).is_none() {
                    continue;
                }
                // Transparent draws never write the depth resolve: it is the
                // depth source for DoF/SSAO/SSR and the occlusion test, none
                // of which may see — or be occluded by — a transparent
                // surface. (The cull AABB scratch may still include them;
                // those records go unused on this frame's direct path.)
                if has_transparent
                    && self
                        .materials
                        .get(draw.material as usize)
                        .is_some_and(|m| is_transparent(&m.def))
                {
                    continue;
                }
                // Skinned draws resolve depth through the skinned-layout
                // variant; set per draw (both ways) so mixed lists cannot
                // leak the previous draw's pipeline into an indirect draw.
                pass.set_pipeline(if mesh.skinned {
                    &self.depth_skinned_pipeline
                } else {
                    &self.depth_pipeline
                });
                // Bind per-draw velocity/model params at the correct offset.
                pass.set_bind_group(
                    2,
                    &self.velocity_bind_group,
                    &[i as u32 * VELOCITY_STRIDE as u32],
                );
                pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                // With occlusion on, the cull records do not exist yet (the
                // occlusion+frustum compute runs after this pass): draw
                // directly. Frustum-culled draws write no depth anyway, so
                // the resolve is pixel-identical to the cull-consuming
                // variant. The same direct fallback applies when any
                // transparent draw is present (records are not consumed on a
                // transparent frame — see the partition above).
                if culling
                    && !has_transparent
                    && !has_custom
                    && !has_skinned
                    && !occlusion
                    && i < MAX_CULL_DRAWS
                {
                    if compacted {
                        // Compacted: the visible draws only, each at its
                        // compacted position; culled draws issue nothing.
                        if let Some(&p) = cull_pos.get(i).filter(|p| **p != u32::MAX) {
                            pass.multi_draw_indexed_indirect(
                                self.cull.compacted_args_buffer(),
                                p as u64 * std::mem::size_of::<cull::CullArgs>() as u64,
                                1,
                            );
                        }
                    } else {
                        pass.multi_draw_indexed_indirect(
                            self.cull.args_buffer(),
                            i as u64 * std::mem::size_of::<cull::CullArgs>() as u64,
                            1,
                        );
                    }
                } else {
                    pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
            }
            // The instanced queue, appended exactly as the scene pass draws
            // it: same mesh, material and instance count, same skip rules.
            // The instanced entries draw through the regular-layout depth
            // pipeline (skinned meshes are unsupported here — see the module
            // doc), so restore it in case the view draws left the skinned
            // variant bound.
            pass.set_pipeline(&self.depth_pipeline);
            let base = view.draws.len();
            for (k, &(mesh_id, material_id, instance_id)) in self.instanced_queue.iter().enumerate()
            {
                let Some(inst) = self.instances.get(instance_id as usize) else {
                    continue;
                };
                if inst.count == 0 {
                    continue;
                }
                let Some(mesh) = self.meshes.get(mesh_id as usize) else {
                    continue;
                };
                if self.materials.get(material_id as usize).is_none() {
                    continue;
                }
                // Transparent instanced entries are skipped too, exactly
                // like transparent view draws above (in the scene pass an
                // ordinary one keeps the legacy unsorted scene pipeline,
                // a custom one uses its transparent variant — both stay
                // out of this depth resolve).
                if self
                    .materials
                    .get(material_id as usize)
                    .is_some_and(|m| is_transparent(&m.def))
                {
                    continue;
                }
                // Bind velocity at the same slot the scene pass uses for this instanced entry.
                let slot = (base + k).min(VELOCITY_MAX_DRAWS.saturating_sub(1));
                pass.set_bind_group(
                    2,
                    &self.velocity_bind_group,
                    &[slot as u32 * VELOCITY_STRIDE as u32],
                );
                pass.set_bind_group(3, &inst.bind_group, &[]);
                pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..inst.count);
            }
        }

        // ---- GPU occlusion (occlusion half of the cull, knob default off) ---
        // The depth resolve the pre-pass above wrote is the occlusion source:
        // the `occlude` entry tests each draw's AABB footprint against it
        // (conservative — a draw is flagged only when every footprint pixel
        // is proven in front of it), the `cull` entry ANDs the flags into the
        // frustum test, all in one compute pass before the scene pass.
        // Same-frame depth: no latency, no camera staleness. The pre-pass drew
        // every draw directly (no records exist yet); frustum-culled draws
        // write no depth, so the resolve is pixel-identical to the
        // cull-consuming variant.
        if occlusion && !view.draws.is_empty() {
            self.cull_scratch.clear();
            for draw in view.draws.iter().take(MAX_CULL_DRAWS) {
                let (bounds, index_count) = match self.meshes.get(draw.mesh as usize) {
                    Some(mesh) => (world_bounds(&mesh.bounds, draw.model), mesh.index_count),
                    None => (Aabb::empty(), 0),
                };
                self.cull_scratch.push((bounds, index_count));
            }
            self.cull.set_compaction(compacted);
            let depth_size = (self.internal_size.width, self.internal_size.height);
            if compacted {
                let mut cull_encoder =
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("cull compute"),
                    });
                self.cull.record_with_occlusion(
                    &mut cull_encoder,
                    vp,
                    &self.cull_scratch,
                    depth_size,
                );
                queue.submit([cull_encoder.finish()]);
                compacted_list = Some(self.cull.read_compacted());
            } else {
                self.cull
                    .record_with_occlusion(&mut encoder, vp, &self.cull_scratch, depth_size);
            }
            // The scene pass consumes the compacted list: rebuild the slot map.
            cull_pos = Self::cull_slot_map(compacted_list.as_ref(), view.draws.len());
        }

        // ---- velocity + per-draw model upload --------------------------------
        // Per-draw translation velocity: the delta between this frame's and
        // the previous frame's model transforms, divided by the frame dt,
        // clamped to [`MAX_DRAW_VELOCITY`]. Draws match by index and
        // (mesh, material); a draw whose slot moved contributes zero.
        // Vertex-level animation is out of scope — water, animals and
        // skinning contribute their draw-delta velocity only.
        //
        // Per-draw model: identity model + model_on=0 for all slots by
        // default; then set model and model_on=1 for every view draw
        // (regardless of dt), so the vertex shader applies the transform.
        let dt = view.time - self.last_time;
        // Initialize every slot to zero-velocity, identity model, model_on=0.
        for slot in self.velocity_scratch.iter_mut() {
            *slot = DrawParams {
                velocity: [0.0; 4],
                model: [
                    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                ],
                model_on: [0.0; 4],
                _pad: [0.0; 40],
            };
        }
        // Set model + model_on for every draw (independent of velocity).
        // Only set model_on=1 when the model is non-identity; identity draws
        // keep model_on=0 so the shader takes the untouched `world = input.pos`
        // path byte-identically.
        for (i, draw) in view.draws.iter().enumerate().take(VELOCITY_MAX_DRAWS) {
            self.velocity_scratch[i].model = draw.model.m;
            // Compare against identity: if all 16 elements match, it's identity.
            let is_identity = draw.model.m == Mat4::IDENTITY.m;
            self.velocity_scratch[i].model_on[0] = if is_identity { 0.0 } else { 1.0 };
        }
        // Shadow draws: write each shadow draw's model into slot
        // VELOCITY_MAX_DRAWS + j. Excess shadow draws past SHADOW_MAX_DRAWS
        // are skipped (the shadow pass will skip them too). fit_shadow_matrix
        // already transforms caster bounds by model, so bounds and rendered
        // caster agree.
        for (j, shadow_draw) in view.shadow_draws.iter().enumerate().take(SHADOW_MAX_DRAWS) {
            let slot = VELOCITY_MAX_DRAWS + j;
            self.velocity_scratch[slot].model = shadow_draw.model.m;
            let is_identity = shadow_draw.model.m == Mat4::IDENTITY.m;
            self.velocity_scratch[slot].model_on[0] = if is_identity { 0.0 } else { 1.0 };
        }
        if dt > 0.0 && dt.is_finite() {
            for (i, draw) in view.draws.iter().enumerate().take(VELOCITY_MAX_DRAWS) {
                let Some(prev) = self.prev_draws.get(i) else {
                    continue;
                };
                if prev.mesh != draw.mesh || prev.material != draw.material {
                    continue;
                }
                let delta = Vec3::new(
                    draw.model.m[12] - prev.model.m[12],
                    draw.model.m[13] - prev.model.m[13],
                    draw.model.m[14] - prev.model.m[14],
                );
                let mut vel = delta / dt;
                let len = vel.length();
                if len > MAX_DRAW_VELOCITY {
                    vel = vel * (MAX_DRAW_VELOCITY / len);
                }
                self.velocity_scratch[i].velocity = [vel.x, vel.y, vel.z, dt];
            }
        }
        queue.write_buffer(
            &self.velocity_buffer,
            0,
            bytemuck::cast_slice(&self.velocity_scratch),
        );

        // Sky boundary: everything before the sky draw has run; a Sky-stage
        // pass draws under the sky and the scene.
        if let Some(t) = target {
            self.run_registered_at(
                crate::render::passes::PassStage::Sky,
                &mut encoder,
                t,
                view,
                vp,
            );
        }

        // ---- pass 2: sky then scene into the MSAA target, one pass ----------
        {
            // The sky writes no depth and draws first, so sky and scene share
            // one pass: the MSAA attachment is cleared once instead of being
            // stored and reloaded between two passes. The depth attachment is
            // discarded at the end — the post chain reads the single-sample
            // depth resolve instead, and TAA reprojects through the velocity
            // buffer, so nothing reads the MSAA depth.
            //
            // At a sample count of 1 there is no multisampled attachment to
            // resolve from (wgpu rejects a resolve target on a single-sample
            // view), so the pass renders directly into the single-sample
            // colour/velocity targets with no resolve. The MSAA textures
            // still exist (created at sample count 1) but stay unused; every
            // pipeline was already built with `count = gpu.msaa_samples`, so
            // the scene/sky pipelines match either way.
            let multisampled = self.gpu.msaa_samples > 1;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: if multisampled {
                            &self.msaa_view
                        } else {
                            &self.scene_view
                        },
                        depth_slice: None,
                        // Resolving here is what turns the multisampled scene into
                        // the HDR target the post chain reads.
                        resolve_target: if multisampled {
                            Some(&self.scene_view)
                        } else {
                            None
                        },
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.0,
                                g: 0.0,
                                b: 0.0,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: if multisampled {
                            &self.msaa_velocity_view
                        } else {
                            &self.velocity_view
                        },
                        depth_slice: None,
                        // The velocity buffer resolves alongside the colour:
                        // the clear zeroes it, and every covered pixel writes
                        // its screen-space motion vector (the sky writes
                        // zero). Always written — the colour path never reads
                        // it, so a TAA-off frame is pixel-identical either way.
                        // (At one sample the pass writes it directly, as
                        // with the colour attachment above.)
                        resolve_target: if multisampled {
                            Some(&self.velocity_view)
                        } else {
                            None
                        },
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.sky_pipeline);
            pass.set_bind_group(0, &self.sky_bind_group, &[]);
            pass.draw(0..3, 0..1);
            pass.set_bind_group(0, &self.global_bind_group, &[]);
            // The flag-off instance group for the view's own draws; the
            // instanced queue below replaces it per draw.
            pass.set_bind_group(3, &self.instance_bind_group, &[]);
            for (i, draw) in view.draws.iter().enumerate() {
                let Some(mesh) = self.meshes.get(draw.mesh as usize) else {
                    continue;
                };
                let Some(material) = self.materials.get(draw.material as usize) else {
                    continue;
                };
                // Transparent draws skip the opaque loop entirely — mesh
                // path, wind pipeline and cull-indirect consumption included
                // — and render in the sorted transparent phase after it.
                // That includes transparent draws with a valid custom
                // handle (they draw through the custom transparent pipeline
                // there, never here, so no double draw); opaque custom
                // draws are not transparent and fall through to the custom
                // branch below. Their velocity/params slot stays keyed by
                // `i` there, and the mesh table (built from all draws)
                // keeps their record unused. When no transparent draw
                // exists this never fires.
                if has_transparent && is_transparent(&material.def) {
                    continue;
                }
                // A skinned draw goes through the skinned scene pipeline
                // (the compute-output vertex buffer with the skin-record
                // layout), opaque-phase, always direct: it skips the mesh
                // path, the wind pipeline and the cull's indirect records.
                // A custom-shader handle on the material is IGNORED here —
                // the custom pipeline expects the regular vertex layout and
                // would misread the record (documented degrade, see the
                // module doc) — as is the wind flag (no wind variant exists
                // for the skinned layout).
                if mesh.skinned {
                    if mesh_armed {
                        self.mesh_report.draws_fallback += 1;
                    }
                    pass.set_pipeline(&self.scene_skinned_pipeline);
                    pass.set_bind_group(0, &self.global_bind_group, &[]);
                    pass.set_bind_group(
                        1,
                        material.bind_group.as_ref().expect("material bind group"),
                        &[],
                    );
                    pass.set_bind_group(
                        2,
                        &self.velocity_bind_group,
                        &[i as u32 * VELOCITY_STRIDE as u32],
                    );
                    pass.set_bind_group(3, &self.instance_bind_group, &[]);
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                    continue;
                }
                // A valid custom-shader handle on an opaque material draws
                // here, opaque-phase: first through the mesh path when it is
                // armed and this draw is unblocked (not wind — the mesh stage
                // mirrors the non-wind vertex math — within the table capacity
                // and carrying a mesh-data group), else through the custom
                // raster pipeline with groups 0..=3 exactly as the scene
                // pipeline binds them (globals, this material, per-draw params
                // at the original slot `i`, flag-off instance group). Either
                // way the cull's indirect records are skipped and the draw is
                // direct. (A transparent custom draw never reaches here — the
                // transparent skip above routed it to the transparent phase's
                // custom variant.) An unknown handle never reaches here
                // (`custom_pipeline_index` is `None`) and degrades to the
                // ordinary paths below.
                if let Some(custom_idx) = self.custom_pipeline_index(&material.def) {
                    let custom_mesh_entry = if mesh_frame
                        && i < meshpass::TABLE_MAX_DRAWS
                        && material.def.wind[0] <= 0.5
                    {
                        self.mesh_data_groups
                            .get(draw.mesh as usize)
                            .and_then(|o| o.as_ref())
                    } else {
                        None
                    };
                    if let (Some(mp), Some(cgp), Some(group), Some(inst_group)) = (
                        self.mesh_pass.as_ref(),
                        self.custom_shaders[custom_idx as usize]
                            .pipeline_mesh
                            .as_ref(),
                        custom_mesh_entry,
                        self.mesh_instance_bind_group.as_ref(),
                    ) {
                        pass.set_pipeline(cgp);
                        pass.set_bind_group(0, &self.global_bind_group, &[]);
                        pass.set_bind_group(
                            1,
                            material.bind_group.as_ref().expect("material bind group"),
                            &[],
                        );
                        pass.set_bind_group(
                            2,
                            &self.velocity_bind_group,
                            &[i as u32 * VELOCITY_STRIDE as u32],
                        );
                        pass.set_bind_group(3, inst_group, &[]);
                        pass.set_bind_group(
                            4,
                            mp.table_bind_group(),
                            &[i as u32 * meshpass::TABLE_STRIDE as u32],
                        );
                        pass.set_bind_group(5, group, &[]);
                        pass.draw_mesh_tasks(1, 1, 1);
                        self.mesh_report.draws_routed += 1;
                        self.mesh_report.task_workgroups += 1;
                        self.mesh_report.ran = true;
                        continue;
                    }
                    // Raster fallback: armed-but-unrouted counts as one.
                    if mesh_armed {
                        self.mesh_report.draws_fallback += 1;
                    }
                    pass.set_pipeline(&self.custom_shaders[custom_idx as usize].pipeline);
                    pass.set_bind_group(0, &self.global_bind_group, &[]);
                    pass.set_bind_group(
                        1,
                        material.bind_group.as_ref().expect("material bind group"),
                        &[],
                    );
                    pass.set_bind_group(
                        2,
                        &self.velocity_bind_group,
                        &[i as u32 * VELOCITY_STRIDE as u32],
                    );
                    pass.set_bind_group(3, &self.instance_bind_group, &[]);
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                    continue;
                }
                // The mesh path for this draw: armed, unblocked (not wind —
                // the mesh stage mirrors the non-wind vertex math), within
                // the table capacity, and carrying a mesh-data group. Every
                // blocked case stays on the raster path below.
                let entry_group =
                    if mesh_frame && i < meshpass::TABLE_MAX_DRAWS && material.def.wind[0] <= 0.5 {
                        self.mesh_data_groups
                            .get(draw.mesh as usize)
                            .and_then(|o| o.as_ref())
                    } else {
                        None
                    };
                if let (Some(mp), Some(group), Some(inst_group)) = (
                    self.mesh_pass.as_ref(),
                    entry_group,
                    self.mesh_instance_bind_group.as_ref(),
                ) {
                    pass.set_pipeline(&mp.pipeline);
                    pass.set_bind_group(
                        1,
                        material.bind_group.as_ref().expect("material bind group"),
                        &[],
                    );
                    pass.set_bind_group(
                        2,
                        &self.velocity_bind_group,
                        &[i as u32 * VELOCITY_STRIDE as u32],
                    );
                    pass.set_bind_group(3, inst_group, &[]);
                    pass.set_bind_group(
                        4,
                        mp.table_bind_group(),
                        &[i as u32 * meshpass::TABLE_STRIDE as u32],
                    );
                    pass.set_bind_group(5, group, &[]);
                    pass.draw_mesh_tasks(1, 1, 1);
                    self.mesh_report.draws_routed += 1;
                    self.mesh_report.task_workgroups += 1;
                    self.mesh_report.ran = true;
                } else {
                    if mesh_armed {
                        self.mesh_report.draws_fallback += 1;
                    }
                    // Wind-flagged draws go through the sway pipeline; every
                    // other draw keeps the untouched scene pipeline, so a frame
                    // with no wind material is byte-identical to the pre-wind
                    // path.
                    pass.set_pipeline(if material.def.wind[0] > 0.5 {
                        &self.scene_wind_pipeline
                    } else {
                        &self.scene_pipeline
                    });
                    pass.set_bind_group(
                        1,
                        material.bind_group.as_ref().expect("material bind group"),
                        &[],
                    );
                    // The per-draw velocity slot, at its 256-byte stride.
                    pass.set_bind_group(
                        2,
                        &self.velocity_bind_group,
                        &[i as u32 * VELOCITY_STRIDE as u32],
                    );
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    // On a transparent frame the cull's indirect records are
                    // not consumed (they cannot skip transparent slots), so
                    // opaque draws take the direct path below. The same
                    // bypass applies on a frame with any valid custom draw
                    // (`has_custom`) and on a frame with any skinned draw
                    // (`has_skinned`): the indirect list cannot carry the
                    // custom/skinned pipeline switch.
                    if culling
                        && !has_transparent
                        && !has_custom
                        && !has_skinned
                        && i < MAX_CULL_DRAWS
                    {
                        if compacted {
                            // Compacted: the visible draws only, each at its
                            // compacted position; culled draws issue nothing.
                            // The velocity offset above stays keyed by the source
                            // slot, exactly as the fixed-slot path keys it.
                            if let Some(&p) = cull_pos.get(i).filter(|p| **p != u32::MAX) {
                                pass.multi_draw_indexed_indirect(
                                    self.cull.compacted_args_buffer(),
                                    p as u64 * std::mem::size_of::<cull::CullArgs>() as u64,
                                    1,
                                );
                            }
                        } else {
                            pass.multi_draw_indexed_indirect(
                                self.cull.args_buffer(),
                                i as u64 * std::mem::size_of::<cull::CullArgs>() as u64,
                                1,
                            );
                        }
                    } else {
                        pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                    }
                }
            }
            // Transparent phase: after the opaque draws, back-to-front in
            // `transparent_order` (farthest first, ties by submission index),
            // through the no-depth-write transparent pipeline, always direct
            // draws. Group 3 is the flag-off instance group (a mesh-path
            // opaque draw may have replaced it); group 2 keys the velocity
            // slot by the draw's original index exactly as the opaque loop
            // does. Wind-flagged transparent draws lose their sway here —
            // they draw without wind rather than unsorted through the wind
            // pipeline (documented degrade). A transparent draw on an armed
            // mesh frame counts as a mesh fallback: the mesh path never
            // carries it. Transparent *instanced* draws are not part of this
            // phase — the instanced queue below draws them unsorted (the
            // scene pipeline for an ordinary material, the custom
            // transparent variant for a custom one); sorting instancing
            // would need per-instance sorting.
            if has_transparent {
                for &i in &transparent_order {
                    let draw = &view.draws[i];
                    let Some(mesh) = self.meshes.get(draw.mesh as usize) else {
                        continue;
                    };
                    let Some(material) = self.materials.get(draw.material as usize) else {
                        continue;
                    };
                    if mesh_armed {
                        self.mesh_report.draws_fallback += 1;
                    }
                    // Skinned transparent draws use the skinned-layout
                    // transparent variant (same depth state); a skinned
                    // mesh whose material also carries a custom handle
                    // ignores the custom pipeline here too. A non-skinned
                    // draw with a valid custom handle uses that shader's
                    // transparent variant (depth writes off, same state as
                    // `scene_transparent_pipeline`); an unknown handle
                    // (`custom_pipeline_index` is `None`) degrades to the
                    // ordinary scene transparent pipeline.
                    pass.set_pipeline(if mesh.skinned {
                        &self.scene_transparent_skinned_pipeline
                    } else if let Some(custom_idx) = self.custom_pipeline_index(&material.def) {
                        &self.custom_shaders[custom_idx as usize].pipeline_transparent
                    } else {
                        &self.scene_transparent_pipeline
                    });
                    pass.set_bind_group(
                        1,
                        material.bind_group.as_ref().expect("material bind group"),
                        &[],
                    );
                    pass.set_bind_group(
                        2,
                        &self.velocity_bind_group,
                        &[i as u32 * VELOCITY_STRIDE as u32],
                    );
                    pass.set_bind_group(3, &self.instance_bind_group, &[]);
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
            }
            // Instanced draws: appended after the view's own draws, drawn
            // through the scene pipeline with `instance_count = N`. A 0-count
            // (or out-of-range) entry is skipped — the renderer never issues
            // it. The queue clears every frame.
            let base = view.draws.len();
            for (k, &(mesh_id, material_id, instance_id)) in self.instanced_queue.iter().enumerate()
            {
                let Some(inst) = self.instances.get(instance_id as usize) else {
                    continue;
                };
                if inst.count == 0 {
                    continue;
                }
                let Some(mesh) = self.meshes.get(mesh_id as usize) else {
                    continue;
                };
                let Some(material) = self.materials.get(material_id as usize) else {
                    continue;
                };
                // A valid custom-shader handle on an instanced entry draws
                // here: through the mesh path when it is armed, this entry is
                // unblocked (not wind, within the table capacity and the
                // adapter's task-grid limit) and carrying its mesh-data and
                // instance groups — through the shader's mesh pipeline, so a
                // `std_vertex(inst, input)` vs_main's instance transform comes
                // from the mesh stage's copy of the same math — else raster
                // and direct with groups 0..=3 exactly as the scene pipeline
                // binds them (globals, this material, the per-entry velocity
                // slot, this entry's instance group). The wind check is
                // required, not cosmetic: a standard instanced entry never
                // sways, while a custom instanced material with wind on uses
                // `std_vertex_wind`, so wind custom entries must stay raster.
                // A raster entry's table record (pushed above) stays unused at
                // its slot, keeping the slots of later mesh-routed entries
                // aligned. An opaque material uses the opaque custom pipeline
                // (or its mesh variant); a transparent one uses the transparent
                // variant (depth writes off) — still unsorted in the instanced
                // phase, like every instanced draw, and never the mesh path.
                // An unknown handle never reaches here
                // (`custom_pipeline_index` is `None`) and degrades to the
                // ordinary instanced paths below.
                if let Some(custom_idx) = self.custom_pipeline_index(&material.def) {
                    let mesh_entry = mesh_frame
                        && base + k < meshpass::TABLE_MAX_DRAWS
                        && material.def.wind[0] <= 0.5
                        // The mesh pipeline is an opaque pipeline (depth
                        // writes on): a transparent entry keeps the raster
                        // transparent variant, exactly like the transparent
                        // phase, which the mesh path never carries.
                        && !is_transparent(&material.def)
                        && self.mesh_pass.as_ref().is_some_and(|mp| {
                            let rec = MeshDrawRecord {
                                vertex_count: 0,
                                index_count: mesh.index_count,
                                instance_count: inst.count,
                                pad0: 0,
                            };
                            meshpass::MeshPass::task_grid_size(&rec) <= mp.max_task_workgroups
                        });
                    let entry_group = if mesh_entry {
                        self.mesh_data_groups
                            .get(mesh_id as usize)
                            .and_then(|o| o.as_ref())
                    } else {
                        None
                    };
                    if let (Some(mp), Some(cgp), Some(group), Some(inst_group)) = (
                        self.mesh_pass.as_ref(),
                        self.custom_shaders[custom_idx as usize]
                            .pipeline_mesh
                            .as_ref(),
                        entry_group,
                        inst.mesh_bind_group.as_ref(),
                    ) {
                        pass.set_pipeline(cgp);
                        pass.set_bind_group(0, &self.global_bind_group, &[]);
                        pass.set_bind_group(
                            1,
                            material.bind_group.as_ref().expect("material bind group"),
                            &[],
                        );
                        let slot = (base + k).min(VELOCITY_MAX_DRAWS.saturating_sub(1));
                        pass.set_bind_group(
                            2,
                            &self.velocity_bind_group,
                            &[slot as u32 * VELOCITY_STRIDE as u32],
                        );
                        pass.set_bind_group(3, inst_group, &[]);
                        pass.set_bind_group(
                            4,
                            mp.table_bind_group(),
                            &[(base + k) as u32 * meshpass::TABLE_STRIDE as u32],
                        );
                        pass.set_bind_group(5, group, &[]);
                        pass.draw_mesh_tasks(1, 1, 1);
                        self.mesh_report.instanced_routed += 1;
                        self.mesh_report.task_workgroups += 1;
                        self.mesh_report.ran = true;
                        continue;
                    }
                    // Raster fallback: armed-but-unrouted counts as one.
                    if mesh_armed {
                        self.mesh_report.instanced_fallback += 1;
                    }
                    pass.set_pipeline(if is_transparent(&material.def) {
                        &self.custom_shaders[custom_idx as usize].pipeline_transparent
                    } else {
                        &self.custom_shaders[custom_idx as usize].pipeline
                    });
                    pass.set_bind_group(0, &self.global_bind_group, &[]);
                    pass.set_bind_group(
                        1,
                        material.bind_group.as_ref().expect("material bind group"),
                        &[],
                    );
                    let slot = (base + k).min(VELOCITY_MAX_DRAWS.saturating_sub(1));
                    pass.set_bind_group(
                        2,
                        &self.velocity_bind_group,
                        &[slot as u32 * VELOCITY_STRIDE as u32],
                    );
                    pass.set_bind_group(3, &inst.bind_group, &[]);
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..inst.count);
                    continue;
                }
                // The mesh path for this entry: armed, within the table
                // capacity, and within the adapter's task-grid limit (the
                // CPU-side check mirrors the task shader's formula). Blocked
                // entries stay on the raster path below.
                let mesh_entry = mesh_frame
                    && base + k < meshpass::TABLE_MAX_DRAWS
                    && self.mesh_pass.as_ref().is_some_and(|mp| {
                        let rec = MeshDrawRecord {
                            vertex_count: 0,
                            index_count: mesh.index_count,
                            instance_count: inst.count,
                            pad0: 0,
                        };
                        meshpass::MeshPass::task_grid_size(&rec) <= mp.max_task_workgroups
                    });
                let entry_group = if mesh_entry {
                    self.mesh_data_groups
                        .get(mesh_id as usize)
                        .and_then(|o| o.as_ref())
                } else {
                    None
                };
                if let (Some(mp), Some(group), Some(inst_group)) = (
                    self.mesh_pass.as_ref(),
                    entry_group,
                    inst.mesh_bind_group.as_ref(),
                ) {
                    pass.set_pipeline(&mp.pipeline);
                    pass.set_bind_group(
                        1,
                        material.bind_group.as_ref().expect("material bind group"),
                        &[],
                    );
                    let slot = (base + k).min(VELOCITY_MAX_DRAWS.saturating_sub(1));
                    pass.set_bind_group(
                        2,
                        &self.velocity_bind_group,
                        &[slot as u32 * VELOCITY_STRIDE as u32],
                    );
                    pass.set_bind_group(3, inst_group, &[]);
                    pass.set_bind_group(
                        4,
                        mp.table_bind_group(),
                        &[(base + k) as u32 * meshpass::TABLE_STRIDE as u32],
                    );
                    pass.set_bind_group(5, group, &[]);
                    pass.draw_mesh_tasks(1, 1, 1);
                    self.mesh_report.instanced_routed += 1;
                    self.mesh_report.task_workgroups += 1;
                    self.mesh_report.ran = true;
                } else {
                    if mesh_armed {
                        self.mesh_report.instanced_fallback += 1;
                    }
                    pass.set_pipeline(&self.scene_pipeline);
                    pass.set_bind_group(
                        1,
                        material.bind_group.as_ref().expect("material bind group"),
                        &[],
                    );
                    // The velocity slot: instanced draws carry no per-draw
                    // velocity (the seam has no per-instance motion), so a
                    // zeroed slot past the view's draws is bound, clamped inside
                    // the buffer.
                    let slot = (base + k).min(VELOCITY_MAX_DRAWS.saturating_sub(1));
                    pass.set_bind_group(
                        2,
                        &self.velocity_bind_group,
                        &[slot as u32 * VELOCITY_STRIDE as u32],
                    );
                    pass.set_bind_group(3, &inst.bind_group, &[]);
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..inst.count);
                }
            }
            self.instanced_queue.clear();
        }

        // Scene boundary: the MSAA scene has resolved; registered passes see
        // the lit geometry.
        if let Some(t) = target {
            self.run_registered_at(
                crate::render::passes::PassStage::Scene,
                &mut encoder,
                t,
                view,
                vp,
            );
        }

        // The post chain's input flips with the SSR/SSAO/DoF/TAA toggles;
        // rebuild the bind groups once per flip, before any pass this frame
        // reads them.
        if self.ssr_enabled != self.post_ssr_state
            || self.ssao_enabled != self.post_ssao_state
            || self.dof_enabled != self.post_dof_state
            || self.taa_enabled != self.post_taa_state
            || self.taa_bind_groups.len() != 2
        {
            self.rebuild_post_bind_group();
            self.post_ssr_state = self.ssr_enabled;
            self.post_dof_state = self.dof_enabled;
            self.post_ssao_state = self.ssao_enabled;
            self.post_taa_state = self.taa_enabled;
        }

        // ---- pass 2b: depth of field ----------------------------------------
        // Gathers over the resolved scene colour, weighted by a circle of
        // confusion from the pre-pass depth. The post chain reads this output
        // when DoF runs (see `rebuild_post_bind_group`).
        if self.dof_enabled {
            let dof_params = DoFParams {
                focus: self.dof_focus,
                aperture: self.dof_aperture,
                near: view.camera.near,
                far: view.camera.far,
                max_coc: MAX_COC,
                _pad0: 0.0,
                _pad1: 0.0,
                _pad2: 0.0,
            };
            queue.write_buffer(&self.dof_buffer, 0, bytemuck::bytes_of(&dof_params));
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dof"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.dof_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.dof_pipeline);
            pass.set_bind_group(0, &self.dof_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        // ---- pass 2c: SSAO ----------------------------------------------
        // Hemisphere-kernel occlusion from the pre-pass depth, written as
        // `scene * occlusion` into its own full-res target; the post chain
        // reads it when SSAO runs (see `rebuild_post_bind_group`).
        if self.ssao_enabled {
            let ssao_params = SsaoParams {
                radius: self.ssao_radius,
                intensity: self.ssao_intensity,
                near: view.camera.near,
                far: view.camera.far,
            };
            queue.write_buffer(&self.ssao_buffer, 0, bytemuck::bytes_of(&ssao_params));
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ssao"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.ssao_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.ssao_pipeline);
            pass.set_bind_group(0, &self.ssao_bind_group, &[]);
            pass.set_bind_group(1, &self.global_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        // ---- pass 2d: SSR ----------------------------------------------
        // View-space ray march against the pre-pass depth; reflections are
        // added to the (already occluded) scene into its own full-res target;
        // the post chain reads it when SSR runs (see `rebuild_post_bind_group`).
        if self.ssr_enabled {
            let ssr_params = SsrParams {
                steps: self.ssr_steps as f32,
                intensity: self.ssr_intensity,
                near: view.camera.near,
                far: view.camera.far,
            };
            queue.write_buffer(&self.ssr_buffer, 0, bytemuck::bytes_of(&ssr_params));
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ssr"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.ssr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.ssr_pipeline);
            pass.set_bind_group(0, &self.ssr_bind_group, &[]);
            pass.set_bind_group(1, &self.global_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        // ---- pass 2e: TAA resolve -----------------------------------------
        // Reprojects the history through the velocity buffer's motion
        // vectors (camera motion and per-draw translation alike), clamps it
        // to the current frame's 3x3 neighbourhood and accumulates with the
        // ramp weight `1 / min(frame, TAA_ACCUM_RAMP)`. Runs after the
        // DoF/SSAO/SSR flips and before the bloom bright extract, so the
        // bloom sees the resolved image. The resolve writes the `taa_view`
        // output the post chain reads and, beside it, the other history
        // slot — the ping-pong swaps every frame.
        if self.taa_enabled {
            let accumulation = 1.0 / (self.taa_frame.min(TAA_ACCUM_RAMP - 1) + 1) as f32;
            queue.write_buffer(
                &self.taa_buffer,
                0,
                bytemuck::bytes_of(&TaaParams {
                    // The resolve's texel is the internal target's; the
                    // reprojection is UV-based, so the scale cancels out.
                    resolution: [
                        self.internal_size.width as f32,
                        self.internal_size.height as f32,
                    ],
                    accumulation,
                    _pad0: 0.0,
                }),
            );
            let phase = self.taa_phase;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("taa"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.taa_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.taa_history_views[1 - phase],
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.taa_pipeline);
            pass.set_bind_group(0, &self.taa_bind_groups[phase], &[]);
            pass.draw(0..3, 0..1);
            self.taa_phase = 1 - phase;
            self.taa_frame += 1;
        }

        // Lighting boundary: the screen-space lighting effects (DoF/SSAO/SSR/
        // TAA) have run; registered passes see the accumulated screen.
        if let Some(t) = target {
            self.run_registered_at(
                crate::render::passes::PassStage::Lighting,
                &mut encoder,
                t,
                view,
                vp,
            );
        }

        // ---- pass 3: bloom + composite -------------------------------------
        {
            let post_uniform = PostUniform {
                // Unused by the post shaders (they query textureDimensions),
                // kept at the internal size for consistency.
                resolution: [
                    self.internal_size.width as f32,
                    self.internal_size.height as f32,
                ],
                exposure: self.exposure,
                bloom_threshold: self.bloom_threshold,
                bloom_intensity: self.bloom_intensity,
                vignette: self.vignette,
                desaturate: self.desaturate,
                tonemap_mode: self.tonemap_mode,
            };
            queue.write_buffer(&self.post_buffer, 0, bytemuck::bytes_of(&post_uniform));

            // Bright extract into bloom_a.
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bright"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.bloom_a_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.bright_pipeline);
                pass.set_bind_group(0, &self.post_bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
            // Separable blur, ping-ponging bloom_a <-> bloom_b: horizontal
            // (a -> b), then vertical (b -> a), repeated bloom_iterations
            // times. The vertical pass samples along y (fs_blur_v); it used
            // to re-run the horizontal kernel, which streaked instead of
            // glowing.
            for _ in 0..self.bloom_iterations {
                // Horizontal blur: bloom_a in, bloom_b out.
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("blur h"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &self.bloom_b_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_pipeline(&self.blur_pipeline);
                    pass.set_bind_group(0, &self.post_bind_bloom_a, &[]);
                    pass.draw(0..3, 0..1);
                }
                // Vertical blur: bloom_b in, bloom_a out.
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("blur v"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &self.bloom_a_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_pipeline(&self.blur_v_pipeline);
                    pass.set_bind_group(0, &self.post_bind_bloom_b, &[]);
                    pass.draw(0..3, 0..1);
                }
            }
            // Composite into the requested target — or into the intermediate
            // when the FXAA resolve runs after it. The requested target is
            // always the full surface size: at a scale below 1.0 the
            // fullscreen triangle's UV-based linear sampling upscales the
            // internal scene/bloom on the way out, so no shader change is
            // needed for the upscale.
            {
                let view_ref = if self.fxaa_enabled {
                    &self.fxaa_view
                } else {
                    target.unwrap_or_else(|| panic!("no render target for the composite pass"))
                };
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("composite"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: view_ref,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(if self.fxaa_enabled {
                    &self.composite_fxaa_pipeline
                } else {
                    &self.composite_pipeline
                });
                pass.set_bind_group(0, &self.post_bind_composite, &[]);
                pass.draw(0..3, 0..1);
            }
            // FXAA resolve: edge-antialias the composited image into the
            // final target — the one pass that always writes the full surface
            // size (its input is the internal-size intermediate; the shader's
            // texel comes from `textureDimensions`, so it antialiases at the
            // internal resolution and upscales in the same step). Flat areas
            // pass through the shader's threshold untouched, so this only
            // costs where edges exist.
            if self.fxaa_enabled {
                let final_view = target.expect("FXAA needs a render target to write");
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("fxaa"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: final_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.fxaa_pipeline);
                pass.set_bind_group(0, &self.fxaa_bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
            // Screen boundary: the whole post chain is done; registered passes
            // draw on the finished screen before the frame submits.
            if let Some(t) = target {
                self.run_registered_at(
                    crate::render::passes::PassStage::Screen,
                    &mut encoder,
                    t,
                    view,
                    vp,
                );
            }
            queue.submit([encoder.finish()]);
        }

        // Occlusion evidence: the per-draw occlusion flags read back and
        // summed after the frame submit (the copy must see the dispatches) —
        // a blocking read of at most `MAX_CULL_DRAWS` × 4 bytes, only while
        // the knob runs.
        self.culled_by_occlusion = if occlusion && !view.draws.is_empty() {
            self.cull.read_occlusion_count()
        } else {
            0
        };

        // The post-submit stages (Present, Overlay) run on their own encoder:
        // the frame encoder is finished and submitted above, and these passes
        // draw on top of the finished frame. The engine's HUD overlay is drawn
        // after all of it, by the caller (`Engine::render_view_with_overlay`).
        if !self.passes.is_empty()
            && let Some(t) = target
        {
            let mut pass_encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("plugin passes"),
            });
            self.run_registered_at(
                crate::render::passes::PassStage::Present,
                &mut pass_encoder,
                t,
                view,
                vp,
            );
            self.run_registered_at(
                crate::render::passes::PassStage::Overlay,
                &mut pass_encoder,
                t,
                view,
                vp,
            );
            queue.submit([pass_encoder.finish()]);
        }
        self.pass_frame += 1;

        // State the next frame's velocity and jitter read: the jittered
        // projection the velocity reprojection reprojects through, the frame
        // time the next dt measures against, and the draw list the next
        // per-draw delta matches.
        self.last_vp = Some(vp);
        self.last_time = view.time;
        self.prev_draws = view.draws.clone();
    }
}

/// A material slot's shared texture views, so extra materials can reuse them.
impl MaterialGpu {
    fn clone_views(&self) -> MaterialViews {
        MaterialViews {
            albedo: self.albedo_view.clone(),
            normal: self.normal_view.clone(),
            sampler: self.sampler.clone(),
        }
    }
}

struct MaterialViews {
    albedo: wgpu::TextureView,
    normal: wgpu::TextureView,
    sampler: wgpu::Sampler,
}

/// Index helper so `add_material` can find the base slot for a texture.
impl TexId {
    fn index(self) -> usize {
        TexId::ALL.iter().position(|t| *t == self).unwrap_or(0)
    }
}

/// Build a vertex from a mesh builder for untextured debug drawing.
pub fn debug_vertex(pos: Vec3, normal: Vec3) -> Vertex {
    Vertex::plain(pos, normal)
}

impl Renderer {
    /// Register a render pass. The frame path runs registered passes at their
    /// declared stage boundaries ([`Renderer::render`]: stage rank, then
    /// registration order within a stage), and a plugin can add as many as it
    /// likes. [`Renderer::run_passes`] remains for driving them directly.
    pub fn add_pass(&mut self, pass: Box<dyn crate::render::passes::RenderPass>) {
        self.passes.push(pass);
    }

    /// Run the registered passes that declare `stage`, in registration order,
    /// with a context carrying the frame's GPU resources ([`crate::render::passes::PassRender`]).
    /// The encoder is the frame's at the pre-submit boundaries; the caller
    /// supplies a dedicated one for the post-submit stages. A stage no pass
    /// declares is a no-op — the common case with no plugins, which keeps the
    /// frame byte-identical.
    fn run_registered_at(
        &mut self,
        stage: crate::render::passes::PassStage,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        view: &SceneView,
        vp: Mat4,
    ) {
        if !self.passes.iter().any(|p| p.stage() == stage) {
            return;
        }
        let device = self.gpu.device.clone();
        let queue = self.gpu.queue.clone();
        let headless = self.gpu.surface.is_none();
        let target_format = self.gpu.surface_format;
        let (w, h) = (self.size.width, self.size.height);
        let passes = &mut self.passes;
        let mut ctx = crate::render::passes::PassContext {
            time: view.time,
            frame: self.pass_frame,
            camera: view.camera,
            view_proj: vp,
            inv_view_proj: vp.inverse(),
            screen: Vec2::new(w as f32, h as f32),
            name: "frame",
            headless,
            scratch: &mut self.pass_scratch,
            render: Some(crate::render::passes::PassRender {
                device: &device,
                queue: &queue,
                encoder: &mut *encoder,
                target,
                target_format,
                width: w,
                height: h,
            }),
        };
        crate::render::passes::run_passes_at_stage(passes, stage, &mut ctx);
    }

    /// Every registered pass name, in registration order.
    pub fn pass_names(&self) -> Vec<&'static str> {
        self.passes.iter().map(|p| p.name()).collect()
    }

    /// Run every registered pass, in stage order.
    pub fn run_passes(&mut self, ctx: &mut crate::render::passes::PassContext) {
        let mut order: Vec<usize> = (0..self.passes.len()).collect();
        order.sort_by_key(|i| (self.passes[*i].stage().rank(), *i));
        for i in order {
            if self.passes[i].enabled() {
                self.passes[i].execute(ctx);
            }
        }
    }

    /// Drop every registered pass.
    pub fn clear_passes(&mut self) {
        self.passes.clear();
    }
}

/// The eight corners of an AABB, as sign combinations over min/max.
const AABB_SIGNS: [(bool, bool, bool); 8] = [
    (false, false, false),
    (true, false, false),
    (false, true, false),
    (false, false, true),
    (true, true, false),
    (true, false, true),
    (false, true, true),
    (true, true, true),
];

/// Fit the shadow map's orthographic box to the geometry that will be drawn.
///
/// The box has to do two jobs at once, and failing either one disables shadows
/// without any visible error:
///
///   * too small, and `shadow_attenuation` takes its out-of-range early return
///     for every fragment — the map is rendered perfectly and never read;
///   * too large, such as one fitted to the camera's whole far plane, and the
///     map spreads so thin that a caster is smaller than a texel and its shadow
///     disappears anyway.
///
/// Fitting to the drawn bounds hits neither. It is a free function over the
/// scene view and the mesh table so a test can assert the cover directly,
/// without a GPU.
pub fn fit_shadow_matrix(view: &SceneView, meshes: &[GpuMesh]) -> Mat4 {
    let light_dir = view.sun_dir.normalized();

    let mut lo = Vec3::new(f32::MAX, f32::MAX, f32::MAX);
    let mut hi = Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    let mut found = false;
    // Only the casters. The receivers (`view.draws`) include floors and water
    // that cannot cast; folding them into the fit spreads the map over
    // geometry whose shadows are never drawn and spends texel density the
    // casters need. Fragments outside the fitted box take the unshadowed
    // early-out in `shadow_attenuation`, which is the right answer for them.
    for draw in view.shadow_draws.iter() {
        let Some(mesh) = meshes.get(draw.mesh as usize) else {
            continue;
        };
        let b = mesh.bounds;
        if b.is_empty() {
            continue;
        }
        for &(sx, sy, sz) in &AABB_SIGNS {
            let c = Vec3::new(
                if sx { b.max.x } else { b.min.x },
                if sy { b.max.y } else { b.min.y },
                if sz { b.max.z } else { b.min.z },
            );
            let w = draw.model.transform_point4(c).xyz();
            lo = lo.min(w);
            hi = hi.max(w);
            found = true;
        }
    }

    if !found {
        // Nothing drawn: a box that cannot produce a shadow.
        return Mat4::IDENTITY;
    }

    // An orthonormal basis aligned with the light.
    let helper = if light_dir.max_component().abs() > 0.99 {
        Vec3::X
    } else {
        Vec3::Z
    };
    let light_right = helper.cross(light_dir).normalized();
    let light_up = light_dir.cross(light_right).normalized();

    let mut slo = Vec3::new(f32::MAX, f32::MAX, f32::MAX);
    let mut shi = Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &(sx, sy, sz) in &AABB_SIGNS {
        let c = Vec3::new(
            if sx { hi.x } else { lo.x },
            if sy { hi.y } else { lo.y },
            if sz { hi.z } else { lo.z },
        );
        slo = slo.min(Vec3::new(
            c.dot(light_right),
            c.dot(light_up),
            c.dot(light_dir),
        ));
        shi = shi.max(Vec3::new(
            c.dot(light_right),
            c.dot(light_up),
            c.dot(light_dir),
        ));
    }

    let centre_light = (slo + shi) * 0.5;
    let span = (shi - slo).max(Vec3::ONE) * 0.5;
    // `centre_light` is expressed in the light basis, but `look_at` takes a
    // world-space target, so it has to be transformed back. Passing the
    // light-space centre straight through points the shadow camera at an
    // arbitrary place and pushes casters off the edge of the map.
    let centre =
        light_right * centre_light.x + light_up * centre_light.y + light_dir * centre_light.z;
    // Push the light back far enough that the near plane clears every caster,
    // and pad the far plane so nothing clips out.
    let back = span.z + 1.0;
    let light_eye = centre - light_dir * back;
    let depth = span.z * 2.0 + 2.0;
    let shadow_view = Mat4::look_at(light_eye, centre, light_up);
    Mat4::ortho(-span.x, span.x, -span.y, span.y, 0.5, depth.max(1.0)) * shadow_view
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The per-draw velocity/params group is bound from the raster
    /// VERTEX/FRAGMENT stages and from the mesh pipeline's MESH stage; the
    /// MESH stage visibility is only declarable when the device enabled
    /// `EXPERIMENTAL_MESH_SHADER` — declaring it on a non-mesh device (e.g.
    /// Android/Adreno) fails bind-group-layout creation and panics renderer
    /// creation. Regression guard for the Android device run.
    #[test]
    fn velocity_layout_visibility_gates_mesh_stage_on_the_feature() {
        let base = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        assert_eq!(velocity_layout_visibility(false), base);
        assert!(!velocity_layout_visibility(false).contains(wgpu::ShaderStages::MESH));
        assert_eq!(
            velocity_layout_visibility(true),
            base | wgpu::ShaderStages::MESH
        );
    }

    #[test]
    fn uniform_blocks_match_their_wgsl_layout() {
        // Each block must be a multiple of 16 bytes and match the field count.
        // Three mat4s + camera/sun/fog/time_res + light_count/shadows_on/
        // pad3b/pad3c + prev_view_proj.
        assert_eq!(std::mem::size_of::<CameraUniform>(), 336);
        assert_eq!(std::mem::size_of::<LightBlockUniform>(), 64 + 16 * 32);
        // tint vec4 + roughness/metallic/emissive/alpha + splat_flag +
        // override_flag + 2 pads + wind vec4 (the vegetation wind hook) +
        // emissive_rgb vec4 + uv_transform vec4 (96 bytes, 16-aligned;
        // the two appended vec4s keep every earlier offset stable).
        assert_eq!(std::mem::size_of::<MaterialUniform>(), 96);
        // Four tint vec4s + uv_scale + 3 pads.
        assert_eq!(std::mem::size_of::<SplatUniform>(), 80);
        // mat4 + camera, sun, fog, time_res, zenith, horizon, ground,
        // sun_color(+intensity), size/softness/coverage/speed, exposure.
        assert_eq!(std::mem::size_of::<SkyUniform>(), 64 + 16 * 10);
        assert_eq!(std::mem::size_of::<IblUniform>(), 16);
        assert_eq!(std::mem::size_of::<PostUniform>(), 32);
        // radius + intensity + near + far.
        assert_eq!(std::mem::size_of::<SsaoParams>(), 16);
        // steps + intensity + near + far.
        assert_eq!(std::mem::size_of::<SsrParams>(), 16);
        // resolution vec2 + accumulation + pad.
        assert_eq!(std::mem::size_of::<TaaParams>(), 16);
        // The per-draw params block is vec4 + mat4x4<f32> + vec4 + padding = 256 bytes
        // (padded to match the dynamic-offset stride).
        assert_eq!(std::mem::size_of::<DrawParams>(), 256);
        assert_eq!(std::mem::size_of::<ShadowUniform>(), 64);
        for size in [
            std::mem::size_of::<CameraUniform>(),
            std::mem::size_of::<LightBlockUniform>(),
            std::mem::size_of::<MaterialUniform>(),
            std::mem::size_of::<SplatUniform>(),
            std::mem::size_of::<SkyUniform>(),
            std::mem::size_of::<IblUniform>(),
            std::mem::size_of::<PostUniform>(),
            std::mem::size_of::<SsaoParams>(),
            std::mem::size_of::<SsrParams>(),
            std::mem::size_of::<TaaParams>(),
            std::mem::size_of::<DrawParams>(),
            std::mem::size_of::<ShadowUniform>(),
        ] {
            assert_eq!(size % 16, 0, "size {size} is not 16-byte aligned");
        }
    }

    /// The override hookup defaults off; each builder marks the slots it
    /// replaces.
    #[test]
    fn material_override_flags_default_off() {
        assert!(Material::new(TexId::Rock).overrides.is_none());
        let both = Material::new(TexId::Rock)
            .override_textures()
            .overrides
            .unwrap();
        assert!(both.albedo && both.normal);
        let albedo = Material::new(TexId::Rock)
            .override_albedo()
            .overrides
            .unwrap();
        assert!(albedo.albedo && !albedo.normal);
        let normal = Material::new(TexId::Rock)
            .override_normal()
            .overrides
            .unwrap();
        assert!(!normal.albedo && normal.normal);
    }

    /// The TAA jitter translates the projection exactly in NDC: every point
    /// moves by the offset, whatever its depth — the offset is a clip-space
    /// translation scaled by `w`, not a world-space one.
    #[test]
    fn jitter_view_proj_shifts_ndc_exactly() {
        let vp = Mat4::perspective(90.0f32.to_radians(), 1.5, 0.5, 8192.0)
            * Mat4::look_at(Vec3::new(60.0, 0.0, 0.0), Vec3::ZERO, Vec3::Z);
        let (ox, oy) = (0.1, -0.05);
        let jittered = jitter_view_proj(vp, ox, oy);
        for p in [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(10.0, 20.0, 30.0),
            Vec3::new(-5.0, 1.0, -2.0),
            Vec3::new(100.0, -40.0, 5.0),
        ] {
            let a = vp.transform_point4(p);
            let b = jittered.transform_point4(p);
            assert!(
                a.w.abs() > 1e-6,
                "test point must be in front of the camera"
            );
            let dx = b.x / b.w - (a.x / a.w + ox);
            let dy = b.y / b.w - (a.y / a.w + oy);
            assert!(dx.abs() < 1e-5, "x shift {dx} at {p:?}");
            assert!(dy.abs() < 1e-5, "y shift {dy} at {p:?}");
        }
        // A zero offset is the identity on every NDC position.
        let same = jitter_view_proj(vp, 0.0, 0.0);
        for p in [Vec3::ZERO, Vec3::new(3.0, -7.0, 11.0)] {
            let a = vp.transform_point4(p);
            let b = same.transform_point4(p);
            assert!((b.x / b.w - a.x / a.w).abs() < 1e-6);
            assert!((b.y / b.w - a.y / a.w).abs() < 1e-6);
        }
    }

    /// The velocity readback's half-float decoder: the known bit patterns,
    /// the subnormal range, and the sign.
    #[test]
    fn half_to_f32_decodes_known_patterns() {
        assert_eq!(half_to_f32(0x0000), 0.0);
        assert!(half_to_f32(0x8000).is_sign_negative());
        assert_eq!(half_to_f32(0x3c00), 1.0);
        assert_eq!(half_to_f32(0xbc00), -1.0);
        assert_eq!(half_to_f32(0x3800), 0.5);
        assert_eq!(half_to_f32(0x4000), 2.0);
        assert_eq!(half_to_f32(0x6400), 1024.0);
        // The smallest subnormal and the largest: man * 2^-24.
        assert!((half_to_f32(0x0001) - 2.0f32.powi(-24)).abs() < 1e-15);
        let largest_sub = 1023.0 * 2.0f32.powi(-24);
        assert!((half_to_f32(0x03ff) - largest_sub).abs() < 1e-9);
        assert!(half_to_f32(0x7c00).is_infinite());
        assert!(half_to_f32(0x7e00).is_nan());
        // A velocity-sized value, exactly representable: 2^-6.
        assert_eq!(half_to_f32(0x2400), 0.015625);
    }

    /// The terrain splat mapping is fixed: grass→Sand (green), rock→Rock,
    /// dirt→ConcreteFloor (brown), snow→ConcreteWall (near-white), in
    /// splat_weights order.
    #[test]
    fn terrain_splat_mapping_is_the_documented_one() {
        let spec = SplatSpec::terrain(4.0);
        assert_eq!(
            spec.layers,
            [
                TexId::Sand,
                TexId::Rock,
                TexId::ConcreteFloor,
                TexId::ConcreteWall
            ]
        );
        assert_eq!(spec.tints[0], [0.35, 0.45, 0.25, 1.0]);
        assert_eq!(spec.tints[1], [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(spec.tints[2], [0.50, 0.36, 0.24, 1.0]);
        assert_eq!(spec.tints[3], [0.92, 0.94, 0.98, 1.0]);
        assert_eq!(spec.uv_scale, 4.0);
    }

    /// `Material::splat` sets the hookup; `Material::new` leaves it off.
    #[test]
    fn material_splat_builder_marks_the_hookup() {
        let plain = Material::new(TexId::Rock);
        assert_eq!(plain.splat, None);
        let splat = plain.splat(SplatSpec::terrain(1.0));
        assert_eq!(splat.splat, Some(SplatSpec::terrain(1.0)));
    }

    #[test]
    fn material_builders_clamp() {
        let m = Material::new(TexId::Rock)
            .rough(2.0)
            .metal(-1.0)
            .faded(4.0)
            .glow(0.5);
        assert_eq!(m.roughness, 1.0);
        assert_eq!(m.metallic, 0.0);
        assert_eq!(m.alpha, 1.0);
        assert_eq!(m.emissive, 0.5);
        assert_eq!(m.albedo, TexId::Rock);
    }

    #[test]
    fn texid_index_covers_every_variant() {
        for (i, id) in TexId::ALL.iter().enumerate() {
            assert_eq!(id.index(), i);
        }
    }

    #[test]
    fn point_light_payload_is_thirty_two_bytes() {
        // position vec3 + radius f32 + color vec3 + intensity f32.
        assert_eq!(std::mem::size_of::<PointLightGpu>(), 32);
        assert_eq!(std::mem::size_of::<[[f32; 8]; 16]>(), 16 * 32);
    }

    /// The SSAO noise tile is deterministic (fixed PCG32 seed) and every
    /// texel is a unit rotation vector.
    #[test]
    fn ssao_noise_tile_is_deterministic_unit_rotation() {
        let a = ssao_noise_data();
        assert_eq!(a, ssao_noise_data(), "the tile must be deterministic");
        assert_eq!(a.len(), 32, "16 texels of two components");
        for pair in a.chunks(2) {
            let len = (pair[0] * pair[0] + pair[1] * pair[1]).sqrt();
            assert!((len - 1.0).abs() < 1e-6, "unit vector, got {len}");
            assert!(pair[0].abs() <= 1.0 && pair[1].abs() <= 1.0);
        }
        // Not every texel identical — the tile must actually vary.
        assert!(a[0] != a[2] || a[1] != a[3]);
    }
}
