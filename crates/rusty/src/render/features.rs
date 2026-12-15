//! Feature negotiation: what the engine wants versus what the GPU can do.
//!
//! Every optional technology in the renderer is a [`Feature`]. At startup the
//! engine asks the adapter what it supports and records the answer in
//! [`Capabilities`]. [`FeatureGate::active`] then answers three questions at
//! once: does the hardware allow it ([`Feature::requires`]), does the engine
//! actually ship it ([`Feature::implemented`]), and did the user leave it on.
//! "Active" therefore always means "runs" — a technology the hardware could
//! run but the renderer has not implemented reports inactive. There is
//! no compute-only class any more: GPU skinning draws through the
//! renderer's skinned-mesh path, and GPU particles draw through the
//! quad-expansion pass (`GpuSim::expand_quads` →
//! `Renderer::add_gpu_mesh`), so for every implemented feature
//! "active" means a frame path runs it where the adapter allows.
//!
//! The gate also carries a user override, so a feature can be forced off, and
//! forced on against unsupported hardware (where [`FeatureGate::active`] then
//! reports false and [`FeatureGate::wants_but_unsupported`] says why).

use crate::engine::Capabilities;

/// One optional technology.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Feature {
    /// Ray-traced shadows and reflections through BLAS/TLAS.
    RayTracing,
    /// Ray queries from compute shaders.
    RayQuery,
    /// Mesh and task shader draws.
    MeshShaders,
    /// GPU frustum and occlusion culling into an indirect buffer.
    GpuCulling,
    /// Clustered forward lighting.
    ClusteredLighting,
    /// Temporal antialiasing.
    Taa,
    /// Screen-space ambient occlusion.
    Ssao,
    /// Screen-space reflections, the fallback for [`Feature::RayTracing`].
    Ssr,
    /// Bloom.
    Bloom,
    /// Depth of field.
    Dof,
    /// Fast approximate antialiasing.
    Fxaa,
    /// Automatic exposure adaptation.
    Exposure,
    /// GPU particle simulation: a compute pass proven slot-for-slot against
    /// the CPU particle reference, with readback to the CPU, whose
    /// state the `particles_draw` expansion pass turns into
    /// camera-facing quads the renderer draws as an ordinary mesh
    /// (`Renderer::add_gpu_mesh`, proven GPU≡CPU in
    /// `tests/coverage_gpu_particles_draw.rs`). The demo's embers use it
    /// on compute-capable devices whose adapter advertises
    /// `wgpu::Features::SHADER_INT64` — the compute shader's xorshift64
    /// emission state needs 64-bit integers, so adapters without it (e.g.
    /// Adreno Vulkan on the Android test device) keep this feature inactive and the app
    /// uses the CPU `ParticleSim` + dynamic-mesh path; its dust field and
    /// the fallback stay the CPU simulation uploaded as a dynamic mesh.
    /// Unlike GPU skinning, this feature has the extra int64 requirement.
    GpuParticles,
    /// GPU skeletal skinning: a compute pass over the bone matrices, proven
    /// component for component against the CPU [`crate::render::anim::skin`]
    /// oracle, whose output buffer the renderer also draws directly through
    /// its skinned pipelines (`Renderer::add_skinned_mesh`) with no CPU
    /// readback.
    GpuSkinning,
    /// Asset hot reloading.
    HotReload,
    /// Rigid body physics.
    Physics,
    /// Spatial audio through a real output device.
    Audio,
    /// glTF import.
    GltfImport,
    /// The diagnostic overlay and gizmos.
    Overlay,
}

impl Feature {
    /// Every feature, in a stable order.
    pub const ALL: &'static [Feature] = &[
        Feature::RayTracing,
        Feature::RayQuery,
        Feature::MeshShaders,
        Feature::GpuCulling,
        Feature::ClusteredLighting,
        Feature::Taa,
        Feature::Ssao,
        Feature::Ssr,
        Feature::Bloom,
        Feature::Dof,
        Feature::Fxaa,
        Feature::Exposure,
        Feature::GpuParticles,
        Feature::GpuSkinning,
        Feature::HotReload,
        Feature::Physics,
        Feature::Audio,
        Feature::GltfImport,
        Feature::Overlay,
    ];

    /// A stable name, used in logs and by the editor.
    pub fn name(self) -> &'static str {
        match self {
            Feature::RayTracing => "ray_tracing",
            Feature::RayQuery => "ray_query",
            Feature::MeshShaders => "mesh_shaders",
            Feature::GpuCulling => "gpu_culling",
            Feature::ClusteredLighting => "clustered_lighting",
            Feature::Taa => "taa",
            Feature::Ssao => "ssao",
            Feature::Ssr => "ssr",
            Feature::Bloom => "bloom",
            Feature::Dof => "dof",
            Feature::Fxaa => "fxaa",
            Feature::Exposure => "exposure",
            Feature::GpuParticles => "gpu_particles",
            Feature::GpuSkinning => "gpu_skinning",
            Feature::HotReload => "hot_reload",
            Feature::Physics => "physics",
            Feature::Audio => "audio",
            Feature::GltfImport => "gltf_import",
            Feature::Overlay => "overlay",
        }
    }

    /// What this feature needs from the GPU, or from the machine.
    ///
    /// A feature that needs nothing reports `true` for everything, which is how
    /// a pure-CPU or pure-shader feature stays always-on. This describes the
    /// hardware, not the engine: see [`Feature::implemented`] for what the
    /// renderer actually ships.
    pub fn requires(self, caps: &Capabilities) -> bool {
        match self {
            Feature::RayTracing => caps.ray_tracing_pipelines || caps.ray_query,
            Feature::RayQuery => caps.ray_query,
            // Mesh shaders fold in the software-rasterizer guard: a software
            // adapter advertising the feature never claims it (lavapipe's LLVM
            // aborted building the mesh pipeline, CI run 49291790666) —
            // `Capabilities::mesh_shaded` carries the fold.
            Feature::MeshShaders => caps.mesh_shaded(),
            // Compute is assumed everywhere wgpu runs; these report what the
            // hardware could do. Most of them are not implemented in the
            // renderer yet — `implemented` is what keeps the gate from
            // claiming them (GPU particles, skinning, culling and clustered
            // lighting ship; see below).
            Feature::GpuCulling | Feature::ClusteredLighting | Feature::GpuSkinning => caps.compute,
            // GPU particles additionally need 64-bit integer shaders: the
            // compute shader's xorshift64 emission state is `u64` state
            // (`shaders/particles.wgsl`), so an adapter with compute but no
            // `SHADER_INT64` (e.g. Adreno Vulkan on the Android test device) must report
            // this feature inactive and take the CPU particle path — never
            // build the pipeline and panic. GPU skinning's shader has no
            // 64-bit integers and needs only compute.
            Feature::GpuParticles => caps.compute && caps.shader_int64,
            Feature::HotReload => true,
            Feature::Physics => true,
            Feature::Audio => true,
            Feature::GltfImport => true,
            Feature::Overlay => true,
            Feature::Taa
            | Feature::Ssao
            | Feature::Ssr
            | Feature::Bloom
            | Feature::Dof
            | Feature::Fxaa
            | Feature::Exposure => true,
        }
    }

    /// Whether the engine's renderer actually ships this technology today.
    ///
    /// `requires` answers "could the hardware run it"; this answers "does the
    /// code run it". The two diverge for everything the renderer has not
    /// implemented.
    /// [`FeatureGate::active`] folds this in, so the gate never claims a
    /// technology that cannot run. Flip these to `true` as each technology
    /// ships.
    ///
    /// Both GPU-draw features have real frame paths behind
    /// "implemented": GPU skinning's output draws through the skinned
    /// pipelines, and GPU particles' expanded quads draw through
    /// `Renderer::add_gpu_mesh` (the demo's embers draw through it where the
    /// adapter advertises `SHADER_INT64` — see [`Feature::requires`]; its
    /// dust field and the fallback stay CPU-driven dynamic meshes).
    pub fn implemented(self) -> bool {
        match self {
            // What the renderer runs today: the bloom/post chain applies
            // exposure, the FXAA resolve antialiases edges, the DoF gather
            // blurs out-of-focus depth, the SSAO pass multiplies hemisphere-
            // kernel occlusion into the scene, the SSR pass ray-marches the
            // depth resolve for screen-space reflections, the TAA resolve
            // reprojects jittered history through the velocity buffer, and
            // these are real CPU-side subsystems. GPU particles and GPU
            // skinning ship on the compute foundation: both are proven
            // against their CPU references. GPU particles draw through
            // the quad-expansion pass (`GpuSim::expand_quads` →
            // `Renderer::add_gpu_mesh`, `tests/
            // coverage_gpu_particles_draw.rs`); GPU skinning's output is
            // drawn directly by the renderer's skinned pipelines
            // (`Renderer::add_skinned_mesh`, `tests/
            // coverage_gpu_skinning_draw.rs`). GPU culling ships on the same
            // foundation and is wired
            // into the frame path behind a knob that is off by default: the
            // compute pass is proven index-set-equal to the CPU frustum test
            // and pixel-identical to direct draws (`render::cull`).
            // Clustered lighting ships on the same foundation: the compute
            // pass builds per-cluster light lists proven index-set-equal to
            // the CPU cluster-grid reference, the scene shader's flag-gated
            // path replaces the 16-light forward loop behind a knob that is
            // off by default (`render::lightgrid`).
            // Ray tracing and ray queries ship on the renderer-side path
            // (`render::rt`): the frame's acceleration structures are built
            // from the draws' meshes (CPU-side BLAS/TLAS) and ray-traced
            // shadow occlusion and reflection hits are evaluated against
            // them behind a knob that is off by default — the `raytracing`
            // example's path, verified end-to-end on a Vulkan adapter (Vulkan adapter,
            // RTX 5090, driver 620.73.04, 2026-12-14). Where the adapter also
            // exposes the experimental ray-tracing-pipeline feature, the
            // `render::gpu_rt` probe traces the same rays through a wgpu
            // ray-tracing pipeline and reports counts that match the CPU path
            // exactly (verified on Vulkan adapter; `tests/coverage_rt.rs`).
            // Mesh shaders ship on the same knob pattern (`render::
            // meshpass`): the scene pass's draws go through a task+mesh
            // pipeline producing pixel-identical output to the raster
            // vertex+fragment path (pinned by `tests/coverage_mesh.rs`),
            // behind a knob that is off by default; software rasterizers
            // degrade to raster (`render::backend::software_rasterizer`).
            Feature::Bloom
            | Feature::Exposure
            | Feature::Fxaa
            | Feature::Dof
            | Feature::Ssao
            | Feature::Ssr
            | Feature::Taa
            | Feature::GpuParticles
            | Feature::GpuSkinning
            | Feature::GpuCulling
            | Feature::ClusteredLighting
            | Feature::RayTracing
            | Feature::RayQuery
            | Feature::MeshShaders => true,
            Feature::HotReload | Feature::Physics | Feature::Audio => true,
            Feature::GltfImport | Feature::Overlay => true,
        }
    }

    /// The feature this one falls back to when it is off, if any.
    pub fn fallback(self) -> Option<Feature> {
        match self {
            Feature::RayTracing => Some(Feature::Ssr),
            Feature::GpuSkinning => None,
            _ => None,
        }
    }
}

/// The negotiated set of features for one engine.
#[derive(Clone, Debug)]
pub struct FeatureGate {
    /// What the hardware and the machine allow.
    caps: Capabilities,
    /// What the user or a plugin turned on.
    enabled: Vec<Feature>,
    /// What the user or a plugin turned off.
    disabled: Vec<Feature>,
}

impl FeatureGate {
    /// Build a gate from the capabilities, with every supported feature on.
    pub fn new(caps: Capabilities) -> FeatureGate {
        let enabled: Vec<Feature> = Feature::ALL
            .iter()
            .copied()
            .filter(|f| f.requires(&caps))
            .collect();
        FeatureGate {
            caps,
            enabled,
            disabled: Vec::new(),
        }
    }

    /// The capabilities this gate was built from.
    pub fn caps(&self) -> &Capabilities {
        &self.caps
    }

    /// True when the hardware allows this feature, ignoring the user's choice.
    pub fn supported(&self, feature: Feature) -> bool {
        feature.requires(&self.caps)
    }

    /// True when this feature is both supported and enabled — and implemented
    /// by the renderer, so "active" always means "runs".
    pub fn active(&self, feature: Feature) -> bool {
        feature.implemented()
            && self.supported(feature)
            && self.enabled.contains(&feature)
            && !self.disabled.contains(&feature)
    }

    /// True when this feature is enabled but the hardware cannot run it, so a
    /// caller must use the fallback.
    pub fn wants_but_unsupported(&self, feature: Feature) -> bool {
        self.enabled.contains(&feature) && !self.supported(feature)
    }

    /// Turn a feature on or off, overriding the default.
    pub fn set(&mut self, feature: Feature, on: bool) {
        self.disabled.retain(|f| *f != feature);
        self.enabled.retain(|f| *f != feature);
        if on {
            self.enabled.push(feature);
        } else {
            self.disabled.push(feature);
        }
    }

    /// Every active feature, in stable order.
    pub fn active_list(&self) -> Vec<Feature> {
        Feature::ALL
            .iter()
            .copied()
            .filter(|f| self.active(*f))
            .collect()
    }

    /// Every feature with the reason it is off.
    pub fn report(&self) -> Vec<(Feature, bool, bool)> {
        Feature::ALL
            .iter()
            .map(|f| (*f, self.supported(*f), self.active(*f)))
            .collect()
    }

    /// The fallback a caller should use when `feature` is not active. Returns
    /// `None` when the feature is already active, so a caller never has to
    /// check both.
    pub fn fallback_for(&self, feature: Feature) -> Option<Feature> {
        if self.active(feature) {
            return None;
        }
        feature.fallback().filter(|f| self.active(*f))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caps(rt: bool, rq: bool, ms: bool) -> Capabilities {
        Capabilities {
            ray_tracing_pipelines: rt,
            ray_query: rq,
            mesh_shaders: ms,
            software_rasterizer: false,
            compute: true,
            shader_int64: true,
            texture_compression_bc: false,
            texture_compression_astc: false,
            max_texture_dimension_2d: 8192,
            max_compute_workgroup_size: crate::math::Vec3::new(256.0, 256.0, 256.0),
            adapter_name: "test".into(),
            device_type: "DiscreteGpu".into(),
            backend: "Metal".into(),
        }
    }

    #[test]
    fn gate_enables_what_the_hardware_supports_and_the_engine_ships() {
        let full = caps(true, true, true);
        let gate = FeatureGate::new(full);
        // Hardware capability is reported honestly…
        assert!(gate.supported(Feature::RayTracing));
        assert!(gate.supported(Feature::RayQuery));
        assert!(gate.supported(Feature::MeshShaders));
        // …and ray tracing and ray queries ship (the renderer-side
        // acceleration-structure path, `render::rt`), so on capable hardware
        // the gate claims them as running.
        assert!(gate.active(Feature::RayTracing));
        assert!(gate.active(Feature::RayQuery));
        // Mesh shaders ship (the task+mesh draw path, `render::meshpass`),
        // so on capable hardware the gate claims them as running too.
        assert!(gate.active(Feature::MeshShaders));
        // Bloom is implemented and needs nothing from the hardware: active.
        assert!(gate.active(Feature::Bloom));
        // So are the rest of the shipped post features.
        assert!(gate.active(Feature::Dof));
        assert!(gate.active(Feature::Ssao));
        assert!(gate.active(Feature::Ssr));
        assert!(gate.active(Feature::Taa));

        let poor = caps(false, false, false);
        let gate2 = FeatureGate::new(poor);
        assert!(!gate2.supported(Feature::RayTracing));
        assert!(!gate2.supported(Feature::RayQuery));
        assert!(!gate2.supported(Feature::MeshShaders));
        // Mesh shaders ship but need the adapter: the poor gate has none, so
        // the feature is implemented yet inactive.
        assert!(Feature::MeshShaders.implemented());
        assert!(!gate2.active(Feature::MeshShaders));
        // Implemented features stay on regardless of the hardware.
        assert!(gate2.active(Feature::Bloom));
        assert!(gate2.active(Feature::HotReload));
        // GPU particles ship and the poor gate has compute: active.
        assert!(gate2.active(Feature::GpuParticles));
        // GPU skinning ships on the compute foundation too: supported and
        // active where compute exists.
        assert!(gate2.active(Feature::GpuSkinning));
        // GPU culling ships on the compute foundation too: supported and
        // active where compute exists (the frame knob is off by default —
        // the gate reports what the engine ships, not what a frame runs).
        assert!(gate2.active(Feature::GpuCulling));
        // Clustered lighting ships on the compute foundation too: supported
        // and active where compute exists (the frame knob is off by default,
        // like culling's).
        assert!(gate2.active(Feature::ClusteredLighting));
        // TAA ships: it needs nothing from the hardware, so even the poor
        // gate reports it active.
        assert!(gate2.active(Feature::Taa));
        // SSR ships: it needs nothing from the hardware, so even the poor
        // gate reports it active.
        assert!(gate2.active(Feature::Ssr));
    }

    /// Regression (Android test device, 2026-12-15): an adapter with compute but no
    /// `SHADER_INT64` (Adreno Vulkan) must leave `GpuParticles` inactive —
    /// its compute shader's xorshift64 state is `u64` — while GPU skinning,
    /// GPU culling and clustered lighting (no 64-bit integers in their
    /// shaders) stay active on compute alone. With compute off, all four
    /// are inactive; with compute + int64, all four are active.
    #[test]
    fn gpu_particles_requires_shader_int64() {
        // The Android test device shape: compute, no SHADER_INT64.
        let mut no_int64 = caps(false, false, false);
        no_int64.shader_int64 = false;
        let gate = FeatureGate::new(no_int64);
        assert!(
            !gate.supported(Feature::GpuParticles),
            "GPU particles need SHADER_INT64: compute alone must not claim them"
        );
        assert!(!gate.active(Feature::GpuParticles));
        assert!(Feature::GpuParticles.implemented());
        assert!(gate.supported(Feature::GpuSkinning));
        assert!(gate.active(Feature::GpuSkinning));
        assert!(gate.supported(Feature::GpuCulling));
        assert!(gate.active(Feature::GpuCulling));
        assert!(gate.supported(Feature::ClusteredLighting));
        assert!(gate.active(Feature::ClusteredLighting));
        assert!(!gate.active_list().contains(&Feature::GpuParticles));

        // No compute at all: all four compute features are inactive,
        // int64 or not.
        let mut no_compute = caps(false, false, false);
        no_compute.compute = false;
        let gate = FeatureGate::new(no_compute);
        for f in [
            Feature::GpuParticles,
            Feature::GpuSkinning,
            Feature::GpuCulling,
            Feature::ClusteredLighting,
        ] {
            assert!(!gate.supported(f), "{f:?} needs compute");
            assert!(!gate.active(f), "{f:?} needs compute");
        }

        // Compute + SHADER_INT64: GPU particles join the other three.
        let capable = caps(false, false, false);
        assert!(capable.compute && capable.shader_int64);
        let gate = FeatureGate::new(capable);
        assert!(gate.supported(Feature::GpuParticles));
        assert!(gate.active(Feature::GpuParticles));
    }

    #[test]
    fn the_ssr_fallback_wakes_up_with_ssr_shipped() {
        // RayTracing names Ssr as its fallback. SSR is implemented, so where
        // RayTracing is not active (no adapter support here) `fallback_for`
        // resolves it to Ssr; where RayTracing is active the fallback is not
        // needed and resolves to None.
        let gate = FeatureGate::new(caps(false, false, false));
        assert!(!gate.active(Feature::RayTracing));
        assert!(gate.active(Feature::Ssr));
        assert_eq!(gate.fallback_for(Feature::RayTracing), Some(Feature::Ssr));
        let full = FeatureGate::new(caps(true, true, true));
        assert!(full.active(Feature::RayTracing));
        assert_eq!(full.fallback_for(Feature::RayTracing), None);
        // The wiring itself: with a hypothetical active fallback the chain
        // resolves, which is what `fallback` declares.
        assert_eq!(Feature::RayTracing.fallback(), Some(Feature::Ssr));
    }

    #[test]
    fn set_overrides_in_both_directions() {
        let mut gate = FeatureGate::new(caps(true, true, true));
        // Bloom is implemented and supported: on by default, off by request.
        assert!(gate.active(Feature::Bloom));
        gate.set(Feature::Bloom, false);
        assert!(!gate.active(Feature::Bloom));
        assert!(gate.supported(Feature::Bloom));
        gate.set(Feature::Bloom, true);
        assert!(gate.active(Feature::Bloom));
        // Ray tracing ships, so on capable hardware it toggles in both
        // directions like any implemented feature.
        gate.set(Feature::RayTracing, true);
        assert!(gate.active(Feature::RayTracing));
        gate.set(Feature::RayTracing, false);
        assert!(!gate.active(Feature::RayTracing));
        // Mesh shaders ship, so on capable hardware they toggle in both
        // directions like any implemented feature.
        gate.set(Feature::MeshShaders, true);
        assert!(gate.active(Feature::MeshShaders));
        gate.set(Feature::MeshShaders, false);
        assert!(!gate.active(Feature::MeshShaders));
    }

    #[test]
    fn a_feature_can_be_requested_without_support() {
        let mut gate = FeatureGate::new(caps(false, false, false));
        gate.set(Feature::MeshShaders, true);
        assert!(gate.wants_but_unsupported(Feature::MeshShaders));
        assert!(!gate.active(Feature::MeshShaders));
        assert!(!gate.supported(Feature::MeshShaders));
    }

    #[test]
    fn report_and_active_list_are_stable() {
        let gate = FeatureGate::new(caps(true, false, true));
        let report = gate.report();
        assert_eq!(report.len(), Feature::ALL.len());
        let active = gate.active_list();
        assert!(!active.is_empty());
        for f in &active {
            assert!(gate.active(*f));
        }
        // The list follows Feature::ALL's order.
        let mut expected: Vec<Feature> = Feature::ALL
            .iter()
            .copied()
            .filter(|f| gate.active(*f))
            .collect();
        expected.sort_by_key(|f| Feature::ALL.iter().position(|g| g == f).unwrap());
        assert_eq!(active, expected);
    }

    #[test]
    fn every_feature_has_a_name() {
        let mut seen = std::collections::HashSet::new();
        for f in Feature::ALL {
            let n = f.name();
            assert!(!n.is_empty());
            assert!(seen.insert(n), "duplicate name {n}");
        }
        assert_eq!(seen.len(), Feature::ALL.len());
    }

    #[test]
    fn gpu_particles_and_skinning_are_implemented_with_frame_paths() {
        // B2 honesty gate, final form: no feature is compute-only any
        // more. GPU skinning draws through the skinned pipelines and
        // GPU particles draw through the quad-expansion pass into
        // `Renderer::add_gpu_mesh`, so "implemented/active" means the
        // same frame-path contract for both (the `compute_only()`
        // predicate is gone — there is no narrower meaning left).
        // Both compute features are implemented, need compute, have no
        // fallback, and are active on a compute-capable gate.
        let mut no_compute = caps(false, false, false);
        no_compute.compute = false;
        let gate = FeatureGate::new(caps(false, false, false));
        let dry = FeatureGate::new(no_compute);
        for f in [Feature::GpuParticles, Feature::GpuSkinning] {
            assert!(Feature::ALL.contains(&f));
            assert!(f.implemented(), "{f:?}");
            assert!(f.requires(gate.caps()), "{f:?} requires compute caps");
            assert!(gate.active(f), "{f:?} active with compute");
            assert_eq!(f.fallback(), None, "{f:?}");
            assert!(!dry.active(f), "{f:?} inactive without compute");
            assert!(f.implemented(), "{f:?} stays implemented sans compute");
        }
    }

    #[test]
    fn requires_covers_every_feature() {
        let full = caps(true, true, true);
        let none = caps(false, false, false);
        for f in Feature::ALL {
            // Calling requires must not panic for any feature.
            let _ = f.requires(&full);
            let _ = f.requires(&none);
        }
    }

    #[test]
    fn ray_tracing_ships_but_stays_inactive_without_support() {
        // The Metal Mac case: the renderer ships the path (implemented),
        // the adapter has no ray tracing (unsupported), so the gate reports
        // it inactive — and forcing it on moves the user's choice without
        // ever claiming it runs.
        let poor = FeatureGate::new(caps(false, false, false));
        assert!(Feature::RayTracing.implemented());
        assert!(Feature::RayQuery.implemented());
        assert!(!poor.supported(Feature::RayTracing));
        assert!(!poor.supported(Feature::RayQuery));
        assert!(!poor.active(Feature::RayTracing));
        assert!(!poor.active(Feature::RayQuery));
        let mut forced = FeatureGate::new(caps(false, false, false));
        forced.set(Feature::RayTracing, true);
        assert!(forced.wants_but_unsupported(Feature::RayTracing));
        assert!(!forced.active(Feature::RayTracing));
        // The fallback chain still resolves on unsupported hardware.
        assert_eq!(forced.fallback_for(Feature::RayTracing), Some(Feature::Ssr));
    }
}
