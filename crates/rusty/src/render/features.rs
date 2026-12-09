//! Feature negotiation: what the engine wants versus what the GPU can do.
//!
//! Every optional technology in the renderer is a [`Feature`]. At startup the
//! engine asks the adapter what it supports and records the answer in
//! [`Capabilities`]; from then on every pass asks [`FeatureGate::active`] before
//! it runs. That is how a new technology is added: declare a [`Feature`], say
//! what it needs from [`Capabilities`], and every caller degrades on its own.
//!
//! The gate also carries a user override, so a machine that supports ray
//! tracing can still be run with it off, and a machine that does not can be
//! told to try anyway and fall back at runtime.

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
    Dog,
    /// Fast approximate antialiasing.
    Fxaa,
    /// Automatic exposure adaptation.
    Exposure,
    /// GPU particle simulation.
    GpuParticles,
    /// GPU skeletal skinning, with a CPU fallback.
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
        Feature::Dog,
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
            Feature::Dog => "dof",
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
    /// a pure-CPU or pure-shader feature stays always-on.
    pub fn requires(self, caps: &Capabilities) -> bool {
        match self {
            Feature::RayTracing => caps.ray_tracing_pipelines || caps.ray_query,
            Feature::RayQuery => caps.ray_query,
            Feature::MeshShaders => caps.mesh_shaders,
            // Compute is assumed everywhere wgpu runs; the cull and the lighting
            // clusters are compute passes with no fallback needed.
            Feature::GpuCulling
            | Feature::ClusteredLighting
            | Feature::GpuParticles
            | Feature::GpuSkinning => caps.compute,
            Feature::HotReload => true,
            Feature::Physics => true,
            Feature::Audio => true,
            Feature::GltfImport => true,
            Feature::Overlay => true,
            Feature::Taa
            | Feature::Ssao
            | Feature::Ssr
            | Feature::Bloom
            | Feature::Dog
            | Feature::Fxaa
            | Feature::Exposure => true,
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

    /// True when this feature is both supported and enabled.
    pub fn active(&self, feature: Feature) -> bool {
        self.supported(feature)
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
            compute: true,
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
    fn gate_enables_what_the_hardware_supports() {
        let full = caps(true, true, true);
        let gate = FeatureGate::new(full);
        assert!(gate.active(Feature::RayTracing));
        assert!(gate.active(Feature::RayQuery));
        assert!(gate.active(Feature::MeshShaders));
        assert!(gate.active(Feature::Bloom));

        let poor = caps(false, false, false);
        let gate2 = FeatureGate::new(poor);
        assert!(!gate2.active(Feature::RayTracing));
        assert!(!gate2.active(Feature::RayQuery));
        assert!(!gate2.active(Feature::MeshShaders));
        // Pure shader features stay on regardless.
        assert!(gate2.active(Feature::Bloom));
        assert!(gate2.active(Feature::Taa));
        assert!(gate2.active(Feature::GpuParticles));
    }

    #[test]
    fn ray_tracing_falls_back_to_screen_space_reflections() {
        let gate = FeatureGate::new(caps(false, false, false));
        assert!(!gate.active(Feature::RayTracing));
        assert!(gate.active(Feature::Ssr));
        assert_eq!(gate.fallback_for(Feature::RayTracing), Some(Feature::Ssr));

        let full = FeatureGate::new(caps(true, true, true));
        assert_eq!(full.fallback_for(Feature::RayTracing), None);
    }

    #[test]
    fn set_overrides_in_both_directions() {
        let mut gate = FeatureGate::new(caps(true, true, true));
        assert!(gate.active(Feature::RayTracing));
        gate.set(Feature::RayTracing, false);
        assert!(!gate.active(Feature::RayTracing));
        assert!(gate.supported(Feature::RayTracing));
        gate.set(Feature::RayTracing, true);
        assert!(gate.active(Feature::RayTracing));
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
    fn requires_covers_every_feature() {
        let full = caps(true, true, true);
        let none = caps(false, false, false);
        for f in Feature::ALL {
            // Calling requires must not panic for any feature.
            let _ = f.requires(&full);
            let _ = f.requires(&none);
        }
    }
}
