//! Cascaded shadow maps: the atlas layout for the cascade layers and the
//! per-cascade light view-projection builder.

use crate::math::{Mat4, Vec3};
use crate::render::camera::{Cascades, cascade_light_view_proj};

/// Tunables for the cascaded shadow pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowSettings {
    /// Number of cascades, clamped to 1..=4 by the atlas.
    pub cascades: usize,
    /// Edge length of one cascade layer in texels.
    pub resolution: u32,
    /// Constant depth bias, in NDC depth units.
    pub bias: f32,
    /// Bias along the shading normal, in world units.
    pub normal_bias: f32,
    /// Fraction of the far split over which shadows fade out.
    pub distance_fade: f32,
}

impl Default for ShadowSettings {
    fn default() -> ShadowSettings {
        ShadowSettings {
            cascades: 4,
            resolution: 2048,
            bias: 0.0015,
            normal_bias: 0.05,
            distance_fade: 0.15,
        }
    }
}

/// The shadow atlas: one texture holding every cascade layer side by side.
/// Layers are full-height tiles of half the cascade resolution, so four
/// cascades at 2048 pack into a 4096 x 2048 atlas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowAtlas {
    pub width: u32,
    pub height: u32,
    pub layers: usize,
}

impl ShadowAtlas {
    /// Build the atlas layout for a settings block.
    pub fn new(settings: &ShadowSettings) -> ShadowAtlas {
        let layers = settings.cascades.clamp(1, 4);
        let res = settings.resolution.max(1);
        // Two layers per resolution step keeps the atlas square-ish: each layer
        // is res/2 wide and res tall.
        let width = res * (layers.max(2) as u32 / 2);
        ShadowAtlas {
            width,
            height: res,
            layers,
        }
    }

    /// The (x, y, w, h) of cascade layer `layer` inside the atlas. Layers are
    /// laid out left to right in equal-width strips.
    pub fn layer_viewport(&self, layer: usize) -> (u32, u32, u32, u32) {
        let layer = layer.min(self.layers.saturating_sub(1));
        let w = self.width / self.layers.max(1) as u32;
        (layer as u32 * w, 0, w, self.height)
    }
}

/// Build the light view-projection for one cascade, re-deriving the box from
/// the stored cascade view so a different `light_dir` can rebuild the matrix
/// without extra state. `light_dir` is the direction the light travels.
pub fn cascade_view_proj(cascades: &Cascades, layer: usize, light_dir: Vec3) -> Mat4 {
    let layer = layer.min(cascades.views.len() - 1);
    let stored = cascades.views[layer];
    let light_dir = if light_dir.length_sq() > 1e-8 {
        light_dir.normalized()
    } else {
        Vec3::Z
    };
    // The stored view is ortho * view, and the view maps light_dir to -Z. The
    // ortho then scales that axis by -2/span, so the z extent of the transformed
    // direction recovers the span; any world direction perpendicular to
    // light_dir lands in the ortho's x/y axes and is scaled by 1/radius.
    let dir = stored.transform_dir(light_dir);
    let span = 2.0 / dir.z.abs().max(1e-8);
    let side = if light_dir.cross(Vec3::X).length_sq() > 1e-6 {
        light_dir.cross(Vec3::X).normalized()
    } else {
        light_dir.cross(Vec3::Y).normalized()
    };
    let radius = 1.0 / stored.transform_dir(side).length().max(1e-8);
    cascade_light_view_proj(cascades.focus, light_dir, radius, span)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atlas_layout_packs_four_cascades() {
        let settings = ShadowSettings {
            cascades: 4,
            resolution: 2048,
            ..Default::default()
        };
        let atlas = ShadowAtlas::new(&settings);
        assert_eq!((atlas.width, atlas.height, atlas.layers), (4096, 2048, 4));
        // Layer 2 is the third of four equal vertical strips.
        assert_eq!(atlas.layer_viewport(2), (2048, 0, 1024, 2048));
        // Every layer tiles the atlas exactly.
        for i in 0..atlas.layers {
            let (x, y, w, h) = atlas.layer_viewport(i);
            assert_eq!(y, 0);
            assert_eq!(x, i as u32 * 1024);
            assert_eq!((w, h), (1024, 2048));
        }
    }

    #[test]
    fn cascade_view_proj_points_the_light_and_centres_the_focus() {
        let focus = Vec3::new(0.0, 0.0, 64.0);
        let light_dir = Vec3::new(-1.0, -1.0, -1.0).normalized();
        let c = Cascades::new(4, 1.0, 1000.0, light_dir, focus, 500.0);
        let vp = cascade_view_proj(&c, 2, light_dir);
        // The light direction maps to -Z in light space. The ortho scales the
        // direction, so compare its normalised direction.
        let dir = vp.transform_dir(light_dir);
        assert!(dir.length() > 1e-8, "light dir collapsed to {dir:?}");
        let dir = dir / dir.length();
        assert!(
            (dir - Vec3::Z * -1.0).length() < 1e-3,
            "light dir maps to {dir:?}"
        );
        // The focus point maps to the centre of the NDC cube.
        let ndc = vp.transform_point(focus);
        assert!(
            ndc.x.abs() < 1e-3 && ndc.y.abs() < 1e-3 && ndc.z.abs() < 1e-3,
            "focus at {ndc:?}"
        );
    }
}
