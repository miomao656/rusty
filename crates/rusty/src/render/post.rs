//! The GPU post stack: its settings, the TAA jitter, and the pass chain.
//!
//! The chain here is a *description*, not the code path: the renderer runs
//! its own fixed sequence — the DoF resolve when [`PostSettings::dof_enabled`]
//! is on and the SSAO occlusion multiply when [`PostSettings::ssao_enabled`]
//! is on and the SSR ray march when [`PostSettings::ssr_enabled`] is on (all
//! reading a single-sample depth pre-pass, SSAO composing over the DoF output
//! and SSR over the SSAO output when they run), the temporal resolve when
//! [`PostSettings::taa_enabled`] is on (velocity reprojection with a
//! neighborhood clamp and history accumulation — the bloom sees the resolved
//! image), bright extract, the configured number of blur pairs, the
//! composite, and the FXAA resolve when [`PostSettings::fxaa_enabled`] is on
//! — and does not consume [`PostChain`]. Targets follow the convention in
//! `render/renderer.rs`: the bright extract writes the half-resolution `A`
//! target, every blur pair reads `A`, writes `B` horizontally and back to `A`
//! vertically, and the composite writes the swapchain — or the
//! full-resolution intermediate when FXAA runs, in which case the resolve is
//! the pass that writes the swapchain.

use crate::math::Vec2;

/// How the HDR scene colour is compressed into the displayable range.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Tonemap {
    /// `x / (1 + x)`: cheap, keeps highlights, washes out saturation.
    Reinhard,
    /// The Narkowicz ACES curve.
    #[default]
    ACES,
    /// A filmic shoulder curve with more contrast in the mid tones.
    Filmic,
}

impl Tonemap {
    /// The mode the composite shader branches on (`post.tonemap_mode`).
    #[must_use]
    pub const fn mode(self) -> u32 {
        match self {
            Tonemap::ACES => 0,
            Tonemap::Reinhard => 1,
            Tonemap::Filmic => 2,
        }
    }
}

/// Every knob the post stack exposes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PostSettings {
    /// Multiplier applied to the scene colour before tonemapping.
    pub exposure: f32,
    /// Luminance above which a pixel contributes to the bloom.
    pub bloom_threshold: f32,
    /// How strongly the blurred bloom is added back.
    pub bloom_intensity: f32,
    /// How many horizontal/vertical blur pairs the bloom runs.
    pub bloom_iterations: u32,
    /// Whether the temporal resolve pass runs.
    pub taa_enabled: bool,
    /// Jitter amplitude in texels for the TAA sample positions.
    pub taa_jitter: f32,
    /// Whether the screen-space ambient occlusion pass runs.
    pub ssao_enabled: bool,
    /// Sample radius in pixels.
    pub ssao_radius: f32,
    /// How strongly the occlusion term darkens the scene.
    pub ssao_intensity: f32,
    /// Whether the screen-space reflections pass runs. Off by default: the
    /// pass changes every frame it runs on, so it is opt-in until tuned.
    pub ssr_enabled: bool,
    /// Ray-march steps; fewer steps shorten the reachable reflection.
    pub ssr_steps: u32,
    /// How strongly reflections brighten the scene.
    pub ssr_intensity: f32,
    /// Whether the FXAA edge-antialiasing resolve runs after the composite.
    pub fxaa_enabled: bool,
    /// Whether depth of field runs.
    pub dof_enabled: bool,
    /// Focus distance in world units.
    pub dof_focus: f32,
    /// Circle of confusion growth per unit of distance from the focus plane.
    pub dof_aperture: f32,
    /// Vignette strength, 0 = none, 1 = fully darkened corners.
    pub vignette: f32,
    /// Desaturation toward luma, driven by the game (hurt, freeze, ...).
    pub desaturate: f32,
    /// Which tonemap curve the composite uses.
    pub tonemap: Tonemap,
}

impl Default for PostSettings {
    fn default() -> PostSettings {
        PostSettings {
            exposure: 1.0,
            bloom_threshold: 0.85,
            bloom_intensity: 0.35,
            bloom_iterations: 3,
            taa_enabled: true,
            taa_jitter: 1.0,
            ssao_enabled: true,
            ssao_radius: 16.0,
            ssao_intensity: 1.0,
            ssr_enabled: false,
            ssr_steps: 32,
            ssr_intensity: 1.0,
            fxaa_enabled: true,
            dof_enabled: false,
            dof_focus: 600.0,
            dof_aperture: 0.8,
            vignette: 0.35,
            desaturate: 0.0,
            tonemap: Tonemap::ACES,
        }
    }
}

/// Splitmix64 finaliser, used to get a different jitter per frame without
/// carrying a generator state through the renderer.
fn hash(frame: u64, salt: u64) -> f32 {
    let mut x =
        frame.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ salt.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    // The top 21 bits, mapped into 0..1; more than enough for a sub-texel
    // offset and cheap enough to call twice per frame.
    (x >> 43) as f32 / (1u32 << 21) as f32
}

/// The jitter offset for this frame's TAA sample, in NDC units.
///
/// The offset is a sub-texel jitter: one texel is `2 / scale` NDC units wide,
/// so dividing a `+-0.5` texel offset by `scale` keeps the result inside
/// `+-0.5` NDC for any resolution of at least one pixel. `scale` is the render
/// target size in pixels.
pub fn taa_jitter_offset(frame: u64, scale: Vec2) -> Vec2 {
    let sx = if scale.x > 0.0 { scale.x } else { 1.0 };
    let sy = if scale.y > 0.0 { scale.y } else { 1.0 };
    Vec2::new((hash(frame, 0x1) - 0.5) / sx, (hash(frame, 0x2) - 0.5) / sy)
}

/// What a post pass does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PostPassKind {
    /// Keep only the pixels above the bloom threshold.
    BrightExtract,
    /// Separable blur along X.
    BlurH,
    /// Separable blur along Y.
    BlurV,
    /// Resolve the jittered history into the current frame.
    TaaResolve,
    /// Screen-space ambient occlusion.
    Ssao,
    /// Screen-space reflections, the fallback for the ray-traced path.
    Ssr,
    /// Downsampled FXAA edge resolve.
    DowndoseFxaa,
    /// Circle-of-confusion depth of field.
    DepthOfField,
    /// Tonemap, vignette, desaturate and present.
    Composite,
}

/// Where a post pass writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PostTarget {
    /// The first half-resolution bloom target.
    HalfResA,
    /// The second half-resolution bloom target.
    HalfResB,
    /// A full-resolution intermediate.
    FullRes,
    /// The swapchain texture.
    Swapchain,
}

/// One pass of the chain: what to run, where it writes, and whether that
/// target is half the size of the swapchain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PostPass {
    pub kind: PostPassKind,
    pub target: PostTarget,
    pub half_res: bool,
}

/// A sequence of post passes in order, each with its target format and blur
/// direction, so the renderer can drive them without hard-coding the chain.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PostChain {
    pub passes: Vec<PostPass>,
}

impl PostChain {
    /// Build the chain for `settings`.
    ///
    /// The order is fixed: SSAO first (it needs the raw depth and normal),
    /// then SSR when on (it reflects the SSAO output, the renderer's own
    /// order), then the bloom extract and its blur pairs, then the temporal
    /// resolve, then depth of field, then FXAA, then the composite. A pass
    /// whose settings flag is off is simply absent.
    pub fn new(settings: &PostSettings) -> PostChain {
        let mut passes = Vec::new();

        if settings.ssao_enabled {
            passes.push(PostPass {
                kind: PostPassKind::Ssao,
                target: target_for(PostPassKind::Ssao),
                half_res: false,
            });
        }
        if settings.ssr_enabled {
            passes.push(PostPass {
                kind: PostPassKind::Ssr,
                target: target_for(PostPassKind::Ssr),
                half_res: false,
            });
        }

        // The extract writes A; every blur pair reads A, writes B, reads B and
        // writes A again, so the target of each kind never depends on the
        // iteration count.
        passes.push(PostPass {
            kind: PostPassKind::BrightExtract,
            target: target_for(PostPassKind::BrightExtract),
            half_res: true,
        });
        for _ in 0..settings.bloom_iterations {
            passes.push(PostPass {
                kind: PostPassKind::BlurH,
                target: target_for(PostPassKind::BlurH),
                half_res: true,
            });
            passes.push(PostPass {
                kind: PostPassKind::BlurV,
                target: target_for(PostPassKind::BlurV),
                half_res: true,
            });
        }

        if settings.taa_enabled {
            passes.push(PostPass {
                kind: PostPassKind::TaaResolve,
                target: target_for(PostPassKind::TaaResolve),
                half_res: false,
            });
        }
        if settings.dof_enabled {
            passes.push(PostPass {
                kind: PostPassKind::DepthOfField,
                target: target_for(PostPassKind::DepthOfField),
                half_res: false,
            });
        }
        if settings.fxaa_enabled {
            passes.push(PostPass {
                kind: PostPassKind::DowndoseFxaa,
                target: target_for(PostPassKind::DowndoseFxaa),
                half_res: false,
            });
        }

        passes.push(PostPass {
            kind: PostPassKind::Composite,
            target: target_for(PostPassKind::Composite),
            half_res: false,
        });

        PostChain { passes }
    }

    /// The passes in the order the renderer runs them.
    pub fn passes(&self) -> &[PostPass] {
        &self.passes
    }
}

/// The target a kind of pass always writes to.
fn target_for(kind: PostPassKind) -> PostTarget {
    match kind {
        PostPassKind::BrightExtract | PostPassKind::BlurV => PostTarget::HalfResA,
        PostPassKind::BlurH => PostTarget::HalfResB,
        PostPassKind::TaaResolve
        | PostPassKind::Ssao
        | PostPassKind::Ssr
        | PostPassKind::DowndoseFxaa
        | PostPassKind::DepthOfField => PostTarget::FullRes,
        PostPassKind::Composite => PostTarget::Swapchain,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A settings block with every optional pass switched on.
    fn full_settings() -> PostSettings {
        PostSettings {
            bloom_iterations: 3,
            taa_enabled: true,
            ssao_enabled: true,
            fxaa_enabled: true,
            dof_enabled: true,
            ..PostSettings::default()
        }
    }

    #[test]
    fn post_settings_defaults_are_sane() {
        let s = PostSettings::default();
        assert!(s.exposure > 0.0, "exposure {}", s.exposure);
        assert!(
            s.bloom_threshold > 0.0 && s.bloom_threshold < 1.0,
            "threshold {}",
            s.bloom_threshold
        );
        assert!(s.bloom_intensity >= 0.0);
        assert!(s.bloom_iterations > 0);
        assert!(s.ssao_radius > 0.0);
        assert!(s.ssr_steps > 0);
        assert!(s.ssr_intensity >= 0.0);
        assert!(s.dof_focus > 0.0);
        assert!(s.vignette >= 0.0 && s.vignette <= 1.0);
        assert_eq!(s.tonemap, Tonemap::ACES);
        assert_eq!(Tonemap::default(), Tonemap::ACES);
    }

    #[test]
    fn taa_jitter_stays_inside_ndc_and_moves_every_frame() {
        let scale = Vec2::new(1920.0, 1080.0);
        let mut previous = taa_jitter_offset(0, scale);
        for frame in 1..1000u64 {
            let j = taa_jitter_offset(frame, scale);
            assert!(j.x.abs() <= 0.5, "frame {frame} x {}", j.x);
            assert!(j.y.abs() <= 0.5, "frame {frame} y {}", j.y);
            assert!(j.x.is_finite() && j.y.is_finite());
            assert!(j != previous, "frame {frame} repeated the last jitter");
            previous = j;
        }
        // The same frame always gives the same jitter.
        assert_eq!(taa_jitter_offset(42, scale), taa_jitter_offset(42, scale));
        // A one-pixel target still stays inside +-0.5 NDC.
        let tiny = taa_jitter_offset(7, Vec2::new(1.0, 1.0));
        assert!(tiny.x.abs() <= 0.5 && tiny.y.abs() <= 0.5);
        // A degenerate scale does not produce NaN or infinity.
        let degenerate = taa_jitter_offset(7, Vec2::ZERO);
        assert!(degenerate.x.is_finite() && degenerate.y.is_finite());
    }

    /// The jitter sequence is deterministic (the same frame index always
    /// gives the same offset), sub-texel (within half a pixel of the target
    /// at any resolution) and distinct between consecutive frames — the
    /// properties the renderer's per-frame jitter and the TAA accumulation
    /// rely on.
    #[test]
    fn jitter_sequence_is_deterministic() {
        let scale = Vec2::new(96.0, 64.0);
        for frame in 0..64u64 {
            let a = taa_jitter_offset(frame, scale);
            assert_eq!(a, taa_jitter_offset(frame, scale), "frame {frame} repeats");
            // Pixel units: one NDC unit spans `scale / 2` pixels, so the
            // offset in pixels is `|j| * scale / 2` — within half a texel.
            let px_x = a.x * scale.x / 2.0;
            let px_y = a.y * scale.y / 2.0;
            assert!(px_x.abs() <= 0.5, "frame {frame} x is {px_x} px");
            assert!(px_y.abs() <= 0.5, "frame {frame} y is {px_y} px");
            if frame > 0 {
                assert_ne!(
                    a,
                    taa_jitter_offset(frame - 1, scale),
                    "consecutive frames repeat the jitter"
                );
            }
        }
    }

    #[test]
    fn post_chain_orders_the_full_settings() {
        let settings = full_settings();
        let chain = PostChain::new(&settings);
        let kinds: Vec<PostPassKind> = chain.passes().iter().map(|p| p.kind).collect();

        // SSAO comes first, then the bloom, then the resolves, then composite.
        assert_eq!(kinds[0], PostPassKind::Ssao);
        let bright = kinds
            .iter()
            .position(|k| *k == PostPassKind::BrightExtract)
            .unwrap();
        assert_eq!(bright, 1);
        // Exactly one blur h/v pair per iteration, in order, between the
        // extract and the temporal resolve.
        let taa = kinds
            .iter()
            .position(|k| *k == PostPassKind::TaaResolve)
            .unwrap();
        let blurs: Vec<PostPassKind> = kinds[bright + 1..taa]
            .iter()
            .copied()
            .filter(|k| *k == PostPassKind::BlurH || *k == PostPassKind::BlurV)
            .collect();
        assert_eq!(blurs.len(), (settings.bloom_iterations * 2) as usize);
        for i in (0..blurs.len()).step_by(2) {
            assert_eq!(blurs[i], PostPassKind::BlurH);
            assert_eq!(blurs[i + 1], PostPassKind::BlurV);
        }
        // The temporal resolve precedes the composite.
        let composite = kinds
            .iter()
            .position(|k| *k == PostPassKind::Composite)
            .unwrap();
        assert!(taa < composite);
        assert_eq!(*kinds.last().unwrap(), PostPassKind::Composite);
        // Depth of field and FXAA sit between the resolve and the composite.
        let dof = kinds
            .iter()
            .position(|k| *k == PostPassKind::DepthOfField)
            .unwrap();
        let fxaa = kinds
            .iter()
            .position(|k| *k == PostPassKind::DowndoseFxaa)
            .unwrap();
        assert!(taa < dof && dof < fxaa && fxaa < composite);
    }

    #[test]
    fn ssr_sits_after_ssao_when_enabled() {
        // The renderer runs SSR after SSAO (mirrors reflect the occluded
        // image), and the chain description follows it.
        let mut settings = full_settings();
        settings.ssr_enabled = false;
        let chain = PostChain::new(&settings);
        assert!(
            !chain.passes().iter().any(|p| p.kind == PostPassKind::Ssr),
            "a disabled SSR pass must be absent"
        );
        settings.ssr_enabled = true;
        let chain = PostChain::new(&settings);
        let kinds: Vec<PostPassKind> = chain.passes().iter().map(|p| p.kind).collect();
        let ssao = kinds.iter().position(|k| *k == PostPassKind::Ssao).unwrap();
        let ssr = kinds.iter().position(|k| *k == PostPassKind::Ssr).unwrap();
        assert!(ssr > ssao, "SSR composes over the SSAO output");
        let ssr_pass = &chain.passes()[ssr];
        assert_eq!(ssr_pass.target, PostTarget::FullRes);
        assert!(!ssr_pass.half_res);
    }

    #[test]
    fn every_pass_targets_the_target_its_kind_writes() {
        for settings in [
            full_settings(),
            PostSettings::default(),
            PostSettings {
                bloom_iterations: 0,
                taa_enabled: false,
                ssao_enabled: false,
                fxaa_enabled: false,
                dof_enabled: false,
                ..PostSettings::default()
            },
        ] {
            let chain = PostChain::new(&settings);
            assert!(!chain.passes.is_empty());
            for pass in chain.passes() {
                assert_eq!(pass.target, target_for(pass.kind), "{:?}", pass.kind);
                let half = matches!(
                    pass.kind,
                    PostPassKind::BrightExtract | PostPassKind::BlurH | PostPassKind::BlurV
                );
                assert_eq!(pass.half_res, half, "{:?}", pass.kind);
            }
            // The composite is always last and always the swapchain.
            let last = chain.passes.last().unwrap();
            assert_eq!(last.kind, PostPassKind::Composite);
            assert_eq!(last.target, PostTarget::Swapchain);
            // Only the bloom passes are half resolution.
            assert!(
                chain
                    .passes
                    .iter()
                    .all(|p| !p.half_res || p.target != PostTarget::Swapchain)
            );
        }
    }

    #[test]
    fn disabled_passes_are_absent_from_the_chain() {
        let mut settings = PostSettings {
            bloom_iterations: 1,
            taa_enabled: false,
            ssao_enabled: false,
            fxaa_enabled: false,
            dof_enabled: false,
            ..PostSettings::default()
        };
        let chain = PostChain::new(&settings);
        let kinds: Vec<PostPassKind> = chain.passes().iter().map(|p| p.kind).collect();
        assert_eq!(
            kinds,
            vec![
                PostPassKind::BrightExtract,
                PostPassKind::BlurH,
                PostPassKind::BlurV,
                PostPassKind::Composite,
            ]
        );
        // Zero iterations drops the blur entirely.
        settings.bloom_iterations = 0;
        let chain = PostChain::new(&settings);
        let kinds: Vec<PostPassKind> = chain.passes().iter().map(|p| p.kind).collect();
        assert_eq!(
            kinds,
            vec![PostPassKind::BrightExtract, PostPassKind::Composite]
        );
    }
}
