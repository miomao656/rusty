//! Regression tests for the sorted transparent pass (plan §B6 part 1):
//! transparent materials ([`is_transparent`]) draw after the opaque pass,
//! back-to-front, through a pipeline with depth writes off.
//!
//! Geometry: the camera sits on +X looking down -X at boxes centred on the
//! X axis, so near/far boxes are concentric on screen and the centre pixels
//! are covered by every layer. Each scenario renders on a fresh renderer
//! (the `coverage_draw_model.rs` pattern) with the post chain isolated, so
//! byte equality is a meaningful assertion: with the sort, submission order
//! cannot change the frame; without it, a near transparent draw drawn first
//! wrote depth and occluded the far one.

use rusty::asset::texture::TexId;
use rusty::math::{Mat4, Vec3};
use rusty::render::backend::{Camera, Gpu};
use rusty::render::mesh::{GpuMesh, MeshBuilder};
use rusty::render::renderer::{Draw, Material, Renderer, is_transparent};

fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn offscreen_renderer(width: u32, height: u32) -> Renderer {
    let _gpu = gpu_lock();
    let gpu = Gpu::new(None, None, width, height);
    let mut renderer = Renderer::new(gpu, 64);
    renderer.ensure_offscreen();
    renderer
}

fn render(renderer: &mut Renderer, view: &rusty::render::renderer::SceneView) -> Vec<u8> {
    let target = renderer.offscreen_view();
    renderer.render(view, Some(&target));
    renderer.readback_offscreen().expect("offscreen target")
}

fn isolated(renderer: &mut Renderer) {
    renderer.taa_enabled = false;
    renderer.fxaa_enabled = false;
    renderer.dof_enabled = false;
    renderer.ssao_enabled = false;
    renderer.ssr_enabled = false;
    renderer.bloom_iterations = 0;
    renderer.bloom_intensity = 0.0;
    renderer.vignette = 0.0;
    renderer.exposure = 1.0;
}

/// Eye on +X looking down -X (yaw PI, level pitch): every box centred on the
/// X axis projects to the screen centre.
fn view_for(renderer: &mut Renderer, w: u32, h: u32) -> rusty::render::renderer::SceneView {
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(
        &mut world,
        &scene,
        &Camera::new(
            Vec3::new(80.0, 0.0, 0.0),
            std::f32::consts::PI,
            0.0,
            w as f32 / h as f32,
        ),
    );
    view.time = 0.0;
    view
}

fn add_box(renderer: &mut Renderer, half: Vec3) -> u32 {
    let mut builder = MeshBuilder::new();
    builder.box_at(Vec3::ZERO, half);
    let mesh = GpuMesh::new(&renderer.gpu.device, &builder);
    renderer.add_mesh(mesh)
}

fn opaque_mat(renderer: &mut Renderer, tint: [f32; 4]) -> u32 {
    renderer.add_material(Material::new(TexId::Rock).tinted(tint).rough(0.9))
}

fn faded_mat(renderer: &mut Renderer, tint: [f32; 4], alpha: f32) -> u32 {
    renderer.add_material(
        Material::new(TexId::Rock)
            .tinted(tint)
            .rough(0.9)
            .faded(alpha),
    )
}

/// Mean RGBA over the rectangle of half-extents (`half_x`, `half_y`) around
/// the frame centre — inside every concentric test box. The offscreen target
/// follows the swapchain format, which is BGRA on this adapter
/// (`backend.rs` default), so bytes 0/2 are blue/red: un-swizzle here so
/// callers can reason in RGBA. (Byte-equality asserts elsewhere are
/// channel-order agnostic.)
fn centre_mean(frame: &[u8], w: u32, h: u32, half_x: u32, half_y: u32) -> [f32; 4] {
    let (cx, cy) = (w as i32 / 2, h as i32 / 2);
    let mut sum = [0f64; 4];
    let mut n = 0f64;
    for y in cy - half_y as i32..=cy + half_y as i32 {
        for x in cx - half_x as i32..=cx + half_x as i32 {
            let idx = ((y as u32 * w + x as u32) * 4) as usize;
            sum[0] += frame[idx + 2] as f64;
            sum[1] += frame[idx + 1] as f64;
            sum[2] += frame[idx] as f64;
            sum[3] += frame[idx + 3] as f64;
            n += 1.0;
        }
    }
    [sum[0] / n, sum[1] / n, sum[2] / n, sum[3] / n].map(|v| v as f32)
}

#[derive(Clone, Copy, PartialEq)]
enum Layer {
    NearRed,
    FarBlue,
}

/// Near red (x=40, 40 ups from the eye) and far blue (x=0, 80 ups) faded
/// boxes in the given submission order over a dark opaque backdrop box
/// (x=-30), on a fresh renderer. The backdrop keeps the centre pixels
/// box-dominated (over the bright sky a low-alpha layer's channels wash
/// out). Materials register in the same order in every call, so params
/// buffers are identical across frames.
fn layered_frame(layers: &[Layer]) -> Vec<u8> {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let red = faded_mat(&mut renderer, [0.9, 0.15, 0.1, 1.0], 0.6);
    let blue = faded_mat(&mut renderer, [0.15, 0.2, 0.9, 1.0], 0.6);
    let backdrop_mat = opaque_mat(&mut renderer, [0.08, 0.08, 0.08, 1.0]);
    let mesh = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));
    let backdrop = add_box(&mut renderer, Vec3::new(16.0, 16.0, 16.0));
    let mut view = view_for(&mut renderer, w, h);
    view.draws.push(Draw {
        mesh: backdrop,
        material: backdrop_mat,
        model: Mat4::translation(Vec3::new(-30.0, 0.0, 0.0)),
    });
    for layer in layers {
        let (material, x) = match layer {
            Layer::NearRed => (red, 40.0),
            Layer::FarBlue => (blue, 0.0),
        };
        view.draws.push(Draw {
            mesh,
            material,
            model: Mat4::translation(Vec3::new(x, 0.0, 0.0)),
        });
    }
    render(&mut renderer, &view)
}

#[test]
fn is_transparent_matches_alpha_fields() {
    let plain = Material::new(TexId::Rock);
    assert!(!is_transparent(&plain), "default material is opaque");
    assert!(
        is_transparent(&plain.faded(0.5)),
        "faded(0.5) is transparent"
    );
    assert!(
        is_transparent(&plain.tinted([0.2, 0.4, 0.6, 0.5])),
        "tint alpha 0.5 is transparent"
    );
    assert!(
        !is_transparent(&plain.faded(1.0).tinted([0.2, 0.4, 0.6, 1.0])),
        "faded(1.0) with tint alpha 1 stays opaque"
    );
}

/// Two overlapping faded boxes blend far-then-near regardless of submission
/// order: the frames are byte-identical, and the overlap shows both layers
/// (red channel above the far-only frame, blue above the near-only frame).
/// Before the transparent pass, [near, far] drew the near box first with
/// depth writes on, so the far box failed the depth test and vanished.
#[test]
fn transparent_draws_blend_far_to_near_in_any_submission_order() {
    let (w, h) = (128u32, 96u32);
    let near_first = layered_frame(&[Layer::NearRed, Layer::FarBlue]);
    let far_first = layered_frame(&[Layer::FarBlue, Layer::NearRed]);
    assert_eq!(
        near_first, far_first,
        "submission order changed the transparent frame"
    );

    let near_only = centre_mean(&layered_frame(&[Layer::NearRed]), w, h, 4, 3);
    let far_only = centre_mean(&layered_frame(&[Layer::FarBlue]), w, h, 4, 3);
    let overlap = centre_mean(&far_first, w, h, 4, 3);
    // Sanity: the single layers really are red-dominant / blue-dominant.
    assert!(
        near_only[0] > near_only[2] + 4.0,
        "near-only is not red-dominant: {near_only:?}"
    );
    assert!(
        far_only[2] > far_only[0] + 4.0,
        "far-only is not blue-dominant: {far_only:?}"
    );
    assert!(
        overlap[0] > far_only[0] + 6.0,
        "near red missing from overlap: overlap {overlap:?} vs far-only {far_only:?}"
    );
    assert!(
        overlap[2] > near_only[2] + 6.0,
        "far blue missing from overlap: overlap {overlap:?} vs near-only {near_only:?}"
    );
}

/// A near transparent draw must not depth-occlude a farther transparent one:
/// with an opaque box behind both, adding the mid-distance blue layer (all
/// submitted near-first, the worst order) raises the centre blue channel.
/// Before the transparent pass the near red wrote depth, so the blue behind
/// it never blended.
#[test]
fn near_transparent_does_not_write_depth() {
    let (w, h) = (128u32, 96u32);

    fn scene(with_blue: bool) -> Vec<u8> {
        let (w, h) = (128u32, 96u32);
        let mut renderer = offscreen_renderer(w, h);
        isolated(&mut renderer);
        let red = faded_mat(&mut renderer, [0.9, 0.15, 0.1, 1.0], 0.5);
        let blue = faded_mat(&mut renderer, [0.15, 0.2, 0.9, 1.0], 0.5);
        let green = opaque_mat(&mut renderer, [0.15, 0.75, 0.25, 1.0]);
        let mesh = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));
        let mut view = view_for(&mut renderer, w, h);
        // Worst submission order: near, mid, far.
        view.draws.push(Draw {
            mesh,
            material: red,
            model: Mat4::translation(Vec3::new(40.0, 0.0, 0.0)),
        });
        if with_blue {
            view.draws.push(Draw {
                mesh,
                material: blue,
                model: Mat4::translation(Vec3::new(10.0, 0.0, 0.0)),
            });
        }
        view.draws.push(Draw {
            mesh,
            material: green,
            model: Mat4::translation(Vec3::new(-20.0, 0.0, 0.0)),
        });
        render(&mut renderer, &view)
    }

    let with_blue = centre_mean(&scene(true), w, h, 3, 2);
    let without_blue = centre_mean(&scene(false), w, h, 3, 2);
    assert!(
        with_blue[2] > without_blue[2] + 8.0,
        "far transparent blue was depth-occluded by the near red: \
         with {with_blue:?} vs without {without_blue:?}"
    );
}

/// An opaque-only frame is unchanged by the transparent partition: the same
/// draws on a second fresh renderer are byte-identical, and swapping the
/// submission order of two overlapping opaque boxes changes nothing (the
/// depth buffer still resolves them). Byte-identity against the pre-change
/// renderer is pinned by the verify BMP baselines (no example uses a
/// transparent material).
#[test]
fn opaque_scene_without_transparency_is_unchanged() {
    fn opaque_frame(near_first: bool) -> Vec<u8> {
        let (w, h) = (128u32, 96u32);
        let mut renderer = offscreen_renderer(w, h);
        isolated(&mut renderer);
        let red = opaque_mat(&mut renderer, [0.9, 0.2, 0.1, 1.0]);
        let blue = opaque_mat(&mut renderer, [0.15, 0.25, 0.9, 1.0]);
        let mesh = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));
        let mut view = view_for(&mut renderer, w, h);
        let near = Draw {
            mesh,
            material: red,
            model: Mat4::translation(Vec3::new(40.0, 0.0, 0.0)),
        };
        let far = Draw {
            mesh,
            material: blue,
            model: Mat4::translation(Vec3::new(0.0, 0.0, 0.0)),
        };
        if near_first {
            view.draws.push(near);
            view.draws.push(far);
        } else {
            view.draws.push(far);
            view.draws.push(near);
        }
        render(&mut renderer, &view)
    }

    let (w, h) = (128u32, 96u32);
    let a = opaque_frame(true);
    let b = opaque_frame(true);
    assert_eq!(a, b, "same opaque draws on two renderers differ");
    let swapped = opaque_frame(false);
    assert_eq!(a, swapped, "opaque submission order changed the frame");
    let centre = centre_mean(&a, w, h, 3, 2);
    assert!(
        centre[0] > centre[2] + 5.0,
        "the near opaque red does not win the centre: {centre:?}"
    );
}

/// SSAO wall frame: a large slab facing the camera, optionally with a faded
/// box floating between camera and wall (`instanced` routes it through the
/// instanced queue instead of a view draw; `ghost_opaque` makes the floating
/// box opaque — the control case that does write the depth resolve).
fn wall_frame(with_ghost: bool, instanced: bool, ssao: bool, ghost_opaque: bool) -> Vec<u8> {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    if ssao {
        renderer.ssao_enabled = true;
        renderer.ssao_radius = 48.0;
        renderer.ssao_intensity = 1.0;
    }
    let wall_mat = opaque_mat(&mut renderer, [0.7, 0.7, 0.72, 1.0]);
    let wall = add_box(&mut renderer, Vec3::new(5.0, 60.0, 40.0));
    let mut view = view_for(&mut renderer, w, h);
    view.draws.push(Draw {
        mesh: wall,
        material: wall_mat,
        model: Mat4::IDENTITY,
    });
    if with_ghost {
        let ghost_mat = if ghost_opaque {
            opaque_mat(&mut renderer, [0.9, 0.2, 0.1, 1.0])
        } else {
            faded_mat(&mut renderer, [0.9, 0.2, 0.1, 1.0], 0.5)
        };
        let ghost = add_box(&mut renderer, Vec3::new(5.0, 5.0, 5.0));
        let at = Mat4::translation(Vec3::new(55.0, 0.0, 0.0));
        if instanced {
            let handle = renderer.add_instance_transforms(&[at]);
            renderer.queue_instanced_draw(ghost, ghost_mat, handle);
        } else {
            view.draws.push(Draw {
                mesh: ghost,
                material: ghost_mat,
                model: at,
            });
        }
    }
    render(&mut renderer, &view)
}

/// Differing byte count between two frames inside the centred rectangle of
/// half-extents `half`, excluding the inner rectangle of half-extents
/// `excl` (zero on either axis disables the exclusion).
fn rect_diff_count(
    a: &[u8],
    b: &[u8],
    w: u32,
    h: u32,
    half: (i32, i32),
    excl: (i32, i32),
) -> usize {
    let (half_x, half_y) = half;
    let (excl_x, excl_y) = excl;
    let (cx, cy) = (w as i32 / 2, h as i32 / 2);
    let mut diffs = 0usize;
    for y in cy - half_y..=cy + half_y {
        for x in cx - half_x..=cx + half_x {
            if excl_x > 0 && (x - cx).abs() <= excl_x && (y - cy).abs() <= excl_y {
                continue;
            }
            let idx = ((y as u32 * w + x as u32) * 4) as usize;
            for c in 0..4 {
                if a[idx + c] != b[idx + c] {
                    diffs += 1;
                }
            }
        }
    }
    diffs
}

/// Transparent draws are skipped in the depth-resolve pre-pass: with SSAO on,
/// a faded box floating in front of the wall must not change the SSAO output
/// on the wall around it (the annulus outside its footprint is identical to
/// the wall-only frame), while the blend itself is visible. The floating box
/// is 25 ups from the eye against a wall face 75 ups away, well inside the
/// 48-up SSAO radius, so a depth-writing pre-pass would darken the annulus.
/// Differential control (same geometry, opaque box): it does write the
/// resolve, so its annulus must differ — proving the annulus can see a
/// nearer surface when one is in the depth data.
#[test]
fn transparent_draw_skipped_in_depth_pre_pass() {
    let (w, h) = (128u32, 96u32);
    let wall_ssao = wall_frame(false, false, true, false);
    let with_ghost = wall_frame(true, false, true, false);
    let with_opaque_ghost = wall_frame(true, false, true, true);

    // Control: an opaque floating box darkens the surrounding wall via SSAO.
    // (SSAO over the flat wall alone is the identity — no concave geometry —
    // so the control, not an on/off diff, is the sensitivity proof.)
    let control = rect_diff_count(&with_opaque_ghost, &wall_ssao, w, h, (34, 26), (16, 16));
    assert!(
        control > 0,
        "opaque control box made no SSAO annulus change (test would be vacuous)"
    );
    // The transparent box blends over the wall inside its footprint...
    let footprint = rect_diff_count(&with_ghost, &wall_ssao, w, h, (8, 8), (0, 0));
    assert!(
        footprint > 0,
        "the transparent box did not blend over the wall"
    );
    // ...but the wall around it is pixel-identical: it wrote no depth.
    let annulus = rect_diff_count(&with_ghost, &wall_ssao, w, h, (34, 26), (16, 16));
    assert_eq!(
        annulus, 0,
        "transparent draw changed SSAO wall pixels outside its footprint"
    );
}

/// Same skip for transparent entries of the instanced queue (looked up by
/// material id in the pre-pass): an instanced faded box in front of the SSAO
/// wall leaves the surrounding wall pixels identical.
#[test]
fn transparent_instanced_draw_skipped_in_depth_pre_pass() {
    let (w, h) = (128u32, 96u32);
    let wall_ssao = wall_frame(false, false, true, false);
    let with_ghost = wall_frame(true, true, true, false);

    let footprint = rect_diff_count(&with_ghost, &wall_ssao, w, h, (8, 8), (0, 0));
    assert!(
        footprint > 0,
        "the instanced transparent box did not blend over the wall"
    );
    let annulus = rect_diff_count(&with_ghost, &wall_ssao, w, h, (34, 26), (16, 16));
    assert_eq!(
        annulus, 0,
        "instanced transparent draw changed SSAO wall pixels outside its footprint"
    );
}
