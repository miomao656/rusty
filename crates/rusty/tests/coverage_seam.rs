//! Coverage: the two render seams the imported-content lane needs — a
//! per-material texture override (bytes in, replacing the TexId array slot)
//! and the vertex-colour attribute (default white, multiplied into albedo).
//! Each seam is asserted against the path it replaces, and the white-default
//! control proves the added vertex attribute leaves every existing draw
//! byte-identical.
//!
//! Frames come from [`Renderer::render_offscreen`], which restarts the TAA
//! accumulation on every call — two calls over a static scene are
//! byte-identical (the parity `coverage_offscreen.rs` enforces), so one
//! renderer serves every comparison in a test.

use rusty::asset::server::AssetServer;
use rusty::asset::texture::{TexId, TextureData};
use rusty::ecs::World;
use rusty::math::{Mat4, Vec3};
use rusty::render::backend::{Camera, Gpu};
use rusty::render::mesh::{GpuMesh, MeshBuilder, Vertex};
use rusty::render::renderer::{Draw, Material, Renderer};
use rusty::scene::SceneGraph;

/// Serialise GPU device creation across this test binary (the lavapipe
/// workaround `coverage_render.rs` documents).
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A renderer with no swapchain: offscreen at `width` x `height`.
fn offscreen_renderer(width: u32, height: u32) -> Renderer {
    let _gpu = gpu_lock();
    let gpu = Gpu::new(None, None, width, height);
    let mut renderer = Renderer::new(gpu, 64);
    renderer.ensure_offscreen();
    renderer
}

/// A camera looking back at the origin from +X, so a YZ-plane quad is in
/// frame. At yaw π the camera's right vector is `(0, -1, 0)`: screen-right
/// is world -Y, screen-up is world +Z. The field of view is 90°, so at the
/// 60-unit distance a 64-unit quad spans roughly pixels 30..98 of a
/// 128-wide frame — crops stay inside that span.
fn facing_camera(width: f32, height: f32) -> Camera {
    Camera::new(
        Vec3::new(60.0, 0.0, 0.0),
        std::f32::consts::PI,
        0.0,
        width / height,
    )
}

/// A 64-unit quad in the YZ plane at the origin, facing +X (the camera
/// side), uv 0..1 across it. It overfills a framed 128x128 shot, so central
/// crops are guaranteed to land on the quad. `make` builds each corner
/// vertex from its (y, z) position and uv.
fn quad(renderer: &mut Renderer, make: impl Fn(f32, f32, [f32; 2]) -> Vertex) -> u32 {
    let mut mb = MeshBuilder::new();
    let corner = |y: f32, z: f32, uv: [f32; 2]| make(y, z, uv);
    mb.quad(
        corner(-32.0, -32.0, [0.0, 0.0]),
        corner(32.0, -32.0, [1.0, 0.0]),
        corner(32.0, 32.0, [1.0, 1.0]),
        corner(-32.0, 32.0, [0.0, 1.0]),
    );
    let mesh = GpuMesh::new(&renderer.gpu.device, &mb);
    renderer.add_mesh(mesh)
}

/// One frame of `mesh` under `material`, as RGBA8 bytes.
fn quad_frame(
    renderer: &mut Renderer,
    world: &mut World,
    scene: &SceneGraph,
    mesh: u32,
    material: u32,
    w: u32,
    h: u32,
) -> Vec<u8> {
    let mut view = renderer.scene_view(world, scene, &facing_camera(w as f32, h as f32));
    view.draws.push(Draw {
        mesh,
        material,
        model: Mat4::IDENTITY,
    });
    view.time = 0.0;
    renderer.render_offscreen(&view, (w, h))
}

/// Mean (R, G, B) of an RGBA8 crop: rows `y0..y0+ch`, columns `x0..x0+cw`,
/// of a `w`-wide, row-major, top-first buffer.
fn channel_means(bytes: &[u8], w: u32, x0: u32, y0: u32, cw: u32, ch: u32) -> (f64, f64, f64) {
    let mut sr = 0u64;
    let mut sg = 0u64;
    let mut sb = 0u64;
    let mut n = 0u64;
    for y in y0..y0 + ch {
        for x in x0..x0 + cw {
            let i = ((y * w + x) * 4) as usize;
            sr += bytes[i] as u64;
            sg += bytes[i + 1] as u64;
            sb += bytes[i + 2] as u64;
            n += 1;
        }
    }
    let n = n as f64;
    (sr as f64 / n, sg as f64 / n, sb as f64 / n)
}

/// Mean byte value of a readback buffer.
fn mean_byte(bytes: &[u8]) -> f64 {
    bytes.iter().map(|b| *b as f64).sum::<f64>() / bytes.len() as f64
}

/// Seam A: a per-material texture override replaces the TexId slot. The
/// pattern arrives through the bytes-texture seam (`add_bytes_texture`); the
/// overridden material renders blue-dominant where the same mesh without the
/// override renders the TexId default, and a def whose override hookup was
/// registered through plain `add_material` degrades to the TexId path
/// byte-identically.
#[test]
fn material_texture_override_replaces_texid_slot() {
    let (w, h) = (128u32, 128u32);
    let mut renderer = offscreen_renderer(w, h);
    let mesh = quad(&mut renderer, |y, z, uv| {
        Vertex::colored(
            Vec3::new(0.0, y, z),
            Vec3::X,
            uv,
            Vec3::Y,
            [1.0, 1.0, 1.0, 1.0],
        )
    });

    // The pattern: a blue/black checkerboard through the bytes-texture seam.
    let mut assets = AssetServer::new();
    let mut rgba = vec![0u8; 8 * 8 * 4];
    for (i, px) in rgba.chunks_mut(4).enumerate() {
        if (i / 8 + i % 8) % 2 == 0 {
            px.copy_from_slice(&[0, 0, 255, 255]);
        }
    }
    let handle = assets.add_bytes_texture(
        "override",
        TextureData {
            width: 8,
            height: 8,
            rgba: rgba.clone(),
            has_alpha: false,
            srgb: true,
        },
    );
    let data = assets.texture(handle).expect("bytes texture resolves");
    assert_eq!(
        data.rgba, rgba,
        "the seam hands the caller's bytes back verbatim"
    );

    let plain = renderer.add_material(Material::new(TexId::Rock).rough(1.0));
    let overridden = renderer.add_material_override(
        Material::new(TexId::Rock).rough(1.0).override_textures(),
        Some((&data.rgba, data.width, data.height)),
        None,
    );
    let degraded = renderer.add_material(Material::new(TexId::Rock).rough(1.0).override_textures());

    let mut world = World::new();
    let scene = SceneGraph::new();
    let override_frame = quad_frame(&mut renderer, &mut world, &scene, mesh, overridden, w, h);
    let plain_frame = quad_frame(&mut renderer, &mut world, &scene, mesh, plain, w, h);
    let degraded_frame = quad_frame(&mut renderer, &mut world, &scene, mesh, degraded, w, h);

    // The override replaces the slot: the frame is blue-dominant ...
    let (r, g, b) = channel_means(&override_frame, w, 40, 40, 48, 48);
    assert!(
        b - r > 20.0 && b - g > 20.0,
        "override frame is not blue-dominant: r={r} g={g} b={b}"
    );
    // ... and the same mesh without the override renders the TexId default:
    // not blue-dominant, and a different frame.
    let (pr, pg, pb) = channel_means(&plain_frame, w, 40, 40, 48, 48);
    assert!(
        pb - pr < 20.0 && pb - pg < 20.0,
        "TexId-default frame is blue-dominant: r={pr} g={pg} b={pb}"
    );
    assert!(
        (mean_byte(&override_frame) - mean_byte(&plain_frame)).abs() > 5.0,
        "override and TexId-default frames are indistinguishable"
    );
    // A def whose override hookup was registered through plain add_material
    // degrades to the TexId path — byte-identical to the plain frame.
    assert_eq!(
        degraded_frame, plain_frame,
        "plain add_material must ignore the override hookup"
    );
}

/// Seam B: per-vertex colours tint the albedo — a red/green half-quads mesh
/// renders red on its left half and green on its right — and the white
/// default is the identity: a white-coloured quad is byte-identical to the
/// same quad built without the attribute at all.
#[test]
fn vertex_colors_tint_albedo_and_white_is_identity() {
    let (w, h) = (128u32, 128u32);
    let mut renderer = offscreen_renderer(w, h);
    // Two flat halves: the left (y < 0, screen-left) red, the right green.
    let mut mb = MeshBuilder::new();
    let mut half = |y0: f32, y1: f32, color: [f32; 4]| {
        let corner = |y: f32, z: f32, uv: [f32; 2]| {
            Vertex::colored(Vec3::new(0.0, y, z), Vec3::X, uv, Vec3::Y, color)
        };
        mb.quad(
            corner(y0, -32.0, [0.0, 0.0]),
            corner(y1, -32.0, [1.0, 0.0]),
            corner(y1, 32.0, [1.0, 1.0]),
            corner(y0, 32.0, [0.0, 1.0]),
        );
    };
    half(-32.0, 0.0, [1.0, 0.0, 0.0, 1.0]);
    half(0.0, 32.0, [0.0, 1.0, 0.0, 1.0]);
    let tinted_mesh = GpuMesh::new(&renderer.gpu.device, &mb);
    let tinted = renderer.add_mesh(tinted_mesh);

    let white = quad(&mut renderer, |y, z, uv| {
        Vertex::colored(
            Vec3::new(0.0, y, z),
            Vec3::X,
            uv,
            Vec3::Y,
            [1.0, 1.0, 1.0, 1.0],
        )
    });
    // The control: the same quad through the pre-existing constructor, whose
    // colour defaults to white — identical in every field except the one the
    // seam added. (`Vertex::plain` would not do: it zeroes uv and tangent by
    // design, so it is a different mesh, not a white one.)
    let plain = quad(&mut renderer, |y, z, uv| {
        Vertex::new(Vec3::new(0.0, y, z), Vec3::X, uv, Vec3::Y)
    });
    let material = renderer.add_material(Material::new(TexId::Rock).rough(1.0));

    let mut world = World::new();
    let scene = SceneGraph::new();
    let tinted_frame = quad_frame(&mut renderer, &mut world, &scene, tinted, material, w, h);
    // Screen-left is world -Y (the red half), screen-right is world +Y
    // (the green half); both crops sit well inside the quad's screen span.
    let (lr, lg, lb) = channel_means(&tinted_frame, w, 36, 44, 24, 40);
    let (rr, rg, rb) = channel_means(&tinted_frame, w, 68, 44, 24, 40);
    assert!(
        lr - lg > 20.0 && lr - lb > 20.0,
        "screen-left half is not red: r={lr} g={lg} b={lb}"
    );
    assert!(
        rg - rr > 20.0 && rg - rb > 20.0,
        "screen-right half is not green: r={rr} g={rg} b={rb}"
    );

    let white_frame = quad_frame(&mut renderer, &mut world, &scene, white, material, w, h);
    let plain_frame = quad_frame(&mut renderer, &mut world, &scene, plain, material, w, h);
    assert_eq!(
        white_frame, plain_frame,
        "white vertex colours must be byte-identical to the default attribute"
    );
}
