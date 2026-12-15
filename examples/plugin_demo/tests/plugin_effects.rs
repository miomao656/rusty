//! In-process tests for the plugin seam as `plugin_demo` exercises it:
//! the registrations reach the engine's registries and run, and a plugin
//! that panics in `build` behaves the way the seam documents.
//!
//! Every test here builds an `Engine`, so construction is serialised — the
//! suite runs under `RUST_TEST_THREADS=1` like the rest of the workspace.

use plugin_demo::{
    CUSTOM_SHADER_NAME, LOADER_EXT, LOADER_NAME, PASS_NAME, PLUGIN_NAME, PLUGIN_VERSION, TintPlugin,
};
use rusty::Engine;
use rusty::asset::loader::AssetLoader;
use rusty::math::{Vec2, Vec3};
use rusty::plugin::Plugin;
use rusty::render::backend::Camera as BackendCamera;
use rusty::render::passes::PassContext;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::Ordering;

fn engine() -> Engine {
    Engine::new(None, None, 64, 48, 1.0 / 60.0, 1)
}

/// The registry holds the plugin before and after the build, and all four
/// registrations are live: the renderer's pass list carries the pass, the
/// asset server's loader registry claims the extension, the loader loads,
/// the custom shader is in the renderer's shader registry, and the system
/// ticks with the schedule.
#[test]
fn plugin_registrations_reach_the_engine_and_run() {
    let mut engine = engine();
    let plugin = TintPlugin::new();
    let counters = plugin.counters.clone();
    engine.plugins.add(plugin);

    // The registry holds the plugin, with its version.
    assert_eq!(engine.plugins.names(), vec![PLUGIN_NAME]);
    assert_eq!(
        engine.plugins.get(PLUGIN_NAME).unwrap().version(),
        PLUGIN_VERSION
    );

    engine.build_plugins(true);
    assert!(engine.plugins.is_built());

    // The render pass is in the renderer's pass list.
    assert!(
        engine.renderer.pass_names().contains(&PASS_NAME),
        "pass_names: {:?}",
        engine.renderer.pass_names()
    );

    // The custom shader registered through `app.engine` is in the
    // renderer's registry, resolvable by name to the handle materials use.
    assert_eq!(
        engine.custom_shader_handle(CUSTOM_SHADER_NAME),
        Some(0),
        "custom shader handle lookup after build"
    );
    assert_eq!(engine.renderer.custom_shaders.len(), 1);
    assert_eq!(engine.renderer.custom_shaders[0].name, CUSTOM_SHADER_NAME);

    // The loader is in the asset server's loader registry, and loads.
    assert_eq!(
        engine.assets.loader(LOADER_EXT).map(|l| l.name()),
        Some(LOADER_NAME)
    );
    let report = plugin_demo::TintTxtLoader
        .load("notes.txt", &mut engine.assets)
        .expect("txt load failed");
    assert_eq!(report.name, "notes");

    // The system ran with the schedule…
    engine.simulate(1.0 / 60.0);
    assert_eq!(counters.ticks.load(Ordering::SeqCst), 1);

    // …and the pass runs through the public run_passes seam, which still
    // drives passes directly (the frame path also runs them — that is what
    // coverage_seams.rs pins; this test drives the seam without a frame).
    let camera = BackendCamera::new(Vec3::ZERO, 0.0, 0.0, 1.0);
    let view_proj = camera.view_proj();
    let mut scratch = Vec::new();
    let mut ctx = PassContext {
        time: 0.0,
        frame: 0,
        camera,
        view_proj,
        inv_view_proj: view_proj.inverse(),
        screen: Vec2::new(64.0, 48.0),
        name: "frame",
        headless: true,
        scratch: &mut scratch,
        render: None,
    };
    engine.renderer.run_passes(&mut ctx);
    assert_eq!(counters.pass_runs.load(Ordering::SeqCst), 1);
}

/// A plugin that panics in `build`.
struct BoomPlugin;

impl Plugin for BoomPlugin {
    fn name(&self) -> &'static str {
        "boom"
    }
    fn version(&self) -> (u32, u32, u32) {
        (0, 0, 1)
    }
    fn build(&self, _app: &mut rusty::plugin::App) {
        panic!("boom");
    }
}

/// Degrade behaviour, as the code does it: the seam has no catch — the panic
/// propagates out of `build_plugins` (the honest behaviour; `engine.rs` has no
/// error handling around `build_all`). The engine object itself survives, and
/// `Engine::build_plugins`'s `mem::take` leaves `engine.plugins` as the empty
/// default: the taken registry — the panicking plugin included — is dropped
/// during the unwind. That is the documented behaviour this test pins.
#[test]
fn a_panicking_plugin_propagates_and_leaves_the_engine_usable() {
    let mut engine = engine();
    engine.plugins.add(BoomPlugin);
    let result = catch_unwind(AssertUnwindSafe(|| engine.build_plugins(true)));
    assert!(
        result.is_err(),
        "the panic propagates — the seam does not catch it"
    );
    // Engine::build_plugins took the registry and never put it back.
    assert!(engine.plugins.is_empty());
    // The engine itself is intact and still usable.
    assert!(engine.renderer.pass_names().is_empty());
    engine.simulate(1.0 / 60.0);
}
