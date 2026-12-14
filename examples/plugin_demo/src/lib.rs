//! plugin_demo — the engine's plugin seam, exercised end to end.
//!
//! [`TintPlugin`] registers three things through the [`App`] surface and
//! nothing else: a render pass ([`TintPass`], `PassStage::Overlay`), an asset
//! loader for `.txt` files ([`TintTxtLoader`]) and a system (`tint_tick`) that
//! counts its runs. Every registration is observable: the pass and the loader
//! show up in the renderer's and the asset server's registries, and the system
//! increments a counter the demo reads for its evidence line.
//!
//! The frame path runs registered render passes at their declared stage
//! boundaries (documented in `docs/architecture.md`), so the pass runs once
//! per rendered frame with no driver; [`rusty::render::renderer::Renderer::run_passes`]
//! remains for driving passes directly.

use rusty::asset::loader::{AssetKind, AssetLoader, LoadReport};
use rusty::asset::server::AssetServer;
use rusty::ecs::World;
use rusty::jobs::Scheduler;
use rusty::plugin::{App, Plugin};
use rusty::render::passes::{PassContext, PassStage, RenderPass};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The plugin's stable name, as the registry and the editor's panel show it.
pub const PLUGIN_NAME: &str = "tint_demo";
/// The plugin's semantic version.
pub const PLUGIN_VERSION: (u32, u32, u32) = (1, 0, 0);
/// The render pass the plugin registers.
pub const PASS_NAME: &str = "tint_overlay";
/// The file extension the plugin's loader claims.
pub const LOADER_EXT: &str = "txt";
/// The loader's stable name.
pub const LOADER_NAME: &str = "tint_txt";
/// The system the plugin registers.
pub const SYSTEM_NAME: &str = "tint_tick";

/// `"1.0.0"` for a version triple — the evidence line and the editor's plugin
/// panel both print it, so the formatting lives here, not twice.
#[must_use]
pub fn version_string(v: (u32, u32, u32)) -> String {
    format!("{}.{}.{}", v.0, v.1, v.2)
}

/// The counters the plugin's registrations move. Cloned into the pass and the
/// system at build time; the demo (and the tests) hold a clone and read them.
#[derive(Clone, Default)]
pub struct TintCounters {
    /// How many times [`TintPass::execute`] has run.
    pub pass_runs: Arc<AtomicUsize>,
    /// How many times the registered system has run.
    pub ticks: Arc<AtomicUsize>,
}

/// The demo plugin: one render pass, one asset loader, one system.
#[derive(Clone, Default)]
pub struct TintPlugin {
    /// Counters shared with whatever was registered.
    pub counters: TintCounters,
}

impl TintPlugin {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Plugin for TintPlugin {
    fn name(&self) -> &'static str {
        PLUGIN_NAME
    }

    fn version(&self) -> (u32, u32, u32) {
        PLUGIN_VERSION
    }

    fn build(&self, app: &mut App) {
        app.render_pass(Box::new(TintPass {
            runs: Arc::clone(&self.counters.pass_runs),
        }));
        app.asset_loader(Box::new(TintTxtLoader));
        let ticks = Arc::clone(&self.counters.ticks);
        app.system(
            SYSTEM_NAME,
            vec![],
            Box::new(move |_w: &mut World, _dt: f32, _s: &mut Scheduler| {
                ticks.fetch_add(1, Ordering::SeqCst);
            }),
        );
    }
}

/// The plugin's render pass. It draws nothing, but every run is counted, so
/// the demo's evidence line proves the registered pass executes in-frame (the
/// frame path runs it at its `PassStage::Overlay` boundary).
pub struct TintPass {
    runs: Arc<AtomicUsize>,
}

impl RenderPass for TintPass {
    fn name(&self) -> &'static str {
        PASS_NAME
    }

    fn stage(&self) -> PassStage {
        PassStage::Overlay
    }

    fn inputs(&self) -> &[String] {
        &[]
    }

    fn outputs(&self) -> &[String] {
        &[]
    }

    fn execute(&mut self, _ctx: &mut PassContext) {
        self.runs.fetch_add(1, Ordering::SeqCst);
    }
}

/// The plugin's asset loader: `.txt` files load as trivial blob reports, which
/// is all the loader seam needs to be proven — the extension reaches the
/// asset server's registry and `load` produces a report.
pub struct TintTxtLoader;

impl AssetLoader for TintTxtLoader {
    fn extension(&self) -> &'static str {
        LOADER_EXT
    }

    fn kind(&self) -> AssetKind {
        AssetKind::Blob
    }

    fn name(&self) -> &'static str {
        LOADER_NAME
    }

    fn load(&self, path: &str, _server: &mut AssetServer) -> Result<LoadReport, String> {
        let stem = std::path::Path::new(path)
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("{LOADER_NAME}: no file stem in {path}"))?;
        Ok(LoadReport::new(stem))
    }
}
