//! Plugins: the seam that makes the engine extendible.
//!
//! Everything that is not core — a new renderer pass, a new asset format, a
//! new physics backend, a new scene format, a new input source, a whole new
//! subsystem — arrives as a [`Plugin`. The engine never names a plugin; it only
//! knows the trait. That is what lets the engine gain support for a newer
//! technology without a single edit inside `engine.rs`.
//!
//! ```no_run
//! use rusty::plugin::{App, Plugin, PluginRegistry};
//! use rusty::render::passes::{PassContext, PassStage, RenderPass};
//!
//! /// A plugin that adds one render pass to the graph.
//! struct WireframePlugin;
//!
//! struct WireframePass;
//!
//! impl RenderPass for WireframePass {
//!     fn name(&self) -> &'static str { "wireframe" }
//!     fn stage(&self) -> PassStage { PassStage::Overlay }
//!     fn inputs(&self) -> &[String] { &[] }
//!     fn outputs(&self) -> &[String] { &[] }
//!     fn execute(&mut self, _ctx: &mut PassContext) {}
//! }
//!
//! impl Plugin for WireframePlugin {
//!     fn name(&self) -> &'static str { "wireframe" }
//!     fn version(&self) -> (u32, u32, u32) { (1, 0, 0) }
//!     fn build(&self, app: &mut App) {
//!         app.render_pass(Box::new(WireframePass));
//!     }
//! }
//!
//! let mut registry = PluginRegistry::new();
//! registry.add(WireframePlugin);
//! # let mut engine = rusty::Engine::new(None, None, 64, 48, 1.0 / 60.0, 1);
//! # registry.build_all(&mut engine, 1.0 / 60.0, true);
//! # assert_eq!(engine.renderer.pass_names(), vec!["wireframe"]);
//! ```

use crate::engine::Engine;

/// A unit of engine extension.
///
/// A plugin is built once, at startup, and then lives inside the [`App`] it was
/// given. It may register systems, components, render passes, asset loaders,
/// scene formats, physics backends and audio backends. It may not reach into
/// the engine's internals: everything it can do is through [`App`].
pub trait Plugin: Send + Sync {
    /// Stable identifier, used in logs and by the editor's plugin panel.
    fn name(&self) -> &'static str;
    /// Semantic version, so a plugin can declare what it needs.
    fn version(&self) -> (u32, u32, u32);
    /// Called once at startup. Register everything here.
    fn build(&self, app: &mut App);
    /// Optional per-frame hook, called after simulation and before render.
    fn update(&mut self, _app: &mut App, _dt: f32) {}
    /// Optional teardown.
    fn shutdown(&mut self, _app: &mut App) {}
}

/// What a plugin is given at build time.
///
/// Every field is public and every registration goes through it, so a plugin
/// can do anything the engine's public API can do — and nothing it cannot.
pub struct App<'a> {
    /// The engine the plugin is extending.
    pub engine: &'a mut Engine,
    /// The registry this plugin was built into, so it can depend on others.
    pub registry: &'a mut PluginRegistry,
    /// Seconds of simulated time per step.
    pub step: f32,
    /// True when the engine is running headless.
    pub headless: bool,
}

impl<'a> App<'a> {
    /// Register a system into the engine's schedule.
    pub fn system(
        &mut self,
        name: &'static str,
        after: Vec<String>,
        run: crate::ecs::schedule::SystemBody,
    ) {
        self.engine.world.schedule_system(name, after, run);
    }

    /// Register a render pass into the render graph.
    pub fn render_pass(&mut self, pass: Box<dyn crate::render::passes::RenderPass>) {
        self.engine.renderer.add_pass(pass);
    }

    /// Register an asset loader for one file extension.
    pub fn asset_loader(&mut self, loader: Box<dyn crate::asset::loader::AssetLoader>) {
        self.engine.assets.add_loader(loader);
    }

    /// Register a scene format.
    pub fn scene_format(&mut self, format: Box<dyn crate::scene::format::SceneFormat>) {
        self.engine.scene.add_format(format);
    }

    /// Replace the physics backend.
    pub fn physics_backend(&mut self, backend: Box<dyn crate::physics::backend::PhysicsBackend>) {
        self.engine.set_physics_backend(Some(backend));
    }

    /// Replace the audio backend.
    pub fn audio_backend(&mut self, backend: Box<dyn crate::audio::backend::AudioBackend>) {
        self.engine.set_audio_backend(Some(backend));
    }

    /// Enable or disable one negotiated feature.
    pub fn set_feature(&mut self, feature: crate::render::features::Feature, on: bool) {
        self.engine.features.set(feature, on);
    }
}

/// The set of plugins built into an engine.
#[derive(Default)]
pub struct PluginRegistry {
    plugins: Vec<Box<dyn Plugin>>,
    built: bool,
}

impl PluginRegistry {
    pub fn new() -> PluginRegistry {
        PluginRegistry {
            plugins: Vec::new(),
            built: false,
        }
    }

    /// Add a plugin. Order is build order.
    pub fn add(&mut self, plugin: impl Plugin + 'static) -> &mut PluginRegistry {
        self.plugins.push(Box::new(plugin));
        self
    }

    /// Build every plugin that has not been built yet, in order.
    pub fn build_all(&mut self, engine: &mut Engine, step: f32, headless: bool) {
        for i in 0..self.plugins.len() {
            // Take the plugin out so the App can hold the registry while it runs.
            let plugin = self.plugins.remove(i);
            {
                let mut app = App {
                    engine,
                    registry: self,
                    step,
                    headless,
                };
                plugin.build(&mut app);
            }
            self.plugins.insert(i, plugin);
        }
        self.built = true;
    }

    /// Run every plugin's per-frame hook.
    pub fn update_all(&mut self, engine: &mut Engine, step: f32, headless: bool, dt: f32) {
        for i in 0..self.plugins.len() {
            let mut plugin = self.plugins.remove(i);
            {
                let mut app = App {
                    engine,
                    registry: self,
                    step,
                    headless,
                };
                plugin.update(&mut app, dt);
            }
            self.plugins.insert(i, plugin);
        }
    }

    /// Run every plugin's teardown, in reverse build order.
    pub fn shutdown_all(&mut self, engine: &mut Engine, step: f32, headless: bool) {
        let mut i = self.plugins.len();
        while i > 0 {
            i -= 1;
            let mut plugin = self.plugins.remove(i);
            {
                let mut app = App {
                    engine,
                    registry: self,
                    step,
                    headless,
                };
                plugin.shutdown(&mut app);
            }
            self.plugins.insert(i, plugin);
        }
        self.built = false;
    }

    /// Every plugin name, in build order.
    pub fn names(&self) -> Vec<&'static str> {
        self.plugins.iter().map(|p| p.name()).collect()
    }

    /// Look a plugin up by name.
    pub fn get(&self, name: &str) -> Option<&dyn Plugin> {
        self.plugins
            .iter()
            .find(|p| p.name() == name)
            .map(|p| p.as_ref())
    }

    /// True when at least one plugin is registered under `name`.
    pub fn has(&self, name: &str) -> bool {
        self.plugins.iter().any(|p| p.name() == name)
    }

    pub fn len(&self) -> usize {
        self.plugins.len()
    }

    pub fn is_empty(&self) -> bool {
        self.plugins.is_empty()
    }

    /// True once `build_all` has run.
    pub fn is_built(&self) -> bool {
        self.built
    }

    /// Remove every plugin.
    pub fn clear(&mut self) {
        self.plugins.clear();
        self.built = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static BUILT: AtomicUsize = AtomicUsize::new(0);
    static UPDATED: AtomicUsize = AtomicUsize::new(0);
    static SHUTDOWN: AtomicUsize = AtomicUsize::new(0);

    struct CountingPlugin {
        name: &'static str,
        version: (u32, u32, u32),
    }

    impl Plugin for CountingPlugin {
        fn name(&self) -> &'static str {
            self.name
        }
        fn version(&self) -> (u32, u32, u32) {
            self.version
        }
        fn build(&self, _app: &mut App) {
            BUILT.fetch_add(1, Ordering::SeqCst);
        }
        fn update(&mut self, _app: &mut App, _dt: f32) {
            UPDATED.fetch_add(1, Ordering::SeqCst);
        }
        fn shutdown(&mut self, _app: &mut App) {
            SHUTDOWN.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// Every plugin test builds an engine, so construction is serialised: see
    /// `crate::testsupport::gpu_lock`.
    fn engine() -> Engine {
        let _gpu = crate::testsupport::gpu_lock();
        Engine::new(None, None, 64, 48, 1.0 / 60.0, 1)
    }

    #[test]
    fn registry_builds_in_order_and_tracks_state() {
        let mut r = PluginRegistry::new();
        assert!(r.is_empty());
        assert!(!r.is_built());
        r.add(CountingPlugin {
            name: "a",
            version: (1, 0, 0),
        });
        r.add(CountingPlugin {
            name: "b",
            version: (2, 1, 0),
        });
        assert_eq!(r.len(), 2);
        assert_eq!(r.names(), vec!["a", "b"]);
        assert!(r.has("a"));
        assert!(!r.has("c"));

        let mut e = engine();
        let before = BUILT.load(Ordering::SeqCst);
        r.build_all(&mut e, 1.0 / 60.0, true);
        assert_eq!(BUILT.load(Ordering::SeqCst) - before, 2);
        assert!(r.is_built());

        let before = UPDATED.load(Ordering::SeqCst);
        r.update_all(&mut e, 1.0 / 60.0, true, 1.0 / 60.0);
        assert_eq!(UPDATED.load(Ordering::SeqCst) - before, 2);

        let before = SHUTDOWN.load(Ordering::SeqCst);
        r.shutdown_all(&mut e, 1.0 / 60.0, true);
        assert_eq!(SHUTDOWN.load(Ordering::SeqCst) - before, 2);
        assert!(!r.is_built());
    }

    #[test]
    fn registry_looks_plugins_up_by_name() {
        let mut r = PluginRegistry::new();
        r.add(CountingPlugin {
            name: "solo",
            version: (1, 0, 0),
        });
        assert!(r.get("solo").is_some());
        assert_eq!(r.get("solo").unwrap().version(), (1, 0, 0));
        assert!(r.get("missing").is_none());
        r.clear();
        assert!(r.is_empty());
        assert!(r.get("solo").is_none());
    }

    #[test]
    fn app_exposes_the_engine_and_the_registry() {
        let mut r = PluginRegistry::new();
        struct Registerer;
        impl Plugin for Registerer {
            fn name(&self) -> &'static str {
                "registerer"
            }
            fn version(&self) -> (u32, u32, u32) {
                (1, 0, 0)
            }
            fn build(&self, app: &mut App) {
                app.system("from_plugin", vec![], Box::new(|_w, _dt, _s| {}));
                app.set_feature(crate::render::features::Feature::Bloom, true);
                // The plugin is taken out of the registry while it runs, so the
                // registry's own count does not include it; what matters is that
                // the engine and the registry are both reachable from the App.
                assert!(app.engine.width > 0);
                assert!(app.headless);
                assert!((app.step - 1.0 / 60.0).abs() < 1e-9);
            }
        }
        r.add(Registerer);
        let mut e = engine();
        r.build_all(&mut e, 1.0 / 60.0, true);
        assert!(e.features.active(crate::render::features::Feature::Bloom));
    }

    #[test]
    fn add_chains() {
        let mut r = PluginRegistry::new();
        r.add(CountingPlugin {
            name: "x",
            version: (1, 0, 0),
        })
        .add(CountingPlugin {
            name: "y",
            version: (1, 0, 0),
        });
        assert_eq!(r.names(), vec!["x", "y"]);
    }
}
