# Changelog

All notable changes to this project are documented here. The format follows
Keep a Changelog; the versioning follows SemVer.

## [Unreleased]

### Added

- **Workspace layout.** `crates/engine` (library), `crates/editor` (binary),
  `examples/{cube,particles,animation,raytracing,demo}` (binaries).
- **Seam layer.** `plugin::Plugin` and `PluginRegistry` for extension;
  `render::passes::RenderPass` with stage-ordered graph placement;
  `render::features::Feature` and `FeatureGate` for GPU capability negotiation;
  `asset::loader::AssetLoader` and `LoaderRegistry`; `scene::format::SceneFormat`
  and `FormatRegistry`; `physics::backend::PhysicsBackend`;
  `audio::backend::AudioBackend`.
- **Engine integration of the seams.** `Engine::features`, `Engine::plugins`,
  `Engine::physics_backend`, `Engine::audio_backend`, `Engine::set_feature`,
  `Engine::feature_active`, `Engine::build_plugins`, `Engine::update_plugins`,
  `Engine::shutdown_plugins`, `Engine::set_physics_backend`,
  `Engine::set_audio_backend`, `Renderer::add_pass` / `pass_names` /
  `run_passes` / `clear_passes`, `AssetServer::add_loader` / `loader` /
  `load`, `SceneGraph::add_format` / `format` / `save_as` / `load_as`.
- **Headless evidence path.** `Engine::render_view`, `Engine::read_pixels`,
  `Engine::write_screenshot`, `engine::write_bmp`, `Renderer::ensure_offscreen`,
  `Renderer::readback`, `Renderer::readback_offscreen`, `Renderer::offscreen_view`,
  `Renderer::offscreen_texture`.
- **Dynamic meshes.** `GpuMesh::dynamic`, `update_vertices`, `update_indices`,
  `set_index_count`, `vertex_capacity`, `index_capacity`.
- **Engine owns the window.** `Engine::window` keeps the winit window alive for
  the engine's lifetime so the surface stays valid.
- **CI.** fmt, clippy with `-D warnings`, the full test suite, a
  `--fail-under-lines 100` coverage gate, and a headless job that runs every
  binary and uploads its screenshots.
- **Documentation.** `docs/architecture.md`, `docs/adr/README.md` with ten
  decision records, `docs/plan.md`, `docs/balance.md`, and the seven lane specs.

### Changed

- **The FPS gameplay layer is gone.** Weapons, bots, match, map, HUD and tuning
  were deleted; the engine material inside them was promoted into
  `crates/engine`.
- **`SceneView` owns its lists.** Draw, shadow-draw and light lists are owned
  `Vec`s rather than borrowed slices, which is what let `Engine::render` build
  and consume the view without double-borrowing the engine.
- **The offscreen target is in the swapchain format.** It used to be the
  Rgba16Float HDR scene target, which made the composite pass panic.

### Fixed

- wgpu 31 API drift across the backend, renderer, overlay and every pipeline.
- The surface needed the instance's display handle; without it the windowed path
  died on the first frame with `Hal(MissingDisplayHandle)`.
- The swapchain texture was acquired twice per frame, destroying the one that had
  just been rendered into.
- `wgpu` requires every mip level in a texture upload; the chain is now built on
  the CPU at startup.
- The post uniform block's field order did not match the WGSL struct, so
  `exposure` read the `resolution` offset and the frame composited to black.
- The camera uniform block grew from 272 to 288 bytes because a `vec3<u32>` field
  after a `u32` field forces a 16-byte realignment.
- MSAA resolve is a `resolve_target` on the color attachment, not a texture copy.
- A texture cannot be both a colour attachment and a sampled texture in the same
  pass; the bloom chain now has one bind group per pass.
- `f32::sin_cos` returns `(sin, cos)`; destructuring it as `(cos, sin)` had
  swapped every angle in the engine.
- The plane convention was inverted in the brush builders, which made every ray
  cast and collision test pass through geometry.
- Axis-separated collision now requires overlap on all three axes, so a wide
  floor no longer pushes a hull along its own long axis.
- Glyph width was computed from the UV span times the cell width, collapsing
  every glyph to 1.5 pixels.
- The BMP writer swapped red and blue.

## [0.1.0] — the Quake III Arena prototype

The original single-crate FPS: Quake III movement, five weapons, three bots, a
deathmatch arena, a wgpu renderer with shadow maps and a bloom chain, a cpal
mixer over a synthesised bank, and 177 tests.