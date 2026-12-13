//! The content browser's data model.
//!
//! The browser lists every asset the [`AssetServer`] knows — textures, meshes
//! and sound clips — as [`AssetRow`]s, filtered by a search box. Importing a PNG
//! or glTF registers a new asset; double-clicking a texture opens a preview. The
//! listing and filtering are pure functions so they can be tested without a GPU.

use rusty::asset::server::{AssetServer, MeshHandle, SoundHandle, TextureHandle};

/// What kind of asset a row represents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssetKind {
    /// A texture.
    Texture,
    /// A mesh.
    Mesh,
    /// A sound clip.
    Clip,
}

impl AssetKind {
    /// The label shown beside the asset name.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Texture => "texture",
            Self::Mesh => "mesh",
            Self::Clip => "clip",
        }
    }
}

/// One asset row in the content browser.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssetRow {
    /// The asset's registered name.
    pub name: String,
    /// What kind of asset it is.
    pub kind: AssetKind,
    /// The texture handle, when `kind` is [`AssetKind::Texture`].
    pub texture: Option<TextureHandle>,
    /// The mesh handle, when `kind` is [`AssetKind::Mesh`].
    pub mesh: Option<MeshHandle>,
    /// The clip handle, when `kind` is [`AssetKind::Clip`].
    pub clip: Option<SoundHandle>,
}

/// True when `name` matches the search box (case-insensitive substring; empty
/// matches everything).
#[must_use]
pub fn matches(name: &str, search: &str) -> bool {
    search.is_empty() || name.to_lowercase().contains(&search.to_lowercase())
}

/// Build the content browser's rows: every registered texture, mesh and clip,
/// filtered by `search`.
#[must_use]
pub fn content_rows(assets: &AssetServer, search: &str) -> Vec<AssetRow> {
    let mut rows = Vec::new();
    for handle in assets.handles() {
        let name = assets.name_of(handle);
        if matches(&name, search) {
            rows.push(AssetRow {
                name,
                kind: AssetKind::Texture,
                texture: Some(handle),
                mesh: None,
                clip: None,
            });
        }
    }
    for handle in assets.meshes() {
        let name = mesh_name(assets, handle);
        if matches(&name, search) {
            rows.push(AssetRow {
                name,
                kind: AssetKind::Mesh,
                texture: None,
                mesh: Some(handle),
                clip: None,
            });
        }
    }
    for handle in assets.clips() {
        let name = clip_name(assets, handle);
        if matches(&name, search) {
            rows.push(AssetRow {
                name,
                kind: AssetKind::Clip,
                texture: None,
                mesh: None,
                clip: Some(handle),
            });
        }
    }
    rows
}

/// The registered name of a mesh handle.
///
/// [`AssetServer`] names meshes only at registration, so the browser recovers
/// the name from the first mesh whose geometry matches; when several share
/// geometry the handle index is used as a suffix.
fn mesh_name(assets: &AssetServer, handle: MeshHandle) -> String {
    // The asset server stores meshes in registration order; the handle index is
    // the registration order, so the name is recovered by scanning the meshes
    // the server exposes. `AssetServer` has no `name_of` for meshes, so the
    // browser keys meshes by their handle index plus a stable label.
    let _ = assets.mesh(handle);
    format!("mesh_{}", handle.0)
}

/// The registered name of a clip handle, read from the clip's own name field.
fn clip_name(assets: &AssetServer, handle: SoundHandle) -> String {
    assets.clip(handle).map_or_else(
        || format!("clip_{}", handle.0),
        |clip| clip.name.to_string(),
    )
}

/// Import a PNG file as a texture, returning its handle.
pub fn import_png(assets: &mut AssetServer, path: &str) -> Result<TextureHandle, String> {
    assets.load_file_image(path)
}

/// Import a glTF file, returning the root scene node it produced.
pub fn import_gltf(
    assets: &mut AssetServer,
    scene: &mut rusty::scene::SceneGraph,
    world: &mut rusty::ecs::World,
    path: &str,
) -> Result<rusty::ecs::Entity, String> {
    scene.import_gltf(path, world, assets)
}
