//! Scene formats: the seam that lets a new scene file format slot into the
//! scene graph without the graph knowing the format exists.
//!
//! The graph owns nodes, hierarchy and transforms. A format owns serialisation.
//! RON is the built-in format; a game can add JSON, a binary container or a
//! versioned migration by calling `SceneGraph::add_format`.

use crate::asset::server::AssetServer;
use crate::ecs::World;
use crate::math::{Mat4, Vec3};
use crate::scene::graph::SceneGraph;

/// One node as a format sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct NodeRecord {
    pub name: String,
    pub parent: Option<usize>,
    pub position: Vec3,
    pub rotation: [f32; 4],
    pub scale: Vec3,
    pub visible: bool,
    /// Named component blobs, format-agnostic strings.
    pub components: Vec<(String, String)>,
}

/// A whole scene as a format sees it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SceneDocument {
    pub version: u32,
    pub nodes: Vec<NodeRecord>,
}

/// The contract every scene format implements.
pub trait SceneFormat: Send + Sync {
    /// Stable name, for logs and the editor's save dialog.
    fn name(&self) -> &'static str;
    /// File extension, without the dot, lower case.
    fn extension(&self) -> &'static str;
    /// The version this format writes.
    fn version(&self) -> u32;
    /// Write `graph` to `path`.
    fn save(&self, graph: &SceneGraph, path: &str) -> Result<(), String>;
    /// Read `path` into `graph`, replacing what was there.
    fn load(
        &self,
        graph: &mut SceneGraph,
        path: &str,
        world: &mut World,
        assets: &mut AssetServer,
    ) -> Result<(), String>;
    /// Migrate a document from an older version to the current one. The default
    /// is the identity, which is correct for a format that has not changed.
    fn migrate(&self, _doc: &mut SceneDocument, from: u32) -> Result<(), String> {
        let _ = from;
        Ok(())
    }
}

/// The set of formats the scene graph will use.
#[derive(Default)]
pub struct FormatRegistry {
    formats: Vec<Box<dyn SceneFormat>>,
}

impl std::fmt::Debug for FormatRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FormatRegistry")
            .field("extensions", &self.extensions())
            .finish()
    }
}

impl FormatRegistry {
    pub fn new() -> FormatRegistry {
        FormatRegistry {
            formats: Vec::new(),
        }
    }

    /// Register a format. A later registration for the same extension replaces
    /// an earlier one.
    pub fn add(&mut self, format: Box<dyn SceneFormat>) -> &mut FormatRegistry {
        let ext = format.extension();
        self.formats.retain(|f| f.extension() != ext);
        self.formats.push(format);
        self
    }

    /// Find the format that claims `extension`.
    pub fn find(&self, extension: &str) -> Option<&dyn SceneFormat> {
        let ext = extension.to_ascii_lowercase();
        self.formats
            .iter()
            .find(|f| f.extension().eq_ignore_ascii_case(&ext))
            .map(|f| f.as_ref())
    }

    /// Find the format by its stable name.
    pub fn find_by_name(&self, name: &str) -> Option<&dyn SceneFormat> {
        self.formats
            .iter()
            .find(|f| f.name() == name)
            .map(|f| f.as_ref())
    }

    /// Every extension, lower case, sorted.
    pub fn extensions(&self) -> Vec<String> {
        let mut v: Vec<String> = self
            .formats
            .iter()
            .map(|f| f.extension().to_string())
            .collect();
        v.sort();
        v
    }

    pub fn names(&self) -> Vec<&'static str> {
        let mut v: Vec<&'static str> = self.formats.iter().map(|f| f.name()).collect();
        v.sort();
        v
    }

    pub fn len(&self) -> usize {
        self.formats.len()
    }

    pub fn is_empty(&self) -> bool {
        self.formats.is_empty()
    }

    pub fn clear(&mut self) {
        self.formats.clear();
    }
}

/// A format that writes and reads nothing, used as a placeholder and in tests.
pub struct NullFormat {
    pub name: &'static str,
    pub extension: &'static str,
    pub version: u32,
    pub saves: usize,
    pub loads: usize,
}

impl NullFormat {
    pub fn new(name: &'static str, extension: &'static str) -> NullFormat {
        NullFormat {
            name,
            extension,
            version: 1,
            saves: 0,
            loads: 0,
        }
    }
}

impl SceneFormat for NullFormat {
    fn name(&self) -> &'static str {
        self.name
    }
    fn extension(&self) -> &'static str {
        self.extension
    }
    fn version(&self) -> u32 {
        self.version
    }
    fn save(&self, _graph: &SceneGraph, _path: &str) -> Result<(), String> {
        Ok(())
    }
    fn load(
        &self,
        _graph: &mut SceneGraph,
        _path: &str,
        _world: &mut World,
        _assets: &mut AssetServer,
    ) -> Result<(), String> {
        Ok(())
    }
}

/// A transform helper every format needs, exposed so a format does not have to
/// rebuild it.
pub fn compose(position: Vec3, rotation: [f32; 4], scale: Vec3) -> Mat4 {
    use crate::math::Mat4;
    // Rotation is w-first, matching the rest of the engine.
    let (w, x, y, z) = (rotation[0], rotation[1], rotation[2], rotation[3]);
    let rot = Mat4::new_cols(
        crate::math::Vec4::new(
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + z * w),
            2.0 * (x * z - y * w),
            0.0,
        ),
        crate::math::Vec4::new(
            2.0 * (x * y - z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + x * w),
            0.0,
        ),
        crate::math::Vec4::new(
            2.0 * (x * z + y * w),
            2.0 * (y * z - x * w),
            1.0 - 2.0 * (x * x + y * y),
            0.0,
        ),
        crate::math::Vec4::new(position.x, position.y, position.z, 1.0),
    );
    rot * Mat4::scaling(scale)
}

impl FormatRegistry {
    /// Remove the format claiming `extension`, leaving a hole the caller fills
    /// back with [`FormatRegistry::put`].
    pub fn take(&mut self, extension: &str) -> Option<Box<dyn SceneFormat>> {
        let ext = extension.to_ascii_lowercase();
        let idx = self
            .formats
            .iter()
            .position(|f| f.extension().eq_ignore_ascii_case(&ext))?;
        Some(self.formats.remove(idx))
    }

    /// Put a taken format back.
    pub fn put(&mut self, format: Box<dyn SceneFormat>) {
        let ext = format.extension();
        self.formats.retain(|f| f.extension() != ext);
        self.formats.push(format);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_finds_by_extension_and_name() {
        let mut r = FormatRegistry::new();
        assert!(r.is_empty());
        r.add(Box::new(NullFormat::new("ron", "ron")));
        r.add(Box::new(NullFormat::new("json", "json")));
        assert_eq!(r.len(), 2);
        assert!(r.find("ron").is_some());
        assert!(r.find("RON").is_some());
        assert!(r.find("yaml").is_none());
        assert_eq!(r.find_by_name("json").unwrap().extension(), "json");
        assert_eq!(r.extensions(), vec!["json".to_string(), "ron".to_string()]);
        assert_eq!(r.names(), vec!["json", "ron"]);
    }

    #[test]
    fn a_later_format_replaces_an_earlier_one() {
        let mut r = FormatRegistry::new();
        r.add(Box::new(NullFormat::new("first", "dup")));
        r.add(Box::new(NullFormat::new("second", "dup")));
        assert_eq!(r.len(), 1);
        assert_eq!(r.find("dup").unwrap().name(), "second");
        r.clear();
        assert!(r.is_empty());
    }

    #[test]
    fn null_format_counts_nothing_and_succeeds() {
        let f = NullFormat::new("null", "null");
        assert_eq!(f.version(), 1);
        assert!(f.save(&SceneGraph::new(), "/tmp/x").is_ok());
        let mut g = SceneGraph::new();
        let mut w = World::new();
        let mut a = AssetServer::new();
        assert!(f.load(&mut g, "/tmp/x", &mut w, &mut a).is_ok());
        assert_eq!(f.saves, 0);
        assert_eq!(f.loads, 0);
    }

    #[test]
    fn migrate_defaults_to_identity() {
        let f = NullFormat::new("m", "m");
        let mut doc = SceneDocument {
            version: 1,
            nodes: vec![NodeRecord {
                name: "n".into(),
                parent: None,
                position: Vec3::ZERO,
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: Vec3::ONE,
                visible: true,
                components: vec![],
            }],
        };
        assert!(f.migrate(&mut doc, 0).is_ok());
        assert_eq!(doc.version, 1);
    }

    #[test]
    fn compose_builds_a_transform() {
        let m = compose(Vec3::new(1.0, 2.0, 3.0), [1.0, 0.0, 0.0, 0.0], Vec3::ONE);
        let p = m.transform_point(Vec3::ZERO);
        assert!((p - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-4, "{p:?}");

        let scaled = compose(Vec3::ZERO, [1.0, 0.0, 0.0, 0.0], Vec3::new(2.0, 2.0, 2.0));
        let q = scaled.transform_point(Vec3::X);
        assert!((q - Vec3::X * 2.0).length() < 1e-4, "{q:?}");

        // A 90 degree yaw about Z is the quaternion [cos45, 0, 0, sin45].
        let yawed = compose(
            Vec3::ZERO,
            [
                std::f32::consts::FRAC_PI_4.cos(),
                0.0,
                0.0,
                std::f32::consts::FRAC_PI_4.sin(),
            ],
            Vec3::ONE,
        );
        let r = yawed.transform_point(Vec3::X);
        assert!((r - Vec3::Y).length() < 1e-4, "{r:?}");
    }

    #[test]
    fn scene_document_defaults() {
        let d = SceneDocument::default();
        assert_eq!(d.version, 0);
        assert!(d.nodes.is_empty());
    }

    #[test]
    fn entity_import_resolves() {
        let mut w = World::new();
        let e = w.spawn("x");
        assert!(!e.is_null());
    }
}
