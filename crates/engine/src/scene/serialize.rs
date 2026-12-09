//! The scene file format: a plain RON document describing every scene node.
//!
//! A scene file is human-editable and round-trips: [`to_ron`] writes a
//! [`SceneFile`], [`from_ron`] reads one back and rejects text that is not a
//! well-formed scene. Node identity is positional — `NodeFile::parent` is the
//! index into `SceneFile::nodes`, not an entity — so a file stays valid no
//! matter which allocator produced the entities.

use ron::ser::{to_string_pretty, PrettyConfig};
use serde::{Deserialize, Serialize};

/// Scene file format version written by [`to_ron`] and accepted by [`from_ron`].
pub const VERSION: u32 = 1;

/// A whole scene: a format version plus every node, roots first by index.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneFile {
    /// Format version; [`VERSION`] today.
    pub version: u32,
    /// Every node. `nodes[i].parent` indexes into this same vector.
    pub nodes: Vec<NodeFile>,
}

/// One scene node: its name, parent, local transform, visibility and the
/// string-valued components attached to it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeFile {
    /// Node name, unique enough for the editor's hierarchy panel.
    pub name: String,
    /// Index of the parent node in [`SceneFile::nodes`], or `None` for a root.
    pub parent: Option<usize>,
    /// Local translation.
    pub position: [f32; 3],
    /// Local rotation as a quaternion, x y z w.
    pub rotation: [f32; 4],
    /// Local scale.
    pub scale: [f32; 3],
    /// False hides the node and everything under it.
    pub visible: bool,
    /// Component name to RON value pairs, in file order.
    pub components: Vec<(String, String)>,
}

impl NodeFile {
    /// A node at the origin with identity rotation, unit scale and no
    /// components.
    pub fn new(name: &str) -> NodeFile {
        NodeFile {
            name: name.to_string(),
            parent: None,
            position: [0.0; 3],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0; 3],
            visible: true,
            components: Vec::new(),
        }
    }
}

/// Write a scene file as pretty RON.
///
/// The scene types are plain data, so serialisation cannot fail for a
/// well-formed [`SceneFile`]; the error branch writes a comment line instead of
/// panicking, which the reader then reports as a parse error.
pub fn to_ron(file: &SceneFile) -> String {
    match to_string_pretty(file, PrettyConfig::default()) {
        Ok(text) => text,
        Err(e) => format!("// scene file could not be written: {e}\n"),
    }
}

/// Read a scene file from RON text.
///
/// # Errors
///
/// Returns a message naming the problem when the text is not valid RON, when it
/// is not a scene file, or when a node names a parent index the file does not
/// have.
pub fn from_ron(text: &str) -> Result<SceneFile, String> {
    let file: SceneFile = ron::from_str(text)
        .map_err(|e| format!("scene file is not valid RON: {e}"))?;
    for (i, node) in file.nodes.iter().enumerate() {
        if let Some(parent) = node.parent {
            if parent >= file.nodes.len() {
                return Err(format!(
                    "scene node {i} ({}) names parent {parent}, but the file has only {} nodes",
                    node.name,
                    file.nodes.len()
                ));
            }
            if parent == i {
                return Err(format!(
                    "scene node {i} ({}) is its own parent",
                    node.name
                ));
            }
        }
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A five-node scene with two components each, parented in a chain.
    fn sample() -> SceneFile {
        let mut nodes = Vec::new();
        for i in 0..5 {
            let mut node = NodeFile::new(&format!("node{i}"));
            node.parent = if i == 0 { None } else { Some(i - 1) };
            node.position = [i as f32, i as f32 * 2.0, i as f32 * 3.0];
            node.rotation = [0.0, 0.0, 0.1 * i as f32, 1.0];
            node.scale = [1.0 + i as f32, 2.0, 0.5];
            node.visible = i != 3;
            node.components = vec![
                ("mesh".to_string(), format!("cube_{i}")),
                ("light".to_string(), format!("on, intensity {}", i)),
            ];
            nodes.push(node);
        }
        SceneFile {
            version: VERSION,
            nodes,
        }
    }

    /// Text round-trips through RON unchanged, including the component values.
    #[test]
    fn ron_round_trip() {
        let file = sample();
        let text = to_ron(&file);
        let back = from_ron(&text).expect("written text parses");
        assert_eq!(back, file);
        assert_eq!(back.nodes.len(), 5);
        assert_eq!(back.nodes[4].components[1].1, "on, intensity 4");
    }

    /// Malformed text is rejected with a message naming the problem.
    #[test]
    fn malformed_text_is_rejected() {
        let err = from_ron("SceneFile(version: 1, nodes: [").unwrap_err();
        assert!(err.contains("not valid RON"), "error names the problem: {err}");

        let truncated = from_ron("(version: 1, nodes: [(name: \"a\", parent: None)").unwrap_err();
        assert!(truncated.contains("not valid RON"), "{truncated}");

        let wrong_shape = from_ron("(version: 1, nodes: 7)").unwrap_err();
        assert!(wrong_shape.contains("not valid RON"), "{wrong_shape}");
    }

    /// A parent index past the end of the node list is rejected by name.
    #[test]
    fn dangling_parent_is_rejected() {
        let text = to_ron(&SceneFile {
            version: VERSION,
            nodes: vec![NodeFile::new("root")],
        });
        let mut file: SceneFile = ron::from_str(&text).unwrap();
        file.nodes[0].parent = Some(3);
        let err = from_ron(&to_ron(&file)).unwrap_err();
        assert!(err.contains("names parent 3"), "{err}");
    }
}