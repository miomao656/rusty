//! PBR material definitions with RON reflection: a name-indexed library of
//! [`MaterialDef`]s that serialises to and from RON, so the editor can store
//! material sets as text and reload them at runtime.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// How a material resolves its alpha channel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum AlphaMode {
    /// Fully opaque; the depth buffer is authoritative.
    #[default]
    Opaque,
    /// Cut out below an alpha threshold; still depth-written.
    Mask,
    /// Alpha blended, drawn back to front.
    Blend,
}

/// One PBR material: the shading parameters plus optional texture overrides
/// and UV transforms.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaterialDef {
    pub name: String,
    /// Linear-space base colour, RGBA.
    pub albedo: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    /// Linear-space emissive colour, RGB.
    pub emissive: [f32; 3],
    /// Multiplier applied to `emissive`.
    pub emissive_strength: f32,
    pub alpha_mode: AlphaMode,
    /// Albedo texture override, by asset name.
    pub texture: Option<String>,
    /// Normal map override, by asset name.
    pub normal_texture: Option<String>,
    pub uv_scale: [f32; 2],
    pub uv_offset: [f32; 2],
}

impl MaterialDef {
    /// A sensible default material: white, rough, opaque, no textures.
    pub fn new(name: &str) -> MaterialDef {
        MaterialDef {
            name: name.to_string(),
            albedo: [1.0, 1.0, 1.0, 1.0],
            metallic: 0.0,
            roughness: 0.85,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 0.0,
            alpha_mode: AlphaMode::Opaque,
            texture: None,
            normal_texture: None,
            uv_scale: [1.0, 1.0],
            uv_offset: [0.0, 0.0],
        }
    }
}

/// A name-indexed collection of [`MaterialDef`]s. Adding a material with an
/// existing name replaces its definition and repoints the index at the new
/// slot, so the index always resolves to the most recent definition.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MaterialLibrary {
    defs: Vec<MaterialDef>,
    index: HashMap<String, usize>,
}

impl MaterialLibrary {
    pub fn new() -> MaterialLibrary {
        MaterialLibrary {
            defs: Vec::new(),
            index: HashMap::new(),
        }
    }

    /// Add a material and return its index. Re-adding a name replaces the
    /// definition at a new slot and updates the index.
    pub fn add(&mut self, def: MaterialDef) -> usize {
        let idx = self.defs.len();
        self.defs.push(def);
        self.index.insert(self.defs[idx].name.clone(), idx);
        idx
    }

    /// The definition stored under `name`.
    pub fn get(&self, name: &str) -> Option<&MaterialDef> {
        self.index.get(name).map(|&i| &self.defs[i])
    }

    /// The slot a name resolves to.
    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.index.get(name).copied()
    }

    /// Every definition, in insertion order.
    pub fn all(&self) -> &[MaterialDef] {
        &self.defs
    }

    /// Serialise the library to RON.
    pub fn to_ron(&self) -> String {
        ron::to_string(&self.defs).expect("material defs are plain data")
    }

    /// Rebuild a library from RON text. Malformed text or a structurally wrong
    /// document is an `Err` describing the parse failure.
    pub fn from_ron(text: &str) -> Result<MaterialLibrary, String> {
        let defs: Vec<MaterialDef> = ron::from_str(text).map_err(|e| e.to_string())?;
        let mut lib = MaterialLibrary::new();
        for def in defs {
            lib.add(def);
        }
        Ok(lib)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(name: &str, rough: f32) -> MaterialDef {
        MaterialDef {
            name: name.to_string(),
            albedo: [0.2, 0.4, 0.6, 1.0],
            metallic: 0.7,
            roughness: rough,
            emissive: [1.0, 0.5, 0.1],
            emissive_strength: 2.5,
            alpha_mode: AlphaMode::Mask,
            texture: Some(format!("{name}_albedo.png")),
            normal_texture: Some(format!("{name}_normal.png")),
            uv_scale: [2.0, 3.0],
            uv_offset: [0.25, 0.75],
        }
    }

    #[test]
    fn add_get_and_index() {
        let mut lib = MaterialLibrary::new();
        let a = lib.add(sample("brick", 0.9));
        let b = lib.add(sample("metal", 0.2));
        let c = lib.add(sample("glass", 0.05));
        assert_eq!((a, b, c), (0, 1, 2));
        assert_eq!(lib.all().len(), 3);
        assert_eq!(lib.get("brick"), Some(&sample("brick", 0.9)));
        assert_eq!(lib.get("metal").unwrap().roughness, 0.2);
        assert_eq!(lib.index_of("glass"), Some(2));
        assert_eq!(lib.index_of("missing"), None);
        assert_eq!(lib.get("missing"), None);
    }

    #[test]
    fn re_adding_a_name_repoints_the_index() {
        let mut lib = MaterialLibrary::new();
        lib.add(sample("brick", 0.9));
        lib.add(sample("metal", 0.5));
        let idx = lib.add(sample("brick", 0.1));
        assert_eq!(idx, 2);
        assert_eq!(lib.index_of("brick"), Some(2));
        assert_eq!(lib.get("brick").unwrap().roughness, 0.1);
        assert_eq!(lib.all().len(), 3);
    }

    #[test]
    fn ron_round_trip_preserves_every_field() {
        let mut lib = MaterialLibrary::new();
        lib.add(MaterialDef::new("plain"));
        lib.add(sample("brick", 0.9));
        lib.add(MaterialDef {
            name: "blend".into(),
            albedo: [1.0, 1.0, 1.0, 0.4],
            metallic: 0.0,
            roughness: 0.5,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 0.0,
            alpha_mode: AlphaMode::Blend,
            texture: None,
            normal_texture: None,
            uv_scale: [1.0, 1.0],
            uv_offset: [0.0, 0.0],
        });
        let text = lib.to_ron();
        let back = MaterialLibrary::from_ron(&text).expect("round trip");
        assert_eq!(back.all(), lib.all());
        assert_eq!(back.to_ron(), text);
        assert_eq!(back.get("plain").unwrap().alpha_mode, AlphaMode::Opaque);
        assert_eq!(back.get("blend").unwrap().alpha_mode, AlphaMode::Blend);
    }

    #[test]
    fn from_ron_rejects_malformed_text() {
        assert!(MaterialLibrary::from_ron("not ron at all ((( ").is_err());
        assert!(MaterialLibrary::from_ron("").is_err());
        // Well-formed RON but the wrong shape: a scalar instead of a list of defs.
        assert!(MaterialLibrary::from_ron("42").is_err());
    }
}
