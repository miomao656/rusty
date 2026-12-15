//! PBR material definitions with RON reflection: a name-indexed library of
//! [`MaterialDef`]s that serialises to and from RON, so the editor can store
//! material sets as text and reload them at runtime.
//!
//! The library is wired into the live renderer (plan §B6 part 2):
//! [`MaterialDef::to_material`] maps a def onto the runtime
//! [`Material`](crate::render::renderer::Material), and
//! [`Engine::add_material_def`](crate::engine::Engine::add_material_def) /
//! `add_material_library` register defs for drawing, resolving texture
//! overrides by asset name against the engine's asset server.
//!
//! The mapping ([`MaterialDef::to_material`]):
//!
//! | `MaterialDef` field | runtime `Material` |
//! | --- | --- |
//! | (base texture) | [`TexId::Flat`](crate::asset::texture::TexId::Flat) — pure white, so the tint is the whole colour |
//! | `albedo` RGBA | `tint` verbatim (colour multiply; alpha rides `tint[3]`) |
//! | `roughness` / `metallic` | clamped to 0..1 (non-finite → 0.85 / 0.0) |
//! | `emissive` + `emissive_strength` | absolute emissive colour × strength (`emissive_rgb` / `emissive`) |
//! | `alpha_mode: Blend` | `blend = true` — the sorted transparent pass |
//! | `alpha_mode: Mask` / `Opaque` | `blend = false`; Mask uses the shader's fixed 0.02 alpha-test (`MaterialDef` has no cutoff field) |
//! | `texture` / `normal_texture` | override hookup, resolved by asset name at registration |
//! | `uv_scale` / `uv_offset` | UV transform (plain/override branches; the terrain splat branch ignores it) |
//!
//! The runtime `alpha` field stays 1.0: a def's alpha channel travels in
//! `tint[3]`, so a sub-1 albedo alpha routes any mode into the transparent
//! pass — keep `albedo[3] = 1.0` for a fully opaque def.

use crate::asset::texture::TexId;
use crate::render::renderer::Material;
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
    /// Map this definition onto the renderer's runtime [`Material`]: the
    /// flat white [`TexId::Flat`] base slot with the def's albedo as the
    /// tint (RGBA — colour multiply plus alpha in `tint[3]`), roughness /
    /// metallic clamped to 0..1, the emissive colour as the absolute
    /// `emissive_rgb` scaled by `emissive_strength` (floored at 0), the
    /// UV transform, `blend` for [`AlphaMode::Blend`], and the texture
    /// override hookup for whichever of `texture` / `normal_texture` are
    /// set. Non-finite channels degrade to the identity/default values
    /// (tint 1.0, roughness 0.85, metallic/emissive/strength 0.0, uv
    /// scale 1.0, uv offset 0.0) instead of poisoning the material.
    ///
    /// Alpha modes: `Blend` forces the transparent pass; `Mask` and
    /// `Opaque` take the opaque path (Mask relies on the shader's fixed
    /// 0.02 alpha-test — a def has no cutoff field). The runtime `alpha`
    /// field stays 1.0; the def's alpha rides `tint[3]`.
    pub fn to_material(&self) -> Material {
        fn finite(v: f32, fallback: f32) -> f32 {
            if v.is_finite() { v } else { fallback }
        }
        let tint = [
            finite(self.albedo[0], 1.0),
            finite(self.albedo[1], 1.0),
            finite(self.albedo[2], 1.0),
            finite(self.albedo[3], 1.0),
        ];
        let mut material = Material::new(TexId::Flat)
            .tinted(tint)
            .rough(finite(self.roughness, 0.85))
            .metal(finite(self.metallic, 0.0))
            .glow(finite(self.emissive_strength, 0.0).max(0.0))
            .emissive_rgb([
                finite(self.emissive[0], 0.0),
                finite(self.emissive[1], 0.0),
                finite(self.emissive[2], 0.0),
            ])
            .uv_transform(
                [finite(self.uv_scale[0], 1.0), finite(self.uv_scale[1], 1.0)],
                [
                    finite(self.uv_offset[0], 0.0),
                    finite(self.uv_offset[1], 0.0),
                ],
            );
        if matches!(self.alpha_mode, AlphaMode::Blend) {
            material = material.blended();
        }
        material = match (self.texture.is_some(), self.normal_texture.is_some()) {
            (true, true) => material.override_textures(),
            (true, false) => material.override_albedo(),
            (false, true) => material.override_normal(),
            (false, false) => material,
        };
        material
    }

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

    /// Load a library from the RON file at `path` (see [`MaterialLibrary::to_ron`]
    /// for the format).
    ///
    /// # Errors
    ///
    /// Returns a message naming `path` when the file cannot be read or does
    /// not parse as a material library.
    pub fn load(path: &str) -> Result<MaterialLibrary, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read material library {path}: {e}"))?;
        MaterialLibrary::from_ron(&text).map_err(|e| format!("material library {path}: {e}"))
    }

    /// Save the library to the RON file at `path`, overwriting any
    /// previous file. Parent directories are not created.
    ///
    /// # Errors
    ///
    /// Returns a message naming `path` when the file cannot be written.
    pub fn save(&self, path: &str) -> Result<(), String> {
        std::fs::write(path, self.to_ron())
            .map_err(|e| format!("cannot write material library {path}: {e}"))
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
