//! glTF 2.0 import: read a file into plain meshes, nodes, images and materials.
//!
//! [`parse`] turns any glTF or GLB file into a [`GltfImport`] — flat vertex
//! arrays plus a node list with parent indices — which is what the scene graph
//! and the asset server consume. Primitives of one glTF mesh are merged into a
//! single [`GltfMesh`] so a multi-primitive mesh keeps all of its geometry.
//! Rotations are quaternions in x y z w order, matching glTF and the scene
//! graph.
//!
//! Images are decoded to RGBA8 texels by the `gltf` crate's importer (its
//! `image` dependency reads PNG and JPEG, embedded buffer views and external
//! URIs alike) and widened to RGBA8 here, whatever channel layout the decoder
//! handed back. Materials carry their name, `baseColorFactor` and the name of
//! the image behind `baseColorTexture`; [`crate::scene::graph::SceneGraph::import_gltf`]
//! registers those images as textures and the material names as components.
//! Meshes carry positions, normals, UV set 0 and — when the file has them —
//! `COLOR_0` vertex colours ([`GltfMesh::colors`], RGBA with the spec's
//! channel fills: alpha 1 unless present, blue 0 for VEC2; integer samples
//! divide by their maximum).

use gltf::{Semantic, buffer::Data};

/// One imported glTF file: a root node name, the meshes, the node tree, the
/// decoded images and the materials.
#[derive(Clone, Debug, PartialEq)]
pub struct GltfImport {
    /// Name of the root node — the first node without a parent, or the first
    /// node when the file has no root.
    pub root: String,
    /// Every mesh in the file, indexed by [`GltfNode::mesh`].
    pub meshes: Vec<GltfMesh>,
    /// Every node in the file, in document order.
    pub nodes: Vec<GltfNode>,
    /// Every image in the file, in document order.
    pub images: Vec<GltfImage>,
    /// Every material in the file, in document order.
    pub materials: Vec<GltfMaterial>,
}

/// One imported image: RGBA8 texels decoded from the file. Embedded buffer
/// views and external URIs arrive the same way — the `gltf` importer decodes
/// both — so one representation covers `.glb` and split files alike.
#[derive(Clone, Debug, PartialEq)]
pub struct GltfImage {
    /// Image name, or `image<index>` when the file names it nothing.
    pub name: String,
    /// Width in texels.
    pub width: u32,
    /// Height in texels.
    pub height: u32,
    /// RGBA8 bytes, row-major, top row first, `width * height * 4` long.
    pub rgba: Vec<u8>,
}

/// One imported material: what a shader needs to tint and texture a mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct GltfMaterial {
    /// Material name, or `material<index>` when the file names it nothing.
    pub name: String,
    /// `pbrMetallicRoughness.baseColorFactor`, `[1, 1, 1, 1]` when the file
    /// carries none.
    pub base_color: [f32; 4],
    /// Name of the image behind `baseColorTexture` — always a name present in
    /// [`GltfImport::images`] — or `None` when the material is untextured.
    pub texture: Option<String>,
}

/// One mesh: merged vertex arrays and an indexed triangle list.
#[derive(Clone, Debug, PartialEq)]
pub struct GltfMesh {
    /// Mesh name, or `mesh<index>` when the file names it nothing.
    pub name: String,
    /// Vertex positions.
    pub positions: Vec<[f32; 3]>,
    /// Vertex normals; empty when the file carries none.
    pub normals: Vec<[f32; 3]>,
    /// Texture coordinates of UV set 0; empty when the file carries none.
    pub uvs: Vec<[f32; 2]>,
    /// Vertex colours from `COLOR_0`, RGBA with the spec's channel fills
    /// (alpha 1 unless present, blue 0 for VEC2); empty when the file
    /// carries none.
    pub colors: Vec<[f32; 4]>,
    /// Triangle indices into [`GltfMesh::positions`].
    pub indices: Vec<u32>,
    /// Material name of the first primitive — defaulting to `material<index>`
    /// like the rest of the import — or `None` when unmaterialled.
    pub material: Option<String>,
}

/// One node: a local transform, an optional parent index and an optional mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct GltfNode {
    /// Node name, or `node<index>` when the file names it nothing.
    pub name: String,
    /// Index into [`GltfImport::nodes`], or `None` for a root.
    pub parent: Option<usize>,
    /// Local translation.
    pub translation: [f32; 3],
    /// Local rotation as a quaternion, x y z w.
    pub rotation: [f32; 4],
    /// Local scale.
    pub scale: [f32; 3],
    /// Index into [`GltfImport::meshes`], or `None` for an empty node.
    pub mesh: Option<usize>,
}

impl GltfMesh {
    /// An empty mesh with the given name.
    fn empty(name: String) -> GltfMesh {
        GltfMesh {
            name,
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            colors: Vec::new(),
            indices: Vec::new(),
            material: None,
        }
    }
}

/// Parse a glTF or GLB file at `path`.
///
/// # Errors
///
/// Returns a message naming the problem when the file cannot be read, is not
/// valid glTF 2.0, or carries an attribute the importer cannot decode.
pub fn parse(path: &str) -> Result<GltfImport, String> {
    let (document, buffers, images) =
        gltf::import(path).map_err(|e| format!("could not import glTF {path}: {e}"))?;

    let mut meshes = Vec::new();
    for mesh in document.meshes() {
        meshes.push(read_mesh(&mesh, &buffers)?);
    }

    // Image names default to `image<index>`; materials reference them by that
    // name, so both loops resolve through the same table.
    let image_names: Vec<String> = document
        .images()
        .enumerate()
        .map(|(i, image)| {
            image
                .name()
                .map(str::to_string)
                .unwrap_or_else(|| format!("image{i}"))
        })
        .collect();

    let mut materials = Vec::new();
    for (i, material) in document.materials().enumerate() {
        let pbr = material.pbr_metallic_roughness();
        let texture = pbr
            .base_color_texture()
            .and_then(|t| image_names.get(t.texture().source().index()).cloned());
        materials.push(GltfMaterial {
            name: material
                .name()
                .map(str::to_string)
                .unwrap_or_else(|| format!("material{i}")),
            base_color: pbr.base_color_factor(),
            texture,
        });
    }

    let mut gltf_images = Vec::with_capacity(images.len());
    // The importer decoded exactly `document.images()`, in order, so the
    // name table and the pixel data zip one-to-one.
    for (name, data) in image_names.into_iter().zip(images.iter()) {
        gltf_images.push(GltfImage {
            name,
            width: data.width,
            height: data.height,
            rgba: to_rgba8(data)?,
        });
    }

    let count = document.nodes().count();
    let mut entities = Vec::with_capacity(count);
    let mut slot_of = vec![usize::MAX; count];
    for (i, node) in document.nodes().enumerate() {
        let (translation, rotation, scale) = node.transform().decomposed();
        let name = node
            .name()
            .map(str::to_string)
            .unwrap_or_else(|| format!("node{}", node.index()));
        slot_of[i] = entities.len();
        entities.push(GltfNode {
            name,
            parent: None,
            translation,
            rotation,
            scale,
            mesh: node.mesh().map(|m| m.index()),
        });
    }
    for (i, node) in document.nodes().enumerate() {
        for child in node.children() {
            let slot = slot_of[child.index()];
            if slot < entities.len() {
                entities[slot].parent = Some(i);
            }
        }
    }

    let root = entities
        .iter()
        .position(|n| n.parent.is_none())
        .or_else(|| (!entities.is_empty()).then_some(0))
        .map(|i| entities[i].name.clone())
        .unwrap_or_default();

    Ok(GltfImport {
        root,
        meshes,
        nodes: entities,
        images: gltf_images,
        materials,
    })
}

/// Widen one decoded glTF image to RGBA8 texels.
///
/// The `gltf` importer decodes PNG and JPEG through the `image` crate and
/// hands back the decoder's native layout — an RGB png is three bytes per
/// texel, a 16-bit png two bytes per channel — so every layout the decoders
/// can produce is widened here: samples become one byte each (16-bit takes the
/// high byte), missing channels are replicated from the first (luminance
/// images) or filled opaque (alpha), and 32-bit float images — which no
/// PNG/JPEG decoder emits — are refused.
///
/// # Errors
///
/// Returns a message naming the problem when the format carries no channel
/// layout the importer can widen, or the pixel buffer does not match the
/// declared width, height and format.
fn to_rgba8(data: &gltf::image::Data) -> Result<Vec<u8>, String> {
    use gltf::image::Format;
    let (bytes, channels) = match data.format {
        Format::R8 => (1usize, 1usize),
        Format::R8G8 => (1, 2),
        Format::R8G8B8 => (1, 3),
        Format::R8G8B8A8 => (1, 4),
        Format::R16 => (2, 1),
        Format::R16G16 => (2, 2),
        Format::R16G16B16 => (2, 3),
        Format::R16G16B16A16 => (2, 4),
        Format::R32G32B32FLOAT | Format::R32G32B32A32FLOAT => {
            return Err(format!(
                "glTF image {}x{} has pixel format {:?}, which the importer cannot widen",
                data.width, data.height, data.format
            ));
        }
    };
    // No overflow is possible on 64-bit (u32 dims x 4 channels x 2 bytes),
    // and any discrepancy the multiplication hides is caught by the length
    // check below.
    let expected = (data.width as usize) * (data.height as usize) * channels * bytes;
    if data.pixels.len() != expected {
        return Err(format!(
            "glTF image {}x{} format {:?} carries {} bytes, expected {expected}",
            data.width,
            data.height,
            data.format,
            data.pixels.len()
        ));
    }
    let mut out = Vec::with_capacity((data.width * data.height * 4) as usize);
    for px in data.pixels.chunks(channels * bytes) {
        let sample = |c: usize| -> u8 {
            if bytes == 1 {
                px[c]
            } else {
                (u16::from_le_bytes([px[2 * c], px[2 * c + 1]]) >> 8) as u8
            }
        };
        let mut texel = [0u8; 4];
        if channels == 2 {
            // Luma + alpha: the luma fills RGB, the second sample is alpha.
            let luma = sample(0);
            texel = [luma, luma, luma, sample(1)];
        } else {
            for (c, slot) in texel.iter_mut().enumerate() {
                *slot = if c < channels {
                    sample(c)
                } else if c == 3 {
                    255
                } else {
                    sample(0)
                };
            }
        }
        out.extend_from_slice(&texel);
    }
    Ok(out)
}

/// Read one glTF mesh, merging all of its primitives into one [`GltfMesh`].
fn read_mesh(mesh: &gltf::Mesh, buffers: &[Data]) -> Result<GltfMesh, String> {
    let name = mesh
        .name()
        .map(str::to_string)
        .unwrap_or_else(|| format!("mesh{}", mesh.index()));
    let mut out = GltfMesh::empty(name);
    for prim in mesh.primitives() {
        let positions = prim
            .get(&Semantic::Positions)
            .ok_or_else(|| format!("mesh {} has a primitive without positions", mesh.index()))?;
        let vertex_count = positions.count();
        let (pos_slice, pos_stride) = accessor_bytes(positions, buffers)?;
        let base = out.positions.len() as u32;
        out.positions
            .extend(triples(pos_slice, pos_stride, vertex_count));
        if let Some(normals) = prim.get(&Semantic::Normals) {
            let normal_count = normals.count();
            let (slice, stride) = accessor_bytes(normals, buffers)?;
            out.normals.extend(triples(slice, stride, normal_count));
        }
        if let Some(uvs) = prim.get(&Semantic::TexCoords(0)) {
            let uv_count = uvs.count();
            let (slice, stride) = accessor_bytes(uvs, buffers)?;
            out.uvs.extend(pairs(slice, stride, uv_count));
        }
        if let Some(color_attr) = prim.get(&Semantic::Colors(0)) {
            let color_count = color_attr.count();
            // The accessor is not Copy and `accessor_bytes` consumes it, so
            // the decode metadata is captured first.
            let data_type = color_attr.data_type();
            let dimensions = color_attr.dimensions();
            let index = color_attr.index();
            let (slice, stride) = accessor_bytes(color_attr, buffers)?;
            out.colors.extend(read_colors(
                slice,
                stride,
                color_count,
                data_type,
                dimensions,
                index,
            )?);
        }
        if let Some(indices) = prim.indices() {
            let index_size = indices.size();
            let index_count = indices.count();
            let (slice, stride) = accessor_bytes(indices, buffers)?;
            out.indices
                .extend(component_indices(slice, stride, index_count, index_size));
            out.indices.iter_mut().for_each(|i| *i += base);
        } else {
            // Unindexed primitive: the vertex order is already the triangle order.
            out.indices.extend(0..vertex_count as u32);
        }
        if out.material.is_none() {
            // Name the material like everything else in the import, so a
            // nameless one still resolves against `GltfImport::materials`.
            let material = prim.material();
            out.material = material
                .name()
                .map(str::to_string)
                .or_else(|| material.index().map(|i| format!("material{i}")));
        }
    }
    Ok(out)
}

/// Raw bytes of one accessor plus the stride between elements, in bytes.
fn accessor_bytes<'b>(
    accessor: gltf::Accessor<'_>,
    buffers: &'b [Data],
) -> Result<(&'b [u8], usize), String> {
    let view = accessor
        .view()
        .ok_or_else(|| format!("accessor {} has no buffer view", accessor.index()))?;
    let data = buffers
        .get(view.buffer().index())
        .map(|d| d.0.as_slice())
        .ok_or_else(|| format!("buffer {} is missing from the file", view.buffer().index()))?;
    let stride = view.stride().unwrap_or(accessor.size());
    let count = accessor.count();
    let end = if count == 0 {
        view.offset()
    } else {
        view.offset() + stride * (count - 1) + accessor.size()
    };
    let slice = data
        .get(view.offset()..end)
        .ok_or_else(|| format!("accessor {} runs past its buffer view", accessor.index()))?;
    Ok((slice, stride))
}

/// Decode `count` little-endian f32 triples from a strided byte slice.
fn triples(slice: &[u8], stride: usize, count: usize) -> Vec<[f32; 3]> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = i * stride;
        let Some(chunk) = slice.get(at..at + 12) else {
            break;
        };
        out.push([
            f32::from_le_bytes(chunk[0..4].try_into().unwrap()),
            f32::from_le_bytes(chunk[4..8].try_into().unwrap()),
            f32::from_le_bytes(chunk[8..12].try_into().unwrap()),
        ]);
    }
    out
}

/// Decode `count` little-endian f32 pairs from a strided byte slice.
fn pairs(slice: &[u8], stride: usize, count: usize) -> Vec<[f32; 2]> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = i * stride;
        let Some(chunk) = slice.get(at..at + 8) else {
            break;
        };
        out.push([
            f32::from_le_bytes(chunk[0..4].try_into().unwrap()),
            f32::from_le_bytes(chunk[4..8].try_into().unwrap()),
        ]);
    }
    out
}

/// Decode `count` glTF `COLOR_0` elements into RGBA. The spec allows VEC2,
/// VEC3 and VEC4 of float or (normalised) byte/short; missing channels fill
/// per the spec — blue 0 and alpha 1 for VEC2, alpha 1 for VEC3 — and
/// integer samples divide by their maximum (the spec's integer colour types
/// are always normalised).
fn read_colors(
    slice: &[u8],
    stride: usize,
    count: usize,
    data_type: gltf::accessor::DataType,
    dimensions: gltf::accessor::Dimensions,
    index: usize,
) -> Result<Vec<[f32; 4]>, String> {
    use gltf::accessor::{DataType, Dimensions};
    let channels = match dimensions {
        Dimensions::Vec2 => 2,
        Dimensions::Vec3 => 3,
        Dimensions::Vec4 => 4,
        other => {
            return Err(format!(
                "COLOR_0 accessor {index} has type {other:?}, which is not a vector"
            ));
        }
    };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = i * stride;
        let mut texel = [0.0f32; 4];
        for (c, slot) in texel.iter_mut().enumerate() {
            if c >= channels {
                break;
            }
            let offset = at + c * sample_size(data_type);
            let Some(chunk) = slice.get(offset..offset + sample_size(data_type)) else {
                break;
            };
            *slot = match data_type {
                DataType::F32 => f32::from_le_bytes(chunk.try_into().unwrap()),
                DataType::U8 => chunk[0] as f32 / 255.0,
                DataType::U16 => u16::from_le_bytes(chunk.try_into().unwrap()) as f32 / 65535.0,
                other => {
                    return Err(format!(
                        "COLOR_0 accessor {index} has component type {other:?}, which the importer cannot decode"
                    ));
                }
            };
        }
        // The spec's fills: alpha 1 unless present (VEC2/VEC3), blue 0 for
        // VEC2 (the default above).
        if channels < 4 {
            texel[3] = 1.0;
        }
        out.push(texel);
    }
    Ok(out)
}

/// Bytes one sample of `data_type` occupies.
fn sample_size(data_type: gltf::accessor::DataType) -> usize {
    match data_type {
        gltf::accessor::DataType::F32
        | gltf::accessor::DataType::U32
        | gltf::accessor::DataType::I16 => 4,
        gltf::accessor::DataType::U8 | gltf::accessor::DataType::I8 => 1,
        gltf::accessor::DataType::U16 => 2,
    }
}

/// Decode `count` little-endian indices of `size` bytes each (1, 2 or 4) into
/// `u32`, widening from the accessor's component width.
fn component_indices(slice: &[u8], stride: usize, count: usize, size: usize) -> Vec<u32> {
    let width = size.clamp(1, 4);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = i * stride;
        let Some(chunk) = slice.get(at..at + width) else {
            break;
        };
        let mut bytes = [0u8; 4];
        bytes[..width].copy_from_slice(&chunk[..width]);
        out.push(u32::from_le_bytes(bytes));
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A minimal embedded-buffer glTF: one triangle, one node, no materials.
    /// Positions are three f32 triples, indices are three u16s, both in one
    /// base64 data-URI buffer.
    pub(crate) const TRIANGLE_GLTF: &str = r#"{
  "asset": { "version": "2.0" },
  "scene": 0,
  "scenes": [ { "nodes": [0] } ],
  "nodes": [ { "name": "triangle", "mesh": 0, "translation": [1.0, 2.0, 3.0] } ],
  "meshes": [ { "name": "tri", "primitives": [ { "attributes": { "POSITION": 0 }, "indices": 1 } ] } ],
  "accessors": [
    { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
    { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
  ],
  "bufferViews": [
    { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
    { "buffer": 0, "byteOffset": 36, "byteLength": 6 }
  ],
  "buffers": [ { "byteLength": 42, "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAABAAIA" } ]
}"#;

    /// Write `text` to a temp file, parse it, and hand back the import.
    fn parse_text(text: &str, tag: &str) -> GltfImport {
        let path = std::env::temp_dir().join(format!("engine_gltf_test_{tag}.gltf"));
        std::fs::write(&path, text).expect("temp glTF written");
        let import = parse(path.to_str().unwrap()).expect("glTF parses");
        let _ = std::fs::remove_file(&path);
        import
    }

    /// A one-triangle file yields one mesh with three positions and one node.
    #[test]
    fn parses_a_triangle() {
        let import = parse_text(TRIANGLE_GLTF, "triangle");
        assert_eq!(import.meshes.len(), 1);
        assert_eq!(import.meshes[0].name, "tri");
        assert_eq!(import.meshes[0].positions.len(), 3);
        assert_eq!(import.meshes[0].indices, vec![0, 1, 2]);
        assert_eq!(import.meshes[0].material, None);
        assert_eq!(import.nodes.len(), 1);
        assert_eq!(import.nodes[0].name, "triangle");
        assert_eq!(import.nodes[0].parent, None);
        assert_eq!(import.nodes[0].mesh, Some(0));
        assert_eq!(import.nodes[0].translation, [1.0, 2.0, 3.0]);
        assert_eq!(import.nodes[0].rotation, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(import.nodes[0].scale, [1.0, 1.0, 1.0]);
        assert_eq!(import.root, "triangle");
    }

    /// A two-node file wires the child to its parent by index.
    #[test]
    fn wires_node_parents() {
        let text = r#"{
  "asset": { "version": "2.0" },
  "scene": 0,
  "scenes": [ { "nodes": [1] } ],
  "nodes": [
    { "name": "child", "mesh": 0, "translation": [1.0, 2.0, 3.0] },
    { "name": "parent", "children": [0] }
  ],
  "meshes": [ { "name": "tri", "primitives": [ { "attributes": { "POSITION": 0 }, "indices": 1 } ] } ],
  "accessors": [
    { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
    { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
  ],
  "bufferViews": [
    { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
    { "buffer": 0, "byteOffset": 36, "byteLength": 6 }
  ],
  "buffers": [ { "byteLength": 42, "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAABAAIA" } ]
}"#;
        let import = parse_text(text, "parents");
        assert_eq!(import.nodes.len(), 2);
        assert_eq!(import.nodes[0].parent, Some(1));
        assert_eq!(import.nodes[1].parent, None);
        assert_eq!(import.root, "parent");
    }

    /// A file that is not glTF is rejected with a message naming the path.
    #[test]
    fn rejects_a_non_gltf_file() {
        let path = std::env::temp_dir().join("engine_gltf_test_broken.gltf");
        std::fs::write(&path, "not gltf at all").expect("temp file written");
        let err = parse(path.to_str().unwrap()).unwrap_err();
        assert!(err.contains("could not import glTF"), "{err}");
        let _ = std::fs::remove_file(&path);
    }

    /// One pixel of a given format and raw samples, through `to_rgba8`.
    fn widen(format: gltf::image::Format, pixels: Vec<u8>) -> Result<Vec<u8>, String> {
        to_rgba8(&gltf::image::Data {
            pixels,
            format,
            width: 1,
            height: 1,
        })
    }

    /// Every decodable layout widens to one RGBA8 texel: 8-bit channels pass
    /// through, 16-bit takes the high byte, missing channels replicate or
    /// fill opaque.
    #[test]
    fn widens_every_decodable_layout() {
        use gltf::image::Format;
        assert_eq!(
            widen(Format::R8G8B8A8, vec![1, 2, 3, 4]).unwrap(),
            [1, 2, 3, 4]
        );
        assert_eq!(
            widen(Format::R8G8B8, vec![1, 2, 3]).unwrap(),
            [1, 2, 3, 255]
        );
        assert_eq!(widen(Format::R8, vec![7]).unwrap(), [7, 7, 7, 255]);
        assert_eq!(widen(Format::R8G8, vec![7, 8]).unwrap(), [7, 7, 7, 8]);
        // Little-endian samples: the high byte of each pair survives.
        assert_eq!(
            widen(
                Format::R16G16B16A16,
                vec![0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0]
            )
            .unwrap(),
            [0x34, 0x78, 0xbc, 0xf0]
        );
        // Little-endian: the low byte comes first, the high byte survives.
        assert_eq!(
            widen(Format::R16, vec![0xcd, 0xab]).unwrap(),
            [0xab, 0xab, 0xab, 255]
        );
        assert_eq!(
            widen(Format::R16G16, vec![0xcd, 0x11, 0xef, 0x22]).unwrap(),
            [0x11, 0x11, 0x11, 0x22]
        );
        assert_eq!(
            widen(Format::R16G16B16, vec![0xcd, 0x11, 0xef, 0x22, 0x01, 0x33]).unwrap(),
            [0x11, 0x22, 0x33, 255]
        );
    }

    /// A 32-bit float image — which no PNG or JPEG decoder emits — is refused
    /// with a message naming the format, and a pixel buffer that does not
    /// match the declared layout is refused too.
    #[test]
    fn refuses_undecodable_and_mismatched_images() {
        let err = widen(gltf::image::Format::R32G32B32FLOAT, vec![0; 12]).unwrap_err();
        assert!(err.contains("cannot widen"), "{err}");
        let err = widen(gltf::image::Format::R8G8B8A8, vec![1, 2, 3]).unwrap_err();
        assert!(err.contains("expected 4"), "{err}");
    }

    /// Write `text` (referencing `mesh.bin`) plus `bin` to a temp dir, parse
    /// it, and hand back the result.
    fn parse_with_buffer(text: &str, bin: &[u8], tag: &str) -> Result<GltfImport, String> {
        let dir = std::env::temp_dir().join(format!("engine_gltf_color_{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir created");
        std::fs::write(dir.join("mesh.bin"), bin).expect("bin written");
        let path = dir.join("scene.gltf");
        std::fs::write(&path, text).expect("gltf written");
        let result = parse(path.to_str().unwrap());
        let _ = std::fs::remove_dir_all(&dir);
        result
    }

    /// A one-triangle glTF whose COLOR_0 accessor is
    /// `(component_type, type, normalized)`, with `colors` as the raw bytes
    /// appended after positions and indices. Returns the document and the
    /// buffer.
    fn color_fixture(
        component_type: u32,
        color_type: &str,
        normalized: bool,
        colors: &[u8],
    ) -> (String, Vec<u8>) {
        let mut bin = Vec::new();
        for v in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for c in v {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        for i in 0u16..3 {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        let color_offset = bin.len();
        bin.extend_from_slice(colors);
        let text = format!(
            r#"{{
  "asset": {{ "version": "2.0" }},
  "scene": 0,
  "scenes": [ {{ "nodes": [0] }} ],
  "nodes": [ {{ "name": "n", "mesh": 0 }} ],
  "meshes": [ {{ "name": "m", "primitives": [ {{ "attributes": {{ "POSITION": 0, "COLOR_0": 2 }}, "indices": 1 }} ] }} ],
  "accessors": [
    {{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] }},
    {{ "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }},
    {{ "bufferView": 2, "componentType": {component_type}, "count": 3, "type": "{color_type}", "normalized": {normalized} }}
  ],
  "bufferViews": [
    {{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }},
    {{ "buffer": 0, "byteOffset": 36, "byteLength": 6 }},
    {{ "buffer": 0, "byteOffset": {color_offset}, "byteLength": {} }}
  ],
  "buffers": [ {{ "byteLength": {}, "uri": "mesh.bin" }} ]
}}"#,
            colors.len(),
            bin.len()
        );
        (text, bin)
    }

    /// Float COLOR_0 arrives verbatim, VEC4 and VEC3 alike: missing channels
    /// fill per the spec (alpha 1, blue 0 for VEC2).
    #[test]
    fn reads_float_colors() {
        let mut colors = Vec::new();
        for c in [
            [1.0f32, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.25, 0.5, 0.75, 1.0],
        ] {
            for s in c {
                colors.extend_from_slice(&s.to_le_bytes());
            }
        }
        let (text, bin) = color_fixture(5126, "VEC4", false, &colors);
        let import = parse_with_buffer(&text, &bin, "float4").expect("parses");
        assert_eq!(
            import.meshes[0].colors,
            vec![
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.25, 0.5, 0.75, 1.0]
            ]
        );

        // VEC3: alpha fills to 1.
        let mut colors = Vec::new();
        for c in [[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
            for s in c {
                colors.extend_from_slice(&s.to_le_bytes());
            }
        }
        let (text, bin) = color_fixture(5126, "VEC3", false, &colors);
        let import = parse_with_buffer(&text, &bin, "float3").expect("parses");
        assert_eq!(
            import.meshes[0].colors,
            vec![
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0]
            ]
        );

        // VEC2: blue fills to 0, alpha to 1.
        let mut colors = Vec::new();
        for c in [[1.0f32, 0.0], [0.0, 1.0], [0.0, 0.0]] {
            for s in c {
                colors.extend_from_slice(&s.to_le_bytes());
            }
        }
        let (text, bin) = color_fixture(5126, "VEC2", false, &colors);
        let import = parse_with_buffer(&text, &bin, "float2").expect("parses");
        assert_eq!(
            import.meshes[0].colors,
            vec![
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0]
            ]
        );
    }

    /// Normalised integer COLOR_0 divides by the sample maximum: the spec's
    /// integer colour types are always normalised.
    #[test]
    fn reads_normalized_integer_colors() {
        let colors: Vec<u8> = vec![255, 0, 0, 0, 255, 0, 0, 0, 255];
        let (text, bin) = color_fixture(5121, "VEC3", true, &colors);
        let import = parse_with_buffer(&text, &bin, "ubyte").expect("parses");
        assert_eq!(
            import.meshes[0].colors,
            vec![
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0]
            ]
        );

        let mut colors = Vec::new();
        for c in [0u16, 65535, 32768] {
            colors.extend_from_slice(&c.to_le_bytes());
            colors.extend_from_slice(&0u16.to_le_bytes());
            colors.extend_from_slice(&c.to_le_bytes());
        }
        let (text, bin) = color_fixture(5123, "VEC3", true, &colors);
        let import = parse_with_buffer(&text, &bin, "ushort").expect("parses");
        assert_eq!(import.meshes[0].colors[0], [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(import.meshes[0].colors[1][0], 1.0);
        assert!((import.meshes[0].colors[2][2] - 0.5).abs() < 1e-4);
    }

    /// A component type the spec does not allow for COLOR_0 is refused with a
    /// message naming the attribute — never a panic.
    #[test]
    fn refuses_unsupported_color_component_type() {
        let colors = vec![0u8; 12];
        let (text, bin) = color_fixture(5120, "VEC4", false, &colors);
        let err = parse_with_buffer(&text, &bin, "i8").unwrap_err();
        assert!(err.contains("COLOR_0"), "{err}");
    }
}
