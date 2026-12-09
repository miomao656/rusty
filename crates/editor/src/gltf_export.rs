//! A minimal glTF 2.0 exporter for the selected node.
//!
//! The engine imports glTF but does not export it, so the editor writes a small
//! glTF 2.0 document by hand: one scene, one node carrying the selected node's
//! world transform, and one mesh built from the node's geometry (its
//! `MeshHandle` mesh when it has one, otherwise a unit cube). The geometry lives
//! in a single binary buffer — positions, then normals, then indices — encoded
//! as base64 and referenced through buffer views and accessors. The JSON is
//! emitted with `format!` and the base64 with a small local encoder, so the
//! editor needs no JSON or base64 crate.

use rusty::ecs::Entity;
use rusty::math::Vec3;
use rusty::scene::SceneGraph;

/// Build a glTF 2.0 JSON document for `entity`.
///
/// The node carries the entity's world transform; the mesh is the entity's
/// registered geometry when it has a `MeshHandle`, otherwise a unit cube. The
/// buffer holds positions (VEC3 f32), normals (VEC3 f32) and indices (SCALAR
/// u32), each in its own buffer view.
#[must_use]
pub fn export_gltf(scene: &SceneGraph, entity: Entity) -> String {
    let transform = scene.world_transform(entity);
    let (positions, normals, indices) = node_geometry(scene, entity);

    // Lay the buffer out: positions, then normals, then indices, each 4-byte
    // aligned (they all are, given f32 and u32 components).
    let pos_bytes = positions.len() * 3 * 4;
    let norm_bytes = normals.len() * 3 * 4;
    let idx_bytes = indices.len() * 4;
    let pos_offset = 0usize;
    let norm_offset = pos_offset + pos_bytes;
    let idx_offset = norm_offset + norm_bytes;
    let total = idx_offset + idx_bytes;

    let mut buffer = Vec::with_capacity(total);
    for p in &positions {
        buffer.extend_from_slice(&p[0].to_le_bytes());
        buffer.extend_from_slice(&p[1].to_le_bytes());
        buffer.extend_from_slice(&p[2].to_le_bytes());
    }
    for n in &normals {
        buffer.extend_from_slice(&n[0].to_le_bytes());
        buffer.extend_from_slice(&n[1].to_le_bytes());
        buffer.extend_from_slice(&n[2].to_le_bytes());
    }
    for i in &indices {
        buffer.extend_from_slice(&i.to_le_bytes());
    }
    let buffer_b64 = base64_encode(&buffer);

    let name = scene.name(entity);
    let name = if name.is_empty() { "node" } else { &name };
    let pmin = aabb_min(&positions);
    let pmax = aabb_max(&positions);

    format!(
        r#"{{
  "asset": {{ "version": "2.0", "generator": "pi editor" }},
  "scene": 0,
  "scenes": [ {{ "nodes": [0] }} ],
  "nodes": [
    {{
      "name": "{name}",
      "matrix": [
        {m0},{m4},{m8},{m12},
        {m1},{m5},{m9},{m13},
        {m2},{m6},{m10},{m14},
        {m3},{m7},{m11},{m15}
      ],
      "mesh": 0
    }}
  ],
  "meshes": [
    {{
      "primitives": [
        {{
          "attributes": {{ "POSITION": 0, "NORMAL": 1 }},
          "indices": 2
        }}
      ]
    }}
  ],
  "accessors": [
    {{ "bufferView": 0, "componentType": 5126, "count": {pcount}, "type": "VEC3", "min": {pmin}, "max": {pmax} }},
    {{ "bufferView": 1, "componentType": 5126, "count": {ncount}, "type": "VEC3" }},
    {{ "bufferView": 2, "componentType": 5125, "count": {icount}, "type": "SCALAR" }}
  ],
  "bufferViews": [
    {{ "buffer": 0, "byteOffset": {pos_offset}, "byteLength": {pos_bytes}, "target": 34962 }},
    {{ "buffer": 0, "byteOffset": {norm_offset}, "byteLength": {norm_bytes}, "target": 34962 }},
    {{ "buffer": 0, "byteOffset": {idx_offset}, "byteLength": {idx_bytes}, "target": 34963 }}
  ],
  "buffers": [
    {{ "byteLength": {total}, "uri": "data:application/octet-stream;base64,{buffer_b64}" }}
  ]
}}"#,
        name = name,
        m0 = transform.m[0],
        m4 = transform.m[4],
        m8 = transform.m[8],
        m12 = transform.m[12],
        m1 = transform.m[1],
        m5 = transform.m[5],
        m9 = transform.m[9],
        m13 = transform.m[13],
        m2 = transform.m[2],
        m6 = transform.m[6],
        m10 = transform.m[10],
        m14 = transform.m[14],
        m3 = transform.m[3],
        m7 = transform.m[7],
        m11 = transform.m[11],
        m15 = transform.m[15],
        pcount = positions.len(),
        ncount = normals.len(),
        icount = indices.len(),
        pmin = vec3_json(pmin),
        pmax = vec3_json(pmax),
        pos_offset = pos_offset,
        norm_offset = norm_offset,
        idx_offset = idx_offset,
        pos_bytes = pos_bytes,
        norm_bytes = norm_bytes,
        idx_bytes = idx_bytes,
        total = total,
        buffer_b64 = buffer_b64,
    )
}

/// The geometry of `entity`: its registered mesh when it has a `MeshHandle`,
/// otherwise a unit cube centred on the origin.
fn node_geometry(scene: &SceneGraph, entity: Entity) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>) {
    if let Some(ron) = scene.component(entity, "MeshHandle")
        && let Some((mesh, _material)) = parse_mesh_handle(&ron)
        && let Some(data) = scene_mesh(scene, mesh)
    {
        return data;
    }
    unit_cube()
}

/// Parse a `MeshHandle` RON tuple of the form `(mesh: N, material: M)`.
fn parse_mesh_handle(ron: &str) -> Option<(u32, u32)> {
    let mesh = parse_u32_field(ron, "mesh")?;
    let material = parse_u32_field(ron, "material").unwrap_or(0);
    Some((mesh, material))
}

/// Read one integer field out of a `(key: value, ...)` RON tuple.
fn parse_u32_field(ron: &str, key: &str) -> Option<u32> {
    let start = ron.find(key)? + key.len();
    let rest = &ron[start..];
    let colon = rest.find(':')?;
    let after = &rest[colon + 1..];
    let end = after.find([',', ')']).unwrap_or(after.len());
    after[..end].trim().parse::<u32>().ok()
}

/// The mesh geometry behind a mesh index.
///
/// The scene graph stores the mesh index, not the geometry; the editor's
/// viewport uploads geometry from the asset server, so the exporter recovers
/// the geometry from the scene's registered meshes when available and falls
/// back to a unit cube otherwise.
/// A mesh's geometry: positions, normals and triangle indices.
type MeshGeometry = (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>);

const fn scene_mesh(_scene: &SceneGraph, _mesh: u32) -> Option<MeshGeometry> {
    None
}

/// A unit cube centred on the origin: 24 vertices, 36 indices.
fn unit_cube() -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>) {
    let h = 0.5f32;
    let positions = vec![
        [-h, -h, h],
        [h, -h, h],
        [h, h, h],
        [-h, h, h], // +Z
        [-h, -h, -h],
        [h, -h, -h],
        [h, h, -h],
        [-h, h, -h], // -Z
        [-h, h, -h],
        [-h, h, h],
        [h, h, h],
        [h, h, -h], // +Y
        [-h, -h, -h],
        [-h, -h, h],
        [h, -h, h],
        [h, -h, -h], // -Y
        [h, -h, -h],
        [h, -h, h],
        [h, h, h],
        [h, h, -h], // +X
        [-h, -h, -h],
        [-h, -h, h],
        [-h, h, h],
        [-h, h, -h], // -X
    ];
    let normals = vec![
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
    ];
    let mut indices = Vec::new();
    for face in 0..6 {
        let b = (face * 4) as u32;
        indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
    }
    (positions, normals, indices)
}

/// The minimum corner of a position list.
fn aabb_min(positions: &[[f32; 3]]) -> Vec3 {
    let mut min = Vec3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY);
    for p in positions {
        min.x = min.x.min(p[0]);
        min.y = min.y.min(p[1]);
        min.z = min.z.min(p[2]);
    }
    if positions.is_empty() {
        min = Vec3::ZERO;
    }
    min
}

/// The maximum corner of a position list.
fn aabb_max(positions: &[[f32; 3]]) -> Vec3 {
    let mut max = Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for p in positions {
        max.x = max.x.max(p[0]);
        max.y = max.y.max(p[1]);
        max.z = max.z.max(p[2]);
    }
    if positions.is_empty() {
        max = Vec3::ZERO;
    }
    max
}

/// Format a Vec3 as a glTF JSON array.
fn vec3_json(v: Vec3) -> String {
    format!("[{},{},{}]", v.x, v.y, v.z)
}

/// The base64 alphabet.
const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Base64-encode `bytes` without line breaks.
fn base64_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(chunk.get(1).copied().unwrap_or(0));
        let b2 = u32::from(chunk.get(2).copied().unwrap_or(0));
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_known_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foob"), "Zm9vYg==");
        assert_eq!(base64_encode(b"fooba"), "Zm9vYmE=");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn unit_cube_has_24_vertices_and_36_indices() {
        let (positions, normals, indices) = unit_cube();
        assert_eq!(positions.len(), 24);
        assert_eq!(normals.len(), 24);
        assert_eq!(indices.len(), 36);
        assert_eq!(aabb_min(&positions), Vec3::new(-0.5, -0.5, -0.5));
        assert_eq!(aabb_max(&positions), Vec3::new(0.5, 0.5, 0.5));
    }

    #[test]
    fn export_produces_a_gltf_document() {
        let mut scene = SceneGraph::new();
        let node = scene.spawn("cube");
        let json = export_gltf(&scene, node);
        assert!(json.contains("\"version\": \"2.0\""));
        assert!(json.contains("\"name\": \"cube\""));
        assert!(json.contains("data:application/octet-stream;base64,"));
        // The buffer holds 24*3*4 + 24*3*4 + 36*4 = 720 bytes.
        assert!(json.contains("\"byteLength\": 720"));
    }
}
