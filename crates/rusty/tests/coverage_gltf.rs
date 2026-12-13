//! Coverage: glTF import — embedded and external images become textures,
//! materials carry their base colour factor and texture reference through the
//! import, and the scene-graph import path places nodes, meshes and materials
//! as scene entities.
//!
//! The fixtures live in a temp directory: a `.gltf` that references an
//! external `.bin` buffer and an external `.png` image, exactly the file
//! layout an artist exports. Everything goes through the public API.

use rusty::asset::server::AssetServer;
use rusty::asset::server::TextureHandle;
use rusty::ecs::World;
use rusty::ecs::component::MeshHandle as EcsMeshHandle;
use rusty::math::Vec3;
use rusty::scene::graph::SceneGraph;

// ---------------------------------------------------------------------------
// Fixture helpers.
// ---------------------------------------------------------------------------

/// Three f32 positions plus three u16 indices: the smallest indexed mesh.
fn triangle_bytes() -> Vec<u8> {
    let mut bytes = Vec::new();
    for v in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        for c in v {
            bytes.extend_from_slice(&c.to_le_bytes());
        }
    }
    for i in 0u16..3 {
        bytes.extend_from_slice(&i.to_le_bytes());
    }
    bytes
}

/// Write a `width` x `height` PNG filled with one colour, through the same
/// `image` crate the importer decodes with.
fn write_png(path: &std::path::Path, width: u32, height: u32, color: [u8; 4]) {
    let mut rgba = vec![0u8; (width * height * 4) as usize];
    for px in rgba.as_chunks_mut::<4>().0 {
        px.copy_from_slice(&color);
    }
    let img = image::RgbaImage::from_raw(width, height, rgba).expect("image built");
    img.save_with_format(path, image::ImageFormat::Png)
        .expect("png written");
}

/// One mesh, one material (baseColorFactor + baseColorTexture), one named
/// node, referencing an external `mesh.bin` buffer and `tex.png` image.
const SCENE_GLTF: &str = r#"{
  "asset": { "version": "2.0" },
  "scene": 0,
  "scenes": [ { "nodes": [0] } ],
  "nodes": [ { "name": "root", "mesh": 0, "translation": [1.0, 2.0, 3.0] } ],
  "meshes": [ { "name": "tri", "primitives": [ { "attributes": { "POSITION": 0 }, "indices": 1, "material": 0 } ] } ],
  "materials": [ { "name": "mat", "pbrMetallicRoughness": { "baseColorFactor": [1.0, 0.5, 0.25, 1.0], "baseColorTexture": { "index": 0 } } } ],
  "textures": [ { "source": 0 } ],
  "images": [ { "name": "tex", "uri": "tex.png", "mimeType": "image/png" } ],
  "accessors": [
    { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
    { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
  ],
  "bufferViews": [
    { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
    { "buffer": 0, "byteOffset": 36, "byteLength": 6 }
  ],
  "buffers": [ { "byteLength": 42, "uri": "mesh.bin" } ]
}"#;

/// A temp directory holding `scene.gltf`, its external `mesh.bin` and its
/// external `tex.png` (2 x 2, `[255, 128, 0, 255]`). Returns the `.gltf` path.
fn fixture(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("engine_gltf_cov_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir created");
    std::fs::write(dir.join("mesh.bin"), triangle_bytes()).expect("bin written");
    write_png(&dir.join("tex.png"), 2, 2, [255, 128, 0, 255]);
    std::fs::write(dir.join("scene.gltf"), SCENE_GLTF).expect("gltf written");
    dir.join("scene.gltf")
}

/// A file with unnamed image and material, and the image embedded in the
/// buffer itself: exercises the `image<index>` / `material<index>` default
/// names, the embedded-buffer image source and the absent-baseColorFactor
/// default colour.
const UNNAMED_GLTF: &str = r#"{
  "asset": { "version": "2.0" },
  "scene": 0,
  "scenes": [ { "nodes": [0] } ],
  "nodes": [ { "name": "root", "mesh": 0, "translation": [4.0, 5.0, 6.0] } ],
  "meshes": [ { "name": "tri", "primitives": [ { "attributes": { "POSITION": 0 }, "indices": 1, "material": 0 } ] } ],
  "materials": [ { } ],
  "textures": [ { "source": 0 } ],
  "images": [ { "bufferView": 2, "mimeType": "image/png" } ],
  "accessors": [
    { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
    { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
  ],
  "bufferViews": [
    { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
    { "buffer": 0, "byteOffset": 36, "byteLength": 6 },
    { "buffer": 0, "byteOffset": 42, "byteLength": {IMGLEN} }
  ],
  "buffers": [ { "byteLength": {TOTAL}, "uri": "data.bin" } ]
}"#;

/// The unnamed fixture: geometry, then a 1 x 1 PNG appended to the same
/// buffer. The buffer length must match the document's declaration.
fn unnamed_fixture(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("engine_gltf_cov_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir created");
    let png = dir.join("tmp.png");
    write_png(&png, 1, 1, [10, 20, 30, 255]);
    let png_bytes = std::fs::read(&png).expect("png read");
    let mut bytes = triangle_bytes();
    bytes.extend_from_slice(&png_bytes);
    std::fs::write(dir.join("data.bin"), &bytes).expect("bin written");
    // Fill the declared lengths so the document matches the file.
    let text = UNNAMED_GLTF
        .replace("{IMGLEN}", &png_bytes.len().to_string())
        .replace("{TOTAL}", &bytes.len().to_string());
    std::fs::write(dir.join("scene.gltf"), text).expect("gltf written");
    let _ = std::fs::remove_file(&png);
    dir.join("scene.gltf")
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

/// The import carries a texture for the material's baseColorTexture — and the
/// mesh keeps its material name.
#[test]
fn gltf_import_carries_texture_and_material() {
    let path = fixture("carry");
    let import = rusty::scene::gltf::parse(path.to_str().unwrap()).expect("glTF parses");
    assert_eq!(
        import.meshes[0].material.as_deref(),
        Some("mat"),
        "the mesh keeps its material name"
    );
    assert_eq!(import.materials.len(), 1);
    assert_eq!(import.materials[0].name, "mat");
    assert_eq!(
        import.materials[0].base_color,
        [1.0, 0.5, 0.25, 1.0],
        "baseColorFactor carries through"
    );
    assert_eq!(
        import.materials[0].texture.as_deref(),
        Some("tex"),
        "the baseColorTexture resolves to the image name"
    );
    assert_eq!(import.images.len(), 1);
    assert_eq!(import.images[0].name, "tex");
    assert_eq!((import.images[0].width, import.images[0].height), (2, 2));
    assert_eq!(import.images[0].rgba.len(), 2 * 2 * 4);

    let mut graph = SceneGraph::new();
    let mut world = World::new();
    let mut assets = AssetServer::new();
    let root = graph
        .import_gltf(path.to_str().unwrap(), &mut world, &mut assets)
        .expect("glTF imported");
    let dir = path.parent().unwrap().to_path_buf();

    assert!(graph.contains(root));
    let tex = assets.find("tex");
    assert!(
        tex.is_some(),
        "glTF import must carry the material's baseColorTexture as a texture"
    );
    // The mesh entity references the texture through its material index, and
    // the node carries the material name.
    let handle = world
        .get::<EcsMeshHandle>(root)
        .expect("mesh component")
        .material;
    assert_eq!(
        handle,
        tex.unwrap().0,
        "material index is the texture handle"
    );
    assert_eq!(
        graph.component(root, "Material").as_deref(),
        Some("\"mat\""),
        "the node carries its material name"
    );
    let _ = std::fs::remove_dir_all(dir);
}

/// Importing the fixture places the file's nodes, transforms, geometry and
/// materials in the scene graph, asserted exactly.
#[test]
fn gltf_import_places_scene_graph_entities() {
    let path = fixture("entities");
    let mut graph = SceneGraph::new();
    let mut world = World::new();
    let mut assets = AssetServer::new();
    let root = graph
        .import_gltf(path.to_str().unwrap(), &mut world, &mut assets)
        .expect("glTF imported");
    let dir = path.parent().unwrap().to_path_buf();

    // The node: name, transform, hierarchy.
    assert_eq!(graph.name(root), "root");
    assert_eq!(graph.position(root), Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(graph.rotation(root), [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(graph.scale(root), Vec3::ONE);
    assert_eq!(graph.children(root), Vec::new());
    assert_eq!(graph.nodes().len(), 1);
    assert_eq!(graph.world_entity(root), Some(root));

    // The mesh: vertex and index counts as the file declares them.
    let mesh = assets
        .mesh(assets.find_mesh("tri").expect("mesh registered"))
        .expect("mesh data");
    assert_eq!(mesh.positions.len(), 3);
    assert_eq!(mesh.normals.len(), 0);
    assert_eq!(mesh.uvs.len(), 0);
    assert_eq!(mesh.indices, vec![0, 1, 2]);
    let mesh_component = world.get::<EcsMeshHandle>(root).expect("mesh component");
    assert_eq!(mesh_component.mesh, assets.find_mesh("tri").unwrap().0);

    // The material: named on the node, textured through its handle.
    assert_eq!(
        graph.component(root, "Material").as_deref(),
        Some("\"mat\"")
    );
    assert_eq!(
        assets.name_of(TextureHandle(mesh_component.material)),
        "tex"
    );
    let _ = std::fs::remove_dir_all(dir);
}

/// The fixture's PNG decodes through the in-memory texture source to the
/// expected dimensions and RGBA, flagged sRGB — and a second import of the
/// same file reuses the texture slot instead of duplicating it.
#[test]
fn gltf_import_decodes_png_through_the_texture_seam() {
    let path = fixture("seam");
    let mut graph = SceneGraph::new();
    let mut world = World::new();
    let mut assets = AssetServer::new();
    graph
        .import_gltf(path.to_str().unwrap(), &mut world, &mut assets)
        .expect("glTF imported");
    let dir = path.parent().unwrap().to_path_buf();

    let tex = assets.find("tex").expect("texture registered");
    let data = assets.texture(tex).expect("texture resolved");
    assert_eq!((data.width, data.height), (2, 2));
    assert!(data.srgb, "an imported image is sRGB");
    assert_eq!(data.rgba.len(), 2 * 2 * 4);
    for px in data.rgba.chunks(4) {
        assert_eq!(px, &[255, 128, 0, 255]);
    }

    // A second import of the same file reuses the slot.
    let mut graph2 = SceneGraph::new();
    graph2
        .import_gltf(path.to_str().unwrap(), &mut world, &mut assets)
        .expect("glTF imported twice");
    assert_eq!(assets.find("tex"), Some(tex), "the slot is reused");
    assert_eq!(assets.handles().len(), 1, "no duplicate texture slot");
    let _ = std::fs::remove_dir_all(dir);
}

/// A file whose buffer or image is missing degrades to an Err naming the
/// problem — through `parse` and through the graph import — and never panics.
#[test]
fn gltf_import_degrades_on_missing_image_and_buffer() {
    let dir = std::env::temp_dir().join(format!("engine_gltf_cov_missing_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir created");

    // Missing external buffer.
    let no_buffer = dir.join("no_buffer.gltf");
    std::fs::write(
        &no_buffer,
        SCENE_GLTF.replace("\"mesh.bin\"", "\"ghost.bin\""),
    )
    .expect("gltf written");
    let err = rusty::scene::gltf::parse(no_buffer.to_str().unwrap()).unwrap_err();
    assert!(err.contains("could not import glTF"), "{err}");
    assert!(
        err.to_lowercase().contains("no such file"),
        "the error names the missing file: {err}"
    );

    // Missing external image, buffer present.
    write_png(&dir.join("tex.png"), 2, 2, [255, 128, 0, 255]);
    std::fs::write(dir.join("mesh.bin"), triangle_bytes()).expect("bin written");
    let no_image = dir.join("no_image.gltf");
    std::fs::write(
        &no_image,
        SCENE_GLTF.replace("\"tex.png\"", "\"ghost.png\""),
    )
    .expect("gltf written");
    let err = rusty::scene::gltf::parse(no_image.to_str().unwrap()).unwrap_err();
    assert!(err.contains("could not import glTF"), "{err}");
    assert!(
        err.to_lowercase().contains("no such file"),
        "the error names the missing file: {err}"
    );
    let mut graph = SceneGraph::new();
    let mut world = World::new();
    let mut assets = AssetServer::new();
    let err = graph
        .import_gltf(no_image.to_str().unwrap(), &mut world, &mut assets)
        .unwrap_err();
    assert!(err.contains("could not import glTF"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Two parses of the same file give identical imports.
#[test]
fn gltf_import_is_deterministic() {
    let path = fixture("deterministic");
    let first = rusty::scene::gltf::parse(path.to_str().unwrap()).expect("glTF parses");
    let second = rusty::scene::gltf::parse(path.to_str().unwrap()).expect("glTF parses");
    let dir = path.parent().unwrap().to_path_buf();
    assert_eq!(first, second, "two parses of one file are identical");
    let _ = std::fs::remove_dir_all(dir);
}

/// Unnamed image and material default to `image0` / `material0`, the embedded
/// buffer-view image decodes, and an untextured material keeps index 0.
#[test]
fn gltf_import_defaults_unnamed_image_and_material() {
    let path = unnamed_fixture("defaults");
    let import = rusty::scene::gltf::parse(path.to_str().unwrap()).expect("glTF parses");
    assert_eq!(import.images[0].name, "image0");
    assert_eq!((import.images[0].width, import.images[0].height), (1, 1));
    assert_eq!(import.images[0].rgba, vec![10, 20, 30, 255]);
    assert_eq!(import.materials[0].name, "material0");
    assert_eq!(import.materials[0].base_color, [1.0, 1.0, 1.0, 1.0]);
    assert_eq!(import.materials[0].texture, None);

    let mut graph = SceneGraph::new();
    let mut world = World::new();
    let mut assets = AssetServer::new();
    let root = graph
        .import_gltf(path.to_str().unwrap(), &mut world, &mut assets)
        .expect("glTF imported");
    let dir = path.parent().unwrap().to_path_buf();

    assert_eq!(graph.position(root), Vec3::new(4.0, 5.0, 6.0));
    assert_eq!(
        graph.component(root, "Material").as_deref(),
        Some("\"material0\"")
    );
    // Untextured material: the mesh entity keeps material index 0.
    assert_eq!(
        world
            .get::<EcsMeshHandle>(root)
            .expect("mesh component")
            .material,
        0
    );
    assert!(assets.find("image0").is_some(), "embedded image registered");
    let _ = std::fs::remove_dir_all(dir);
}

/// The vendored packs carry the seam data the imported-content lane needs:
/// `nature.glb` is vertex-baked (COLOR_0 arrives, non-white where authored)
/// and `forest.glb` carries one image whose bytes the import registers as a
/// resolvable texture.
#[test]
fn gltf_import_delivers_colors_and_images() {
    let nature_path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../assets/models/nature.glb"
    );
    let forest_path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../assets/models/forest.glb"
    );

    let nature = rusty::scene::gltf::parse(nature_path).expect("nature.glb parses");
    let colored = nature
        .meshes
        .iter()
        .flat_map(|m| m.colors.iter())
        .filter(|c| **c != [1.0, 1.0, 1.0, 1.0])
        .count();
    assert!(
        colored > 0,
        "nature.glb carries no non-white vertex colours"
    );

    let forest = rusty::scene::gltf::parse(forest_path).expect("forest.glb parses");
    assert_eq!(forest.images.len(), 1, "forest.glb carries one image");
    let textured = forest
        .materials
        .iter()
        .find(|m| m.texture.is_some())
        .expect("forest material is textured");
    let name = textured.texture.as_deref().unwrap();
    assert!(
        forest.images.iter().any(|i| i.name == name),
        "the material's texture reference resolves: {name}"
    );

    // The import path registers the image as a bytes texture and the handle
    // resolves to the decoded pixels.
    let mut graph = SceneGraph::new();
    let mut world = World::new();
    let mut assets = AssetServer::new();
    graph
        .import_gltf(forest_path, &mut world, &mut assets)
        .expect("forest.glb imported");
    let handle = assets.find(name).expect("image registered by name");
    let data = assets.texture(handle).expect("texture resolves");
    let image = forest.images.iter().find(|i| i.name == name).unwrap();
    assert_eq!((data.width, data.height), (image.width, image.height));
    assert_eq!(
        data.rgba, image.rgba,
        "the registered bytes are the decoded image"
    );
}
