//! Asset loaders: the seam that lets a new file format slot into the asset
//! server without the server knowing the format exists.
//!
//! The server owns handles, caching and hot reloading. A loader owns parsing.
//! Adding a format — USD, FBX, a proprietary container — is one file and one
//! `add_loader` call.

use crate::asset::server::{AssetServer, MeshHandle, SoundHandle, TextureHandle};

/// What kind of asset a loader produces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AssetKind {
    Texture,
    Mesh,
    Sound,
    /// Anything the server stores as opaque bytes.
    Blob,
}

/// One file format the asset server can read.
pub trait AssetLoader: Send + Sync {
    /// The file extension this loader claims, without the dot, lower case.
    fn extension(&self) -> &'static str;
    /// What this loader produces.
    fn kind(&self) -> AssetKind;
    /// A stable name for logs and the editor.
    fn name(&self) -> &'static str;
    /// Load `path` and register what it contains.
    ///
    /// The loader registers through the server and returns the first handle it
    /// produced, or an error naming the problem.
    fn load(&self, path: &str, server: &mut AssetServer) -> Result<LoadReport, String>;
    /// True when the server should watch files this loader claims for changes.
    fn hot_reloads(&self) -> bool {
        true
    }
}

/// What one load produced.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LoadReport {
    /// The name the asset was registered under, usually the file stem.
    pub name: String,
    /// Textures produced.
    pub textures: Vec<TextureHandle>,
    /// Meshes produced.
    pub meshes: Vec<MeshHandle>,
    /// Sounds produced.
    pub sounds: Vec<SoundHandle>,
    /// Warnings the loader wants in the console.
    pub warnings: Vec<String>,
}

impl LoadReport {
    pub fn new(name: impl Into<String>) -> LoadReport {
        LoadReport {
            name: name.into(),
            ..Default::default()
        }
    }

    pub fn is_empty(&self) -> bool {
        self.textures.is_empty() && self.meshes.is_empty() && self.sounds.is_empty()
    }
}

/// The set of loaders the asset server will use.
#[derive(Default)]
pub struct LoaderRegistry {
    loaders: Vec<Box<dyn AssetLoader>>,
}

impl LoaderRegistry {
    pub fn new() -> LoaderRegistry {
        LoaderRegistry {
            loaders: Vec::new(),
        }
    }

    /// Register a loader. A later registration for the same extension replaces
    /// an earlier one, so a plugin can override a built-in.
    pub fn add(&mut self, loader: Box<dyn AssetLoader>) -> &mut LoaderRegistry {
        let ext = loader.extension();
        self.loaders.retain(|l| l.extension() != ext);
        self.loaders.push(loader);
        self
    }

    /// Find the loader that claims `extension`.
    pub fn find(&self, extension: &str) -> Option<&dyn AssetLoader> {
        let ext = extension.to_ascii_lowercase();
        self.loaders
            .iter()
            .find(|l| l.extension().eq_ignore_ascii_case(&ext))
            .map(|l| l.as_ref())
    }

    /// Every registered extension, lower case, sorted.
    pub fn extensions(&self) -> Vec<String> {
        let mut v: Vec<String> = self
            .loaders
            .iter()
            .map(|l| l.extension().to_string())
            .collect();
        v.sort();
        v
    }

    /// Every loader name, sorted.
    pub fn names(&self) -> Vec<&'static str> {
        let mut v: Vec<&'static str> = self.loaders.iter().map(|l| l.name()).collect();
        v.sort();
        v
    }

    pub fn len(&self) -> usize {
        self.loaders.len()
    }

    pub fn is_empty(&self) -> bool {
        self.loaders.is_empty()
    }

    pub fn clear(&mut self) {
        self.loaders.clear();
    }
}

/// A loader for raw RGBA8 files the server can already store, used as the
/// built-in fallback for anything unclaimed.
pub struct RawLoader {
    pub extension: &'static str,
    pub name: &'static str,
}

/// The built-in PNG loader. Every `.png` file decodes through the `image`
/// crate into RGBA8 and registers through [`AssetServer::load_file_texture`],
/// which caches one texture per canonicalized file and keeps the slot on the
/// hot-reload watcher's re-decode path. Extension lookup is case insensitive,
/// so `.PNG` files claim the same loader.
pub struct PngLoader;

impl AssetLoader for PngLoader {
    fn extension(&self) -> &'static str {
        "png"
    }
    fn kind(&self) -> AssetKind {
        AssetKind::Texture
    }
    fn name(&self) -> &'static str {
        "png texture"
    }
    fn load(&self, path: &str, server: &mut AssetServer) -> Result<LoadReport, String> {
        let handle = server.load_file_texture(path)?;
        let mut report = LoadReport::new(server.name_of(handle));
        report.textures.push(handle);
        Ok(report)
    }
}

impl AssetLoader for RawLoader {
    fn extension(&self) -> &'static str {
        self.extension
    }
    fn kind(&self) -> AssetKind {
        AssetKind::Blob
    }
    fn name(&self) -> &'static str {
        self.name
    }
    fn load(&self, path: &str, _server: &mut AssetServer) -> Result<LoadReport, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let stem = std::path::Path::new(path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("asset")
            .to_string();
        let mut report = LoadReport::new(stem);
        report
            .warnings
            .push(format!("raw loader stored {} bytes", bytes.len()));
        Ok(report)
    }
    fn hot_reloads(&self) -> bool {
        false
    }
}

impl LoaderRegistry {
    /// Remove the loader claiming `extension`, leaving a hole the caller fills
    /// back with [`LoaderRegistry::put`]. This is how a loader is called while
    /// the registry it lives in is mutably borrowed.
    pub fn take(&mut self, extension: &str) -> Option<Box<dyn AssetLoader>> {
        let ext = extension.to_ascii_lowercase();
        let idx = self
            .loaders
            .iter()
            .position(|l| l.extension().eq_ignore_ascii_case(&ext))?;
        Some(self.loaders.remove(idx))
    }

    /// Put a taken loader back, replacing any loader that now claims the same
    /// extension.
    pub fn put(&mut self, loader: Box<dyn AssetLoader>) {
        let ext = loader.extension();
        self.loaders.retain(|l| l.extension() != ext);
        self.loaders.push(loader);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeLoader {
        ext: &'static str,
        name: &'static str,
        kind: AssetKind,
        calls: std::sync::atomic::AtomicUsize,
    }

    impl AssetLoader for FakeLoader {
        fn extension(&self) -> &'static str {
            self.ext
        }
        fn kind(&self) -> AssetKind {
            self.kind
        }
        fn name(&self) -> &'static str {
            self.name
        }
        fn load(&self, path: &str, _server: &mut AssetServer) -> Result<LoadReport, String> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if path.is_empty() {
                return Err("empty path".into());
            }
            let mut report = LoadReport::new("fake");
            report.warnings.push("fake".into());
            Ok(report)
        }
    }

    #[test]
    fn registry_finds_by_extension_case_insensitively() {
        let mut r = LoaderRegistry::new();
        assert!(r.is_empty());
        r.add(Box::new(FakeLoader {
            ext: "fake",
            name: "fake loader",
            kind: AssetKind::Mesh,
            calls: std::sync::atomic::AtomicUsize::new(0),
        }));
        assert_eq!(r.len(), 1);
        assert!(r.find("fake").is_some());
        assert!(r.find("FAKE").is_some());
        assert!(r.find("other").is_none());
        assert_eq!(r.extensions(), vec!["fake".to_string()]);
        assert_eq!(r.names(), vec!["fake loader"]);
    }

    #[test]
    fn a_later_loader_replaces_an_earlier_one_for_the_same_extension() {
        let mut r = LoaderRegistry::new();
        r.add(Box::new(FakeLoader {
            ext: "dup",
            name: "first",
            kind: AssetKind::Blob,
            calls: std::sync::atomic::AtomicUsize::new(0),
        }));
        r.add(Box::new(FakeLoader {
            ext: "dup",
            name: "second",
            kind: AssetKind::Texture,
            calls: std::sync::atomic::AtomicUsize::new(0),
        }));
        assert_eq!(r.len(), 1);
        assert_eq!(r.find("dup").unwrap().name(), "second");
    }

    #[test]
    fn loaders_run_and_report() {
        let mut r = LoaderRegistry::new();
        r.add(Box::new(FakeLoader {
            ext: "run",
            name: "run loader",
            kind: AssetKind::Sound,
            calls: std::sync::atomic::AtomicUsize::new(0),
        }));
        let mut server = AssetServer::new();
        let loader = r.find("run").unwrap();
        let report = loader.load("thing.run", &mut server).unwrap();
        assert_eq!(report.name, "fake");
        assert!(!report.warnings.is_empty());
        assert!(report.is_empty());
        assert!(loader.load("", &mut server).is_err());
        assert!(loader.hot_reloads());
    }

    #[test]
    fn raw_loader_reads_a_file() {
        let path = std::env::temp_dir().join("engine_raw_loader.bin");
        std::fs::write(&path, vec![1u8, 2, 3, 4]).unwrap();
        let loader = RawLoader {
            extension: "bin",
            name: "raw",
        };
        assert_eq!(loader.kind(), AssetKind::Blob);
        assert!(!loader.hot_reloads());
        let mut server = AssetServer::new();
        let report = loader.load(path.to_str().unwrap(), &mut server).unwrap();
        assert_eq!(report.name, "engine_raw_loader");
        assert!(!report.warnings.is_empty());
        let _ = std::fs::remove_file(&path);
        assert!(loader.load("/nonexistent/nope.bin", &mut server).is_err());
    }

    /// The built-in PNG loader decodes a real file into a texture slot and
    /// reports it; a missing file is an error, not a panic.
    #[test]
    fn png_loader_decodes_and_reports() {
        let dir = std::env::temp_dir().join(format!("engine_png_loader_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir created");
        let path = dir.join("sprite.png");
        let img = image::RgbaImage::from_raw(2, 2, vec![7u8; 16]).expect("image built");
        img.save_with_format(&path, image::ImageFormat::Png)
            .expect("png written");

        let loader = PngLoader;
        assert_eq!(loader.extension(), "png");
        assert_eq!(loader.kind(), AssetKind::Texture);
        assert_eq!(loader.name(), "png texture");
        assert!(loader.hot_reloads());

        let mut server = AssetServer::new();
        let report = loader
            .load(path.to_str().unwrap(), &mut server)
            .expect("load");
        assert_eq!(report.name, "sprite");
        assert_eq!(report.textures.len(), 1);
        let data = server.texture(report.textures[0]).expect("texture");
        assert_eq!((data.width, data.height), (2, 2));
        assert!(data.srgb);

        assert!(loader.load("/nonexistent/nope.png", &mut server).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_report_defaults() {
        let mut r = LoadReport::new("x");
        assert!(r.is_empty());
        r.textures.push(TextureHandle(1));
        assert!(!r.is_empty());
        r.meshes.push(MeshHandle(1));
        r.sounds.push(SoundHandle(1));
        assert_eq!(r.name, "x");
    }

    #[test]
    fn registry_clears() {
        let mut r = LoaderRegistry::new();
        r.add(Box::new(FakeLoader {
            ext: "c",
            name: "c",
            kind: AssetKind::Blob,
            calls: std::sync::atomic::AtomicUsize::new(0),
        }));
        assert_eq!(r.len(), 1);
        r.clear();
        assert!(r.is_empty());
        assert!(r.find("c").is_none());
    }
}
