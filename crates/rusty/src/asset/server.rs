//! Asset server: stable typed handles over textures, meshes and sound clips.
//!
//! Every asset lives in its own vector and is addressed by a `Copy` handle
//! holding its index. Nothing removes a slot, so a handle never dangles: an
//! asset that is replaced keeps its index and the old handle still resolves.
//! Procedural textures are generated lazily — on the first [`AssetServer::texture`]
//! call, not at registration — so registering a hundred materials at startup
//! costs nothing until something actually samples one.
//!
//! File textures can also be prefetched asynchronously
//! ([`AssetServer::load_file_texture_async`], plan §A3): the call registers a
//! slot immediately — [`texture::placeholder`] pixels, valid handle — spawns
//! one worker thread running the same read+decode as the synchronous loader,
//! and returns without touching the disk. The caller collects the decode with
//! [`AssetServer::poll_async`] (per frame) or [`AssetServer::wait_async`]
//! (blocking, with a timeout); on success the slot becomes a normal file
//! texture, on failure it keeps the placeholder and
//! [`AssetServer::async_error`] names the problem. Only file-texture decode
//! is async: mesh and sound import stay on the calling thread.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use crate::asset::hot_reload::{HotChangeKind, HotReloader};
use crate::asset::texture::{self, TexId, TextureData};
use crate::audio::Clip;

/// Handle to a texture in the [`AssetServer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TextureHandle(pub u32);

/// Handle to a mesh in the [`AssetServer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MeshHandle(pub u32);

/// Handle to a sound clip in the [`AssetServer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SoundHandle(pub u32);

/// Static triangle geometry: parallel position, normal and UV arrays plus an
/// indexed triangle list.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshData {
    /// Vertex positions.
    pub positions: Vec<[f32; 3]>,
    /// Vertex normals, parallel to `positions`.
    pub normals: Vec<[f32; 3]>,
    /// Texture coordinates, parallel to `positions`.
    pub uvs: Vec<[f32; 2]>,
    /// Triangle indices into `positions`.
    pub indices: Vec<u32>,
}

/// Where a texture's pixels come from, resolved on first fetch.
#[derive(Clone, Debug)]
enum TextureSource {
    /// A procedural material generated at `size` x `size`.
    Procedural { id: TexId, size: u32 },
    /// Pixels handed in by the caller.
    Rgba {
        width: u32,
        height: u32,
        rgba: Vec<u8>,
    },
    /// A PNG file on disk, re-read on every regeneration.
    ///
    /// `path` is the path as given at registration - the hot-reload watcher
    /// reports changes in those terms - while `key` is the canonicalized path
    /// the import cache is keyed on.
    Png { path: String, key: String },
    /// An async prefetch whose worker decode has not been collected yet.
    /// Carries the same `path`/`key` pair as [`TextureSource::Png`]; the
    /// slot's `data` holds the placeholder while this lasts.
    Pending { path: String, key: String },
    /// An async prefetch whose worker decode failed. `error` is the message
    /// the synchronous loader would have returned (it names the path); the
    /// slot keeps the placeholder pixels. The failure is sticky: the
    /// canonical-path cache keeps returning this slot (see
    /// `load_file_texture`).
    Failed { key: String, error: String },
    /// Pixels an importer already decoded (the glTF image path): handed out
    /// as-is, never regenerated and never re-read from disk.
    Bytes { data: TextureData },
}

/// One registered texture and its resolved pixels, if they have been resolved.
struct TextureSlot {
    name: String,
    source: TextureSource,
    data: Option<TextureData>,
}

/// One registered mesh.
struct MeshSlot {
    name: String,
    data: MeshData,
}

/// One registered sound clip.
struct ClipSlot {
    name: String,
    clip: Clip,
}

/// Lazy texture generations performed since the process started. Tests read
/// this to prove a texture is generated once and then cached.
static GENERATED: AtomicU64 = AtomicU64::new(0);

/// How many lazy texture generations have run so far.
pub fn generated_textures() -> u64 {
    GENERATED.load(Ordering::SeqCst)
}

/// The asset server: textures, meshes, clips and the hot reload watcher.
pub struct AssetServer {
    textures: Vec<TextureSlot>,
    meshes: Vec<MeshSlot>,
    clips: Vec<ClipSlot>,
    reloader: HotReloader,
    /// Sends one tagged result per async prefetch worker. The server keeps
    /// its own sender clone, so the channel stays open (never reports
    /// disconnected) for as long as the server lives; dropping the server
    /// drops the receiver with it and a late worker's `send` simply fails.
    async_sender: mpsc::Sender<(u32, Result<TextureData, String>)>,
    /// Completed async decodes, tagged with their slot index, collected by
    /// `poll_async`/`wait_async`.
    async_receiver: mpsc::Receiver<(u32, Result<TextureData, String>)>,
    /// Plugin-registered loaders, keyed by file extension.
    pub loaders: crate::asset::loader::LoaderRegistry,
}

impl Default for AssetServer {
    fn default() -> Self {
        let (async_sender, async_receiver) = mpsc::channel();
        let mut server = AssetServer {
            textures: Vec::new(),
            meshes: Vec::new(),
            clips: Vec::new(),
            reloader: HotReloader::new(),
            async_sender,
            async_receiver,
            loaders: crate::asset::loader::LoaderRegistry::new(),
        };
        // The PNG loader ships with the server: `.png` (case-insensitive)
        // imports through `AssetServer::load` and `load_file_texture`.
        server
            .loaders
            .add(Box::new(crate::asset::loader::PngLoader));
        server
    }
}

impl AssetServer {
    /// An empty server.
    pub fn new() -> AssetServer {
        AssetServer::default()
    }

    /// Resolve a texture source into pixels, counting the generation.
    fn generate(source: &TextureSource) -> Option<TextureData> {
        let data = match source {
            TextureSource::Procedural { id, size } => texture::albedo(*id, *size),
            TextureSource::Rgba {
                width,
                height,
                rgba,
            } => TextureData {
                width: *width,
                height: *height,
                rgba: rgba.clone(),
                has_alpha: rgba.chunks(4).any(|px| px[3] != 255),
                // The renderer samples every upload as `Rgba8UnormSrgb`, so
                // caller-provided texels are sRGB by the engine's contract.
                srgb: true,
            },
            TextureSource::Png { path, .. } => read_png(path).ok()?,
            // A pending or failed prefetch resolves to the placeholder. In
            // practice `texture()` never reaches here for those states (the
            // slot already carries the placeholder), but generation stays
            // total rather than panicking on an unexpected `data: None`.
            TextureSource::Pending { .. } | TextureSource::Failed { .. } => texture::placeholder(),
            TextureSource::Bytes { data } => data.clone(),
        };
        GENERATED.fetch_add(1, Ordering::SeqCst);
        Some(data)
    }

    /// Register a procedural material texture, generated on first fetch.
    pub fn add_procedural_texture(&mut self, name: &str, id: TexId, size: u32) -> TextureHandle {
        let handle = TextureHandle(self.textures.len() as u32);
        self.textures.push(TextureSlot {
            name: name.to_string(),
            source: TextureSource::Procedural { id, size },
            data: None,
        });
        handle
    }

    /// Register raw RGBA8 pixels, handed out on first fetch.
    pub fn add_rgba_texture(
        &mut self,
        name: &str,
        width: u32,
        height: u32,
        rgba: Vec<u8>,
    ) -> TextureHandle {
        let handle = TextureHandle(self.textures.len() as u32);
        self.textures.push(TextureSlot {
            name: name.to_string(),
            source: TextureSource::Rgba {
                width,
                height,
                rgba,
            },
            data: None,
        });
        handle
    }

    /// Read an image file and register it as a texture.
    ///
    /// The decoder sniffs the format (PNG and JPEG under the current
    /// `image` features) — the name is format-agnostic because it always
    /// was sniffing. Delegates to [`AssetServer::load_file_texture`], which
    /// caches one texture per canonicalized file; the name is kept for the
    /// editor's content import.
    ///
    /// # Errors
    ///
    /// Returns a message naming the problem when the file cannot be read or
    /// decoded.
    pub fn load_file_image(&mut self, path: &str) -> Result<TextureHandle, String> {
        self.load_file_texture(path)
    }

    /// Load a file texture (PNG) into a handle, cached by canonicalized path.
    ///
    /// The same file reached through any path spelling loads once: a second
    /// call whose path canonicalizes to an already-registered file returns
    /// that file's handle instead of registering a second slot. The registered
    /// path is kept as given - the hot-reload watcher reports changes in the
    /// terms the watch was started with - while the cache keys on the
    /// canonical form.
    ///
    /// The cache covers all three file-texture states: a path already
    /// registered by [`AssetServer::load_file_texture_async`] returns its
    /// existing handle whether that prefetch is still pending (placeholder
    /// pixels), has completed, or has failed (placeholder pixels plus an
    /// [`AssetServer::async_error`] message). A failed prefetch is therefore
    /// sticky for this server: re-issuing the synchronous load does not retry
    /// the decode; use a fresh `AssetServer` (or fix the file and restart) to
    /// retry.
    ///
    /// # Errors
    ///
    /// Returns a message naming the problem when the file cannot be read or
    /// decoded; a failed import registers no slot.
    pub fn load_file_texture(&mut self, path: &str) -> Result<TextureHandle, String> {
        let key = canonical_key(path);
        if let Some(i) = self.png_slot_by_key(&key) {
            return Ok(TextureHandle(i as u32));
        }
        let data = read_png(path)?;
        let handle = TextureHandle(self.textures.len() as u32);
        self.textures.push(TextureSlot {
            name: name_of_path(path),
            source: TextureSource::Png {
                path: path.to_string(),
                key,
            },
            data: Some(data),
        });
        Ok(handle)
    }

    /// Read an image file in the background and register it as a texture.
    ///
    /// The async twin of [`AssetServer::load_file_image`], with the same
    /// format sniffing. Delegates to
    /// [`AssetServer::load_file_texture_async`].
    pub fn load_file_image_async(&mut self, path: &str) -> TextureHandle {
        self.load_file_texture_async(path)
    }

    /// Prefetch a file texture (PNG) in the background, returning a valid
    /// handle immediately (plan §A3).
    ///
    /// The path is canonicalized exactly as in
    /// [`AssetServer::load_file_texture`]. If a slot already exists for that
    /// canonical key — ready, pending, or failed — its handle is returned and
    /// no new decode starts. Otherwise a slot is registered at once with
    /// [`texture::placeholder`] pixels and one worker thread is spawned to
    /// run the same read+decode as the synchronous loader; the worker sends
    /// its `Result` back over a channel tagged with the slot index. The call
    /// never blocks on I/O and never fails: a missing or corrupt file is
    /// reported later through [`AssetServer::async_error`], after
    /// [`AssetServer::poll_async`]/[`AssetServer::wait_async`] collects the
    /// job (the slot then reads as failed, keeping the placeholder).
    ///
    /// Until the job is collected the slot is *pending*
    /// ([`AssetServer::is_async_pending`]) — including after the worker has
    /// finished but before collection, so the state is deterministic. On
    /// collection the source becomes a plain file texture
    /// (`TextureSource::Png`), so `texture()` and hot reload apply as usual.
    /// Dropping the server while a worker runs is safe: the worker's send
    /// simply fails and the thread exits.
    pub fn load_file_texture_async(&mut self, path: &str) -> TextureHandle {
        let key = canonical_key(path);
        if let Some(i) = self.png_slot_by_key(&key) {
            return TextureHandle(i as u32);
        }
        let index = self.textures.len() as u32;
        self.textures.push(TextureSlot {
            name: name_of_path(path),
            source: TextureSource::Pending {
                path: path.to_string(),
                key: key.clone(),
            },
            data: Some(texture::placeholder()),
        });
        let sender = self.async_sender.clone();
        let worker_path = path.to_string();
        let spawned = std::thread::Builder::new()
            .name("rusty-asset-decode".to_string())
            .spawn(move || {
                let result = read_png(&worker_path);
                // A dropped server drops the receiver; the send failing is
                // the correct, silent end for a late worker.
                let _ = sender.send((index, result));
            });
        if let Err(e) = spawned {
            self.textures[index as usize].source = TextureSource::Failed {
                key,
                error: format!("could not start texture decode for {path}: {e}"),
            };
        }
        TextureHandle(index)
    }

    /// Whether `handle` is an async prefetch that has not been collected yet.
    ///
    /// A completed worker job stays "pending" until [`AssetServer::poll_async`]
    /// or [`AssetServer::wait_async`] collects it, so callers see one
    /// deterministic transition. Unknown handles are not pending.
    pub fn is_async_pending(&self, handle: TextureHandle) -> bool {
        matches!(
            self.textures.get(handle.0 as usize).map(|s| &s.source),
            Some(TextureSource::Pending { .. })
        )
    }

    /// The failure message of a failed async prefetch, if any.
    ///
    /// The wording is the same message the synchronous loader returns
    /// (`read_png` names the path and the problem). `None` for ready,
    /// pending, unknown, and non-file textures.
    pub fn async_error(&self, handle: TextureHandle) -> Option<&str> {
        match self.textures.get(handle.0 as usize).map(|s| &s.source) {
            Some(TextureSource::Failed { error, .. }) => Some(error),
            _ => None,
        }
    }

    /// Install one collected worker result into its slot.
    ///
    /// Success turns the slot into a plain file texture with the decoded
    /// pixels and returns its handle; failure turns it into the failed state
    /// recorded in [`AssetServer::async_error`] and returns `None`. A result
    /// for a slot that is no longer pending (defensive: one job per slot, so
    /// this cannot happen through the public API) is dropped.
    fn apply_async_completion(
        &mut self,
        index: u32,
        result: Result<TextureData, String>,
    ) -> Option<TextureHandle> {
        let i = index as usize;
        let (path, key) = match &self.textures.get(i)?.source {
            TextureSource::Pending { path, key } => (path.clone(), key.clone()),
            _ => return None,
        };
        match result {
            Ok(data) => {
                let slot = &mut self.textures[i];
                slot.source = TextureSource::Png { path, key };
                slot.data = Some(data);
                Some(TextureHandle(index))
            }
            Err(error) => {
                self.textures[i].source = TextureSource::Failed { key, error };
                None
            }
        }
    }

    /// Collect every async decode that has completed, without blocking.
    ///
    /// Each success installs its pixels (the slot becomes a normal file
    /// texture) and its handle is returned here, once; each failure installs
    /// the failed state (placeholder pixels kept, message in
    /// [`AssetServer::async_error`]) and is *not* returned — only successes
    /// are reported by this call. Handles that are still decoding stay
    /// pending and are reported by a later call.
    pub fn poll_async(&mut self) -> Vec<TextureHandle> {
        let mut ready = Vec::new();
        while let Ok((index, result)) = self.async_receiver.try_recv() {
            if let Some(handle) = self.apply_async_completion(index, result) {
                ready.push(handle);
            }
        }
        ready
    }

    /// Block until `handle`'s prefetch completes or `timeout` elapses.
    ///
    /// Returns `true` when the texture is ready: a handle that decodes during
    /// the wait, and any already-ready (non-pending, non-failed) handle —
    /// including one already collected — return `true` immediately. Returns
    /// `false` for an unknown handle, a failed prefetch (whenever it failed),
    /// and on timeout while still pending (the job keeps running and a later
    /// `poll_async`/`wait_async` can still collect it). Completions for other
    /// handles that arrive during the wait are collected on the way, exactly
    /// as [`AssetServer::poll_async`] would, so waiting on one handle never
    /// starves or loses another. A zero timeout collects an already-queued
    /// completion (via one non-blocking drain) and otherwise returns at once.
    pub fn wait_async(&mut self, handle: TextureHandle, timeout: Duration) -> bool {
        if !self.is_async_pending(handle) {
            return self.textures.get(handle.0 as usize).is_some()
                && self.async_error(handle).is_none();
        }
        let started = Instant::now();
        loop {
            let remaining = timeout.saturating_sub(started.elapsed());
            match self.async_receiver.recv_timeout(remaining) {
                Ok((index, result)) => {
                    let collected = self.apply_async_completion(index, result);
                    if index == handle.0 {
                        return collected.is_some();
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    // A result may have been queued as the deadline passed
                    // (and a zero timeout never blocks in `recv_timeout`):
                    // drain once non-blocking before answering.
                    self.poll_async();
                    return !self.is_async_pending(handle) && self.async_error(handle).is_none();
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    // Unreachable while the server holds its sender clone,
                    // but degrade to the slot's actual state, never panic.
                    return !self.is_async_pending(handle)
                        && self.async_error(handle).is_none()
                        && self.textures.get(handle.0 as usize).is_some();
                }
            }
        }
    }

    /// Register already-decoded RGBA8 texels — the in-memory source the glTF
    /// importer uses for embedded and external images alike. Like every other
    /// source the pixels resolve on the first [`AssetServer::texture`] call;
    /// the generation hands them out verbatim, keeping the caller's `srgb`
    /// and `has_alpha` decisions.
    ///
    /// Cached by name: a second registration under the same name returns the
    /// first slot's handle instead of adding a duplicate, so importing the
    /// same glTF file twice reuses its textures. The data resolves as-is —
    /// `srgb` and `has_alpha` are the caller's decision, recorded verbatim.
    pub fn add_bytes_texture(&mut self, name: &str, data: TextureData) -> TextureHandle {
        if let Some(i) = self.bytes_slot_by_name(name) {
            return TextureHandle(i as u32);
        }
        let handle = TextureHandle(self.textures.len() as u32);
        self.textures.push(TextureSlot {
            name: name.to_string(),
            source: TextureSource::Bytes { data: data.clone() },
            data: None,
        });
        handle
    }

    /// The pixels of a texture, generating them on the first call.
    ///
    /// A pending or failed async prefetch returns its
    /// [`texture::placeholder`] pixels (collection through
    /// [`AssetServer::poll_async`]/[`AssetServer::wait_async`] swaps in the
    /// decoded bytes). Returns `None` for an unknown handle, or for a PNG
    /// whose file has gone missing since it was registered.
    pub fn texture(&mut self, handle: TextureHandle) -> Option<&TextureData> {
        let i = handle.0 as usize;
        if self.textures.get(i).map(|s| s.data.is_none()) == Some(true) {
            let source = self.textures[i].source.clone();
            let data = AssetServer::generate(&source);
            self.textures[i].data = data;
        }
        self.textures.get(i)?.data.as_ref()
    }

    /// The first texture registered under `name`.
    pub fn find(&self, name: &str) -> Option<TextureHandle> {
        self.textures
            .iter()
            .position(|s| s.name == name)
            .map(|i| TextureHandle(i as u32))
    }

    /// The registered name of a texture, or the empty string for an unknown handle.
    pub fn name_of(&self, handle: TextureHandle) -> String {
        self.textures
            .get(handle.0 as usize)
            .map(|s| s.name.clone())
            .unwrap_or_default()
    }

    /// Every registered texture handle, in registration order.
    pub fn handles(&self) -> Vec<TextureHandle> {
        (0..self.textures.len())
            .map(|i| TextureHandle(i as u32))
            .collect()
    }

    /// Register static geometry under `name`.
    pub fn add_mesh(
        &mut self,
        name: &str,
        positions: Vec<[f32; 3]>,
        normals: Vec<[f32; 3]>,
        uvs: Vec<[f32; 2]>,
        indices: Vec<u32>,
    ) -> MeshHandle {
        let handle = MeshHandle(self.meshes.len() as u32);
        self.meshes.push(MeshSlot {
            name: name.to_string(),
            data: MeshData {
                positions,
                normals,
                uvs,
                indices,
            },
        });
        handle
    }

    /// The geometry behind a mesh handle.
    pub fn mesh(&self, handle: MeshHandle) -> Option<&MeshData> {
        self.meshes.get(handle.0 as usize).map(|s| &s.data)
    }

    /// The first mesh registered under `name`.
    pub fn find_mesh(&self, name: &str) -> Option<MeshHandle> {
        self.meshes
            .iter()
            .position(|s| s.name == name)
            .map(|i| MeshHandle(i as u32))
    }

    /// Every registered mesh handle, in registration order.
    pub fn meshes(&self) -> Vec<MeshHandle> {
        (0..self.meshes.len())
            .map(|i| MeshHandle(i as u32))
            .collect()
    }

    /// Register a sound clip under `name`.
    pub fn add_clip(&mut self, name: &str, clip: Clip) -> SoundHandle {
        let handle = SoundHandle(self.clips.len() as u32);
        self.clips.push(ClipSlot {
            name: name.to_string(),
            clip,
        });
        handle
    }

    /// Read a WAV file, decode it (see [`crate::audio::wav::decode_wav`]),
    /// and register it as a sound clip under the file's stem. Play it back
    /// with `Engine::play_sound`.
    ///
    /// # Errors
    ///
    /// Returns a message naming the path and the problem when the file
    /// cannot be read or is not a decodable WAV; a failed load registers
    /// no slot.
    pub fn load_file_sound(&mut self, path: &str) -> Result<SoundHandle, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("could not read sound {path}: {e}"))?;
        let clip = crate::audio::wav::decode_wav(&bytes)
            .map_err(|e| format!("could not decode sound {path}: {e}"))?;
        Ok(self.add_clip(&name_of_path(path), clip))
    }

    /// The clip behind a sound handle.
    pub fn clip(&self, handle: SoundHandle) -> Option<&Clip> {
        self.clips.get(handle.0 as usize).map(|s| &s.clip)
    }

    /// The first clip registered under `name`.
    pub fn find_clip(&self, name: &str) -> Option<SoundHandle> {
        self.clips
            .iter()
            .position(|s| s.name == name)
            .map(|i| SoundHandle(i as u32))
    }

    /// Every registered clip handle, in registration order.
    pub fn clips(&self) -> Vec<SoundHandle> {
        (0..self.clips.len())
            .map(|i| SoundHandle(i as u32))
            .collect()
    }

    /// Begin watching `path` for asset changes.
    ///
    /// # Errors
    ///
    /// Returns a message naming the problem when the watcher cannot start.
    pub fn watch(&mut self, path: &str) -> Result<(), String> {
        self.reloader.watch(path)
    }

    /// Stop watching for asset changes.
    pub fn unwatch(&mut self) {
        self.reloader.unwatch();
    }

    /// Poll the watcher and refresh every PNG texture whose file changed.
    ///
    /// `watch` gates the poll: passing false skips it and returns nothing, so a
    /// paused editor stops touching the disk. Returns the changed paths.
    pub fn poll_hot_reload(&mut self, watch: bool) -> Vec<String> {
        if !watch {
            return Vec::new();
        }
        let mut changed = Vec::new();
        for change in self.reloader.poll() {
            if let Some(i) = self.png_slot_for(&change.path) {
                let source = self.textures[i].source.clone();
                self.textures[i].data = match change.kind {
                    HotChangeKind::Removed => None,
                    _ => AssetServer::generate(&source),
                };
            }
            changed.push(change.path);
        }
        changed
    }

    /// Index of the PNG texture registered from `path`, if any.
    fn png_slot_for(&self, path: &str) -> Option<usize> {
        self.textures
            .iter()
            .position(|s| matches!(&s.source, TextureSource::Png { path: p, .. } if p == path))
    }

    /// Index of the PNG texture whose canonicalized cache key is `key`, if
    /// any. This is the import cache lookup; `png_slot_for` matches the
    /// as-given path the watcher reports instead. All three file-texture
    /// states key here — ready (`Png`), still-decoding (`Pending`), and
    /// failed (`Failed`) — so a path loads (or prefetches) exactly once per
    /// server however it is spelled.
    fn png_slot_by_key(&self, key: &str) -> Option<usize> {
        self.textures.iter().position(|s| match &s.source {
            TextureSource::Png { key: k, .. }
            | TextureSource::Pending { key: k, .. }
            | TextureSource::Failed { key: k, .. } => k == key,
            _ => false,
        })
    }

    /// Index of the in-memory texture registered under `name`, if any.
    fn bytes_slot_by_name(&self, name: &str) -> Option<usize> {
        self.textures
            .iter()
            .position(|s| s.name == name && matches!(s.source, TextureSource::Bytes { .. }))
    }
}

/// Read a PNG file into RGBA8 texels.
///
/// # Errors
///
/// Returns a message naming the problem when the file cannot be read or decoded.
fn read_png(path: &str) -> Result<TextureData, String> {
    let image = image::ImageReader::open(path)
        .map_err(|e| format!("could not open texture {path}: {e}"))?
        .with_guessed_format()
        .map_err(|e| format!("could not read texture {path}: {e}"))?
        .decode()
        .map_err(|e| format!("could not decode texture {path}: {e}"))?;
    let decoded = image.to_rgba8();
    let (width, height) = (decoded.width(), decoded.height());
    let rgba = decoded.into_raw();
    // An opaque PNG carries no mask; the flag records what the alpha channel
    // actually holds, as every other source does.
    let has_alpha = rgba.chunks(4).any(|px| px[3] != 255);
    Ok(TextureData {
        width,
        height,
        rgba,
        has_alpha,
        srgb: true,
    })
}

/// The canonicalized cache key of a file path: the canonical form when the
/// path resolves, the path as given when it does not (a missing file keys on
/// its given spelling, for the sync and async loaders alike).
fn canonical_key(path: &str) -> String {
    std::fs::canonicalize(path)
        .unwrap_or_else(|_| std::path::PathBuf::from(path))
        .to_string_lossy()
        .into_owned()
}

/// The file stem of a path, used as the texture's name.
fn name_of_path(path: &str) -> String {
    std::path::Path::new(path)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string())
}

impl AssetServer {
    /// Register an asset loader. A later loader for the same extension replaces
    /// an earlier one, so a plugin can override a built-in.
    pub fn add_loader(&mut self, loader: Box<dyn crate::asset::loader::AssetLoader>) {
        self.loaders.add(loader);
    }

    /// Find the loader that claims `extension`.
    pub fn loader(&self, extension: &str) -> Option<&dyn crate::asset::loader::AssetLoader> {
        self.loaders.find(extension)
    }

    /// Every registered loader extension, sorted.
    pub fn loader_extensions(&self) -> Vec<String> {
        self.loaders.extensions()
    }

    /// Load `path` through whichever loader claims its extension.
    pub fn load(&mut self, path: &str) -> Result<crate::asset::loader::LoadReport, String> {
        let ext = std::path::Path::new(path)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_string();
        // Take the loader out so the registry is free while it runs.
        let loader = self
            .loaders
            .take(&ext)
            .ok_or_else(|| format!("no loader for .{ext}"))?;
        let report = loader.load(path, self);
        self.loaders.put(loader);
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Texture generation is counted by one process-wide counter, so the tests
    /// that read it run one at a time.
    static GENERATION_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// A procedural texture is generated once and then cached.
    #[test]
    fn procedural_texture_generates_once() {
        let _guard = GENERATION_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut server = AssetServer::new();
        let handle = server.add_procedural_texture("concrete", TexId::ConcreteWall, 64);
        let before = generated_textures();

        let first = server
            .texture(handle)
            .expect("texture resolved")
            .rgba
            .clone();
        let after_first = generated_textures();
        let second = server
            .texture(handle)
            .expect("texture resolved")
            .rgba
            .clone();
        let after_second = generated_textures();

        assert_eq!(after_first - before, 1, "generated exactly once");
        assert_eq!(after_second - after_first, 0, "second fetch is cached");
        assert_eq!(first, second);
        assert_eq!(first.len(), (64 * 64 * 4) as usize);
    }

    /// Raw RGBA8 pixels come back byte for byte.
    #[test]
    fn rgba_texture_returns_exact_bytes() {
        let _guard = GENERATION_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut server = AssetServer::new();
        let bytes: Vec<u8> = (0..4u8 * 2 * 2).collect();
        let handle = server.add_rgba_texture("flat", 2, 2, bytes.clone());
        let data = server.texture(handle).expect("texture resolved");
        assert_eq!(data.width, 2);
        assert_eq!(data.height, 2);
        assert_eq!(data.rgba, bytes);
    }

    /// Meshes resolve by handle and by name.
    #[test]
    fn meshes_resolve_by_handle_and_name() {
        let mut server = AssetServer::new();
        let positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let normals = vec![[0.0, 0.0, 1.0]; 3];
        let uvs = vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let indices = vec![0, 1, 2];
        let handle = server.add_mesh(
            "triangle",
            positions.clone(),
            normals.clone(),
            uvs.clone(),
            indices.clone(),
        );
        let data = server.mesh(handle).expect("mesh resolved");
        assert_eq!(data.positions, positions);
        assert_eq!(data.normals, normals);
        assert_eq!(data.uvs, uvs);
        assert_eq!(data.indices, indices);
        assert_eq!(server.find_mesh("triangle"), Some(handle));
        assert_eq!(server.find_mesh("nope"), None);
        assert_eq!(server.meshes(), vec![handle]);
    }

    /// Sound clips resolve by handle and by name.
    #[test]
    fn clips_resolve_by_handle_and_name() {
        let mut server = AssetServer::new();
        let clip = Clip {
            name: "blaster",
            samples: vec![0.0, 1.0, -1.0, 0.0],
            seconds: 4.0 / 48_000.0,
        };
        let handle = server.add_clip("blaster", clip.clone());
        assert_eq!(
            server.clip(handle).expect("clip resolved").samples,
            clip.samples
        );
        assert_eq!(server.find_clip("blaster"), Some(handle));
        assert_eq!(server.find_clip("missing"), None);
        assert_eq!(server.clips(), vec![handle]);
    }

    /// Unknown names give `None`; a known handle gives its registered name.
    #[test]
    fn lookup_by_name() {
        let mut server = AssetServer::new();
        let texture = server.add_procedural_texture("rust", TexId::Rust, 64);
        let mesh = server.add_mesh("cube", vec![], vec![], vec![], vec![]);
        let clip = server.add_clip(
            "hit",
            Clip {
                name: "hit",
                samples: vec![],
                seconds: 0.0,
            },
        );

        assert_eq!(server.find("rust"), Some(texture));
        assert_eq!(server.find("unknown"), None);
        assert_eq!(server.find_mesh("cube"), Some(mesh));
        assert_eq!(server.find_mesh("unknown"), None);
        assert_eq!(server.find_clip("hit"), Some(clip));
        assert_eq!(server.find_clip("unknown"), None);

        assert_eq!(server.name_of(texture), "rust");
        assert_eq!(server.name_of(TextureHandle(99)), "");
        assert_eq!(server.handles(), vec![texture]);
        assert!(server.texture(TextureHandle(99)).is_none());
        assert!(server.mesh(MeshHandle(99)).is_none());
        assert!(server.clip(SoundHandle(99)).is_none());
    }

    /// A PNG on disk loads, and hot reload re-reads it when the file changes.
    #[test]
    fn png_textures_hot_reload() {
        let _guard = GENERATION_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("engine_asset_png_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir created");
        let path = dir.join("patch.png");
        write_png(&path, 2, 2, [255, 0, 0, 255]);

        let mut server = AssetServer::new();
        let handle = server
            .load_file_image(path.to_str().unwrap())
            .expect("png loaded");
        assert_eq!(server.name_of(handle), "patch");
        assert_eq!(
            server.texture(handle).expect("texture").get(0, 0),
            [255, 0, 0, 255]
        );

        server.watch(dir.to_str().unwrap()).expect("watch started");
        write_png(&path, 2, 2, [0, 255, 0, 255]);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        let mut reloaded = false;
        while std::time::Instant::now() < deadline {
            server.poll_hot_reload(true);
            if server.texture(handle).expect("texture").get(0, 0) == [0, 255, 0, 255] {
                reloaded = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(reloaded, "the changed PNG was re-read");
        server.unwatch();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Writing a 2x2 PNG with `image`, used by the hot reload test.
    fn write_png(path: &std::path::Path, width: u32, height: u32, top_left: [u8; 4]) {
        let mut rgba = vec![0u8; (width * height * 4) as usize];
        for px in rgba.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&top_left);
        }
        let image = image::RgbaImage::from_raw(width, height, rgba).expect("image built");
        image
            .save_with_format(path, image::ImageFormat::Png)
            .expect("png written");
    }
}
