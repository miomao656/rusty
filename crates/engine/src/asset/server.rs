//! Stub — filled in by the scene/asset lane.
use crate::asset::texture::{TexId, TextureData};
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)] pub struct TextureHandle(pub u32);
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)] pub struct MeshHandle(pub u32);
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)] pub struct SoundHandle(pub u32);
pub struct MeshData { pub positions: Vec<[f32;3]>, pub normals: Vec<[f32;3]>, pub uvs: Vec<[f32;2]>, pub indices: Vec<u32> }
pub struct AssetServer;
impl AssetServer {
    pub fn new() -> AssetServer { AssetServer }
    pub fn add_procedural_texture(&mut self, _n: &str, _id: TexId, _s: u32) -> TextureHandle { TextureHandle(0) }
    pub fn add_rgba_texture(&mut self, _n: &str, _w: u32, _h: u32, _rgba: Vec<u8>) -> TextureHandle { TextureHandle(0) }
    pub fn load_png(&mut self, _p: &str) -> Result<TextureHandle, String> { Ok(TextureHandle(0)) }
    pub fn texture(&mut self, _h: TextureHandle) -> Option<&TextureData> { None }
    pub fn find(&self, _n: &str) -> Option<TextureHandle> { None }
    pub fn name_of(&self, _h: TextureHandle) -> String { String::new() }
    pub fn handles(&self) -> Vec<TextureHandle> { Vec::new() }
    pub fn add_mesh(&mut self, _n: &str, _p: Vec<[f32;3]>, _nr: Vec<[f32;3]>, _u: Vec<[f32;2]>, _i: Vec<u32>) -> MeshHandle { MeshHandle(0) }
    pub fn mesh(&self, _h: MeshHandle) -> Option<&MeshData> { None }
    pub fn find_mesh(&self, _n: &str) -> Option<MeshHandle> { None }
    pub fn add_clip(&mut self, _n: &str, _c: crate::audio::synth::Clip) -> SoundHandle { SoundHandle(0) }
    pub fn clip(&self, _h: SoundHandle) -> Option<&crate::audio::synth::Clip> { None }
    pub fn find_clip(&self, _n: &str) -> Option<SoundHandle> { None }
    pub fn poll_hot_reload(&mut self, _w: &str) -> Vec<String> { Vec::new() }
    pub fn watch(&mut self, _p: &str) {}
    pub fn unwatch(&mut self) {}
}
