//! Asset server: typed handles, procedural and file texture sources (sync
//! and async-prefetch decode), and hot reloading.

pub mod font;
pub mod hot_reload;
pub mod loader;
pub mod server;
pub mod texture;

pub use server::AssetServer;
pub use texture::{TexId, TextureData};
