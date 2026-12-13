//! Compute foundation: the workspace's first compute infrastructure.
//!
//! Before this module no compute pipeline existed anywhere in the engine. It
//! owns the pieces every compute path needs:
//!
//! - [`compute_workgroup_size`] clamps the desired workgroup edge to the
//!   adapter's per-dimension maximum ([`Capabilities::max_compute_workgroup_size`][crate::engine::Capabilities::max_compute_workgroup_size]),
//!   so a shader never compiles past what the device allows.
//! - [`storage_buffer`] and [`uniform_buffer`] create the buffer pair with
//!   the right usage flags.
//! - [`dispatch_workgroups`] dispatches `count` items as 1-D workgroups of
//!   the given edge.
//! - [`readback`] is the synchronous copy → `map_async` → slice seam: submit
//!   the copy, poll the device until the mapping callback fires, copy the
//!   bytes out. Tests and diagnostics read GPU state through it.

use crate::math::Vec3;

/// The workgroup edge every 1-D compute path aims for; the helper clamps it
/// down to what the adapter allows.
const DESIRED_WORKGROUP_SIZE: u32 = 64;

/// The workgroup edge to compile a 1-D compute shader with, clamped to the
/// adapter's per-dimension maximum.
///
/// WGSL's `@workgroup_size` is fixed at compile time, so callers substitute
/// this value into the shader source before creating the module. The result
/// is at least 1 and at most [`DESIRED_WORKGROUP_SIZE`].
pub fn compute_workgroup_size(adapter_max: Vec3) -> u32 {
    let edge = adapter_max
        .x
        .min(adapter_max.y)
        .min(adapter_max.z)
        .floor()
        .max(1.0) as u32;
    edge.min(DESIRED_WORKGROUP_SIZE)
}

/// A storage buffer for compute read-write access, also copyable in and out:
/// `COPY_DST` carries the initial `queue.write_buffer`, `COPY_SRC` the
/// readback copy.
pub fn storage_buffer(device: &wgpu::Device, size: u64, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// A uniform buffer for compute, writable through `queue.write_buffer`.
pub fn uniform_buffer(device: &wgpu::Device, size: u64, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Dispatch `count` items as 1-D workgroups of `workgroup_size`.
pub fn dispatch_workgroups(pass: &mut wgpu::ComputePass<'_>, count: u32, workgroup_size: u32) {
    pass.dispatch_workgroups(count.div_ceil(workgroup_size), 1, 1);
}

/// Synchronous readback: copy `size` bytes out of `src`, map the copy, wait
/// for the mapping, return the bytes.
///
/// The copy lands in a scratch buffer — the source keeps its compute usage
/// and never needs unmapping mid-frame — the device is polled until the
/// `map_async` callback fires (the same pattern the editor's screenshot
/// readback uses), and the bytes are copied out before the mapping is
/// released. `size` must be a multiple of 4, the mapping granularity.
pub fn readback(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    size: u64,
) -> Vec<u8> {
    let scratch = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("compute readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("compute readback copy"),
    });
    encoder.copy_buffer_to_buffer(src, 0, &scratch, 0, size);
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    scratch
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .ok()
        .and_then(|result| result.ok())
        .expect("readback mapping callback");
    let mapped = scratch
        .slice(..)
        .get_mapped_range()
        .expect("readback buffer mapped");
    let out = mapped.to_vec();
    drop(mapped);
    scratch.unmap();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_workgroup_size_clamps_to_the_adapter() {
        // A roomy adapter keeps the desired edge.
        assert_eq!(
            compute_workgroup_size(Vec3::new(1024.0, 1024.0, 1024.0)),
            64
        );
        // A tighter x dimension is the clamp.
        assert_eq!(compute_workgroup_size(Vec3::new(32.0, 64.0, 256.0)), 32);
        // The smallest dimension across all three axes wins.
        assert_eq!(compute_workgroup_size(Vec3::new(8.0, 4.0, 256.0)), 4);
        // Fractional maxima floor rather than round up.
        assert_eq!(compute_workgroup_size(Vec3::new(63.7, 256.0, 256.0)), 63);
        // Degenerate maxima still yield a dispatchable workgroup.
        assert_eq!(compute_workgroup_size(Vec3::new(0.0, 0.0, 0.0)), 1);
    }
}
