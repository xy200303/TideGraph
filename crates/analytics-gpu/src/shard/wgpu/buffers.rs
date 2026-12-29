//! Device input buffers and readback staging. No operator routing.
use tg_core::{Error, Result};
use wgpu::util::DeviceExt;

pub(in crate::shard) fn storage_u32_buf(
    device: &wgpu::Device,
    label: &str,
    data: &[u32],
) -> wgpu::Buffer {
    let slice: &[u32] = if data.is_empty() { &[0_u32] } else { data };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(slice),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

pub(in crate::shard) fn storage_f32_buf(
    device: &wgpu::Device,
    label: &str,
    data: &[f32],
) -> wgpu::Buffer {
    let slice: &[f32] = if data.is_empty() { &[0.0_f32] } else { data };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(slice),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

// Upload contiguous owner and boundary slices directly to one device buffer.
// No host-side concatenation of the two vectors is needed.
pub(in crate::shard) fn shard_scores(
    d: &wgpu::Device,
    q: &wgpu::Queue,
    owned: &[f32],
    mirrors: &[f32],
) -> Result<wgpu::Buffer> {
    let bytes = ((owned.len() as u64) + (mirrors.len() as u64)).max(1) * 4;
    if bytes > u64::from(d.limits().max_storage_buffer_binding_size)
        || bytes > d.limits().max_buffer_size
    {
        return Err(Error::BackendUnsupported {
            backend: "wgpu".into(),
            algorithm: "distributed_spmv".into(),
            reason: "owned and mirror scores exceed device storage binding".into(),
        });
    }
    let buffer = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sh_scores"),
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !owned.is_empty() {
        q.write_buffer(&buffer, 0, bytemuck::cast_slice(owned));
    }
    if !mirrors.is_empty() {
        q.write_buffer(
            &buffer,
            owned.len() as u64 * 4,
            bytemuck::cast_slice(mirrors),
        );
    }
    Ok(buffer)
}

pub(in crate::shard) fn rw_out_buf(
    device: &wgpu::Device,
    label: &str,
    byte_len: u64,
) -> (wgpu::Buffer, wgpu::Buffer) {
    let sz = byte_len.max(4);
    let gpu = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: sz,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("shard_stage_read"),
        size: sz,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    (gpu, stage)
}
