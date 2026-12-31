//! Synchronous staging-buffer readback and host L2 vector normalization.

use tg_core::{Error, Result};

pub(crate) fn normalize_host_l2(v: &mut [f32]) {
    let norm_sq: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    if norm_sq > 1e-24 && norm_sq.is_finite() {
        let inv = (1.0 / norm_sq.sqrt()) as f32;
        for x in v.iter_mut() {
            *x *= inv;
        }
    } else {
        v.fill(0.0);
    }
}

pub(crate) fn read_back_f32(device: &wgpu::Device, stage_buf: &wgpu::Buffer) -> Result<Vec<f32>> {
    mapped_f32(
        device,
        stage_buf,
        stage_buf.size(),
        tg_core::workspace::staging::copy,
    )
}

pub(crate) fn mapped_f32<T>(
    device: &wgpu::Device,
    stage_buf: &wgpu::Buffer,
    bytes: u64,
    read: impl FnOnce(&[f32]) -> Result<T>,
) -> Result<T> {
    let slice = stage_buf.slice(..bytes);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| Error::Internal(format!("GPU map channel failed: {}", e)))?
        .map_err(|e| Error::Internal(format!("GPU f32 buffer map failed: {}", e)))?;
    let out = {
        let mapped = slice.get_mapped_range();
        read(bytemuck::cast_slice::<u8, f32>(&mapped))
    };
    stage_buf.unmap();
    out
}

pub(crate) fn read_back_u32(device: &wgpu::Device, stage_buf: &wgpu::Buffer) -> Result<Vec<u32>> {
    let slice = stage_buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| Error::Internal(format!("GPU map channel failed: {}", e)))?
        .map_err(|e| Error::Internal(format!("GPU u32 buffer map failed: {}", e)))?;
    let out = {
        let mapped = slice.get_mapped_range();
        tg_core::workspace::staging::copy(bytemuck::cast_slice::<u8, u32>(&mapped))
    };
    stage_buf.unmap();
    out
}
