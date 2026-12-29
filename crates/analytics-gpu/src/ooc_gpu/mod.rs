//! True Out-of-Core streaming GPU analytics (`*_ooc_gpu_wgpu`) over `DiskGraphCatalog`.

mod components;
mod paths;
mod pipeline;
mod spmv;
mod upload;

pub use components::wcc_ooc_gpu_wgpu;
pub use paths::{bfs_ooc_gpu_wgpu, sssp_ooc_gpu_wgpu};
pub use spmv::{
    eigenvector_ooc_gpu_wgpu, hits_ooc_gpu_wgpu, katz_ooc_gpu_wgpu, pagerank_or_ppr_ooc_gpu_wgpu,
};
