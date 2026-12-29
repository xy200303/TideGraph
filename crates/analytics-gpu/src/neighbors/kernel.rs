//! The same WGSL update is specialized at compile time. Binding 2 is a
//! slot index on resident inputs and the previous neighbor value on a tile.
use super::{Kind, Topology};
use crate::compute::{bind, buffer, compile, dispatch, read};
use std::sync::OnceLock;
use tg_core::{Error, Result};
use tg_kernels_gpu::gpu_wgpu::WgpuSharedContext;
use wgpu::{Buffer, BufferUsages as Usage, ComputePipeline, Device};

macro_rules! shader {
    ($file:literal,$value:literal) => {
        concat!(
            include_str!(concat!("../shard/wgpu/shaders/", $file, ".wgsl")),
            "\nfn neighbor_value(pos:u32)->u32 { return ",
            $value,
            "; }\n"
        )
    };
}
const CORE: &str = shader!("kcore", "slot_core[sym_indices[pos]]");
const LABELS: &str = shader!("lpa", "cur_labels[sym_indices[pos]]");
const CORE_BATCH: &str = shader!("kcore", "sym_indices[pos]");
const LABELS_BATCH: &str = shader!("lpa", "sym_indices[pos]");

impl Kind {
    pub(crate) fn indexed(self, d: &Device) -> &'static ComputePipeline {
        static K: OnceLock<ComputePipeline> = OnceLock::new();
        static L: OnceLock<ComputePipeline> = OnceLock::new();
        match self {
            Self::Core => K.get_or_init(|| compile(d, "k_core_indexed", CORE)),
            Self::Labels => L.get_or_init(|| compile(d, "lpa_indexed", LABELS)),
        }
    }
    pub(super) fn gathered(self, d: &Device) -> &'static ComputePipeline {
        static K: OnceLock<ComputePipeline> = OnceLock::new();
        static L: OnceLock<ComputePipeline> = OnceLock::new();
        match self {
            Self::Core => K.get_or_init(|| compile(d, "k_core_batch", CORE_BATCH)),
            Self::Labels => L.get_or_init(|| compile(d, "lpa_batch", LABELS_BATCH)),
        }
    }
}

pub(super) struct Workspace {
    pub input: Buffer,
    pub output: Buffer,
    params: Buffer,
    changed: Buffer,
    stage: Buffer,
    scratch: Option<[Buffer; 2]>,
}

impl Workspace {
    pub fn new(d: &Device, kind: Kind, rows: usize, entries: usize) -> Self {
        let state = Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC;
        Self {
            input: buffer(d, "current", rows, state),
            output: buffer(d, "next", rows, state),
            params: buffer(d, "row parameters", 4, Usage::UNIFORM | Usage::COPY_DST),
            changed: buffer(d, "changed", 1, state),
            stage: buffer(
                d,
                "result staging",
                rows + 1,
                Usage::MAP_READ | Usage::COPY_DST,
            ),
            scratch: (kind == Kind::Labels).then(|| {
                [
                    buffer(d, "vote labels", entries, Usage::STORAGE),
                    buffer(d, "vote weights", entries, Usage::STORAGE),
                ]
            }),
        }
    }

    pub fn bind(
        &self,
        d: &Device,
        pipe: &ComputePipeline,
        topology: &Topology,
        reverse: bool,
    ) -> Result<wgpu::BindGroup> {
        let (a, b) = if reverse {
            (&self.output, &self.input)
        } else {
            (&self.input, &self.output)
        };
        let Topology {
            indptr,
            neighbors,
            weights,
        } = topology;
        match (weights, &self.scratch) {
            (None, None) => Ok(bind(
                d,
                pipe,
                [&self.params, indptr, neighbors, a, b, &self.changed],
            )),
            (Some(w), Some([l, s])) => Ok(bind(
                d,
                pipe,
                [
                    &self.params,
                    indptr,
                    neighbors,
                    w,
                    a,
                    b,
                    l,
                    s,
                    &self.changed,
                ],
            )),
            _ => Err(Error::Internal("inconsistent voting layout".into())),
        }
    }

    pub fn dispatch(
        &self,
        ctx: &WgpuSharedContext,
        pipe: &ComputePipeline,
        bindings: &wgpu::BindGroup,
        params: [u32; 4],
        result: &mut [u32],
    ) -> Result<bool> {
        let d = &ctx.device;
        let q = &ctx.queue;
        q.write_buffer(&self.changed, 0, bytemuck::bytes_of(&0u32));
        q.write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
        let mut encoder = d.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        dispatch(&mut encoder, pipe, bindings, params[0] as usize);
        // Resident rounds only need the changed counter. A streamed batch
        // maps its output and the counter together in a single submission.
        let bytes = size_of_val(result) as u64;
        if bytes > 0 {
            encoder.copy_buffer_to_buffer(&self.output, 0, &self.stage, 0, bytes);
        }
        encoder.copy_buffer_to_buffer(&self.changed, 0, &self.stage, bytes, 4);
        q.submit(Some(encoder.finish()));
        self.read(d, result, true)
    }

    fn read(&self, d: &Device, result: &mut [u32], with_flag: bool) -> Result<bool> {
        let words = result.len() + usize::from(with_flag);
        read(d, &self.stage, words, |values| {
            result.copy_from_slice(&values[..result.len()]);
            with_flag && values[result.len()] != 0
        })
    }

    pub fn finish(&self, ctx: &WgpuSharedContext, src: &Buffer, result: &mut [u32]) -> Result<()> {
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(src, 0, &self.stage, 0, size_of_val(result) as u64);
        ctx.queue.submit(Some(encoder.finish()));
        self.read(&ctx.device, result, false)?;
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn indexed_and_gathered_contracts() -> std::result::Result<(), Box<dyn std::error::Error>> {
    use crate::shard::wgpu::contracts::verify;
    let fields = [
        ("num_local_nodes", 0),
        ("start_node", 4),
        ("iter", 8),
        ("pad", 12),
    ];
    for source in [CORE, CORE_BATCH] {
        verify(
            source,
            16,
            &fields,
            &[
                "params",
                "sym_indptr",
                "sym_indices",
                "slot_core",
                "owned_out",
                "changed_cnt",
            ],
        )?;
    }
    for source in [LABELS, LABELS_BATCH] {
        verify(
            source,
            16,
            &fields,
            &[
                "params",
                "sym_indptr",
                "sym_indices",
                "sym_weights",
                "cur_labels",
                "owned_next",
                "scratch_lbls",
                "scratch_ws",
                "changed_cnt",
            ],
        )?;
    }
    Ok(())
}
