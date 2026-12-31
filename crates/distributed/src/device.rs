//! A worker owns one binding per job and shard layout. The opaque handle
//! must only be used by the exact plugin instance that uploaded it.
use std::sync::Arc;

use tg_backend::{Engine, OpaqueDeviceShard, ShardComputePlugin};
use tg_core::{Error, Result};
use tg_model::BackendCache;

pub(crate) type Device = (Arc<dyn ShardComputePlugin>, OpaqueDeviceShard);

struct Binding {
    engine: Engine,
    device: Option<Device>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ShardDevice(BackendCache);

impl ShardDevice {
    // Each derived layout shares the shard lifetime and its per-type init lock.
    pub(crate) fn cached<T: Send + Sync + 'static>(
        &self,
        init: impl FnOnce() -> Result<Arc<T>>,
    ) -> Result<Arc<T>> {
        self.0.get_or_try_init(init)
    }
    pub(crate) fn get<T: Send + Sync + 'static>(&self) -> Option<Arc<T>> {
        self.0.get()
    }

    pub(crate) fn bind(
        &self,
        engine: &Engine,
        op: tg_backend::ShardOp,
        shard_edges: usize,
        upload: impl FnOnce(&dyn ShardComputePlugin) -> Result<OpaqueDeviceShard>,
    ) -> Result<Option<Device>> {
        if engine.is_explicit_cpu() {
            return Ok(None);
        }
        let bound = self.bind_with(engine, || {
            let Some(plugin) =
                tg_runtime::global_registry().resolve_shard_plugin(engine, op, shard_edges)?
            else {
                return Ok(None);
            };
            let data = upload(plugin.as_ref())?;
            Ok(Some((plugin, data)))
        })?;
        if let Some((plugin, _)) = &bound
            && !plugin.kernels().supports(op)
        {
            if *engine == Engine::Auto {
                return Ok(None);
            }
            return Err(Error::BackendUnsupported {
                backend: plugin.name().into(),
                algorithm: format!("{op:?}"),
                reason: "bound worker does not provide this kernel".into(),
            });
        }
        Ok(bound)
    }

    fn bind_with(
        &self,
        engine: &Engine,
        init: impl FnOnce() -> Result<Option<Device>>,
    ) -> Result<Option<Device>> {
        // Cache Auto's CPU decision as well. Failed probes and uploads leave
        // the slot empty so that a retry can bind a working plugin.
        let binding = self.0.get_or_try_init(|| {
            Ok(Arc::new(Binding {
                engine: engine.clone(),
                device: init()?,
            }))
        })?;
        if &binding.engine != engine {
            return Err(Error::InvalidArgument(format!(
                "partition bound to {}, requested {}",
                binding.engine.as_str(),
                engine.as_str()
            )));
        }
        Ok(binding.device.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn gpu_steps_share_one_upload_and_release_it_with_the_shard() -> Result<()> {
        use crate::partitioner::{Partitioner, RangePartitioner};
        let graph = tg_core::CsrGraph::new(2, vec![0, 1, 2], vec![1, 0], vec![1., 1.])?;
        let shards = RangePartitioner.partition_csr(&graph, 1)?;
        let shard = &shards[0];
        let engine = Engine::GpuWgpu;
        if !tg_runtime::has_wgpu_backend() {
            assert!(matches!(
                shard.bind_device(&engine, tg_backend::ShardOp::Degree),
                Err(Error::BackendNotAvailable { .. })
            ));
            eprintln!("no physical wgpu adapter, checked explicit rejection");
            return Ok(());
        }
        let slot = &shard.device_cache;
        let calls = AtomicUsize::new(0);
        let start = Barrier::new(8);
        let bind = || -> Result<Device> {
            start.wait();
            slot.bind(&engine, tg_backend::ShardOp::Degree, 2, |plugin| {
                calls.fetch_add(1, Ordering::Relaxed);
                plugin.upload_partition_shard(&shard.as_view())
            })?
            .ok_or_else(|| Error::Internal("expected GPU binding".into()))
        };
        let devices = std::thread::scope(|scope| {
            let tasks: Vec<_> = (0..8).map(|_| scope.spawn(bind)).collect();
            tasks
                .into_iter()
                .map(|task| {
                    task.join()
                        .map_err(|_| Error::Internal("upload panicked".into()))?
                })
                .collect::<Result<Vec<_>>>()
        })?;
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        for (plugin, data) in &devices {
            assert!(Arc::ptr_eq(plugin, &devices[0].0));
            assert!(Arc::ptr_eq(data, &devices[0].1));
        }
        let handle = Arc::downgrade(&devices[0].1);
        drop(devices);
        assert!(handle.upgrade().is_some());
        drop(shards);
        assert!(handle.upgrade().is_none());
        eprintln!("physical wgpu, 8 callers shared one upload");
        Ok(())
    }

    #[test]
    fn concurrent_first_steps_share_a_binding_and_retry_failed_initialization() -> Result<()> {
        let slot = ShardDevice::default();
        assert!(
            slot.bind_with(&Engine::Auto, || Err(Error::Internal("upload".into())))
                .is_err()
        );
        let calls = AtomicUsize::new(0);
        let start = Barrier::new(8);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    start.wait();
                    assert!(matches!(
                        slot.bind_with(&Engine::Auto, || {
                            calls.fetch_add(1, Ordering::Relaxed);
                            Ok(None)
                        }),
                        Ok(None)
                    ));
                });
            }
        });
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(matches!(
            slot.bind(
                &Engine::Gpu,
                tg_backend::ShardOp::Degree,
                0,
                |_| unreachable!()
            ),
            Err(Error::InvalidArgument(_))
        ));
        assert!(
            slot.bind(
                &Engine::Cpu,
                tg_backend::ShardOp::Degree,
                0,
                |_| unreachable!()
            )?
            .is_none()
        );
        Ok(())
    }
}
