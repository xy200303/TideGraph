//! Explicit import + compute jobs. Standalone imports retain their own
//! recommendation. A job owns no second copy of a graph or a batch.
use super::*;
use tg_backend::{Engine, MstAlgorithm, PageRankParams};

type Emit<'a, T> = &'a mut dyn FnMut(usize, &[T]) -> Result<()>;

pub enum JointTask<'a> {
    Mst(MstOptions),
    Bfs {
        source: u32,
        options: BatchOptions,
        emit: Emit<'a, u32>,
    },
    Wcc {
        options: BatchOptions,
        emit: Emit<'a, u32>,
    },
    PageRank {
        params: PageRankParams,
        options: BatchOptions,
        emit: Emit<'a, f32>,
    },
}

#[derive(Debug, Serialize)]
pub struct JointPlan {
    pub import: ImportReport,
    pub requested_mode: LoadMode,
    pub selected_mode: LoadMode,
    pub resident_job_peak_bytes: ByteRange,
    pub reason: &'static str,
}

#[derive(Debug)]
pub enum JointResult {
    Mst(MinimumSpanningForest),
    Bfs(BfsExecution),
    Wcc(wcc::Execution),
    PageRank(PageRankExecution),
}

impl JointResult {
    /// Report the kernel retained by the execution, never the estimator name.
    pub fn binding(&self) -> &KernelBinding {
        match self {
            Self::Mst(v) => &v.execution.plan.binding,
            Self::Bfs(v) => &v.plan.binding,
            Self::Wcc(v) => &v.plan.binding,
            Self::PageRank(v) => &v.plan.binding,
        }
    }
}

impl JointTask<'_> {
    fn request(&self) -> Result<(ImportTarget, Engine)> {
        let (target, engine) = match self {
            Self::Mst(o) => (
                ImportTarget::Mst {
                    algorithm: o.algorithm.unwrap_or_default(),
                },
                o.engine.clone(),
            ),
            Self::Bfs { options, .. }
            | Self::Wcc { options, .. }
            | Self::PageRank { options, .. } => {
                options.cancellation.check()?;
                let op = match self {
                    Self::Bfs { .. } => ImportTarget::BfsBatches,
                    Self::Wcc { .. } => ImportTarget::WccBatches,
                    _ => ImportTarget::PageRankBatches,
                };
                (op, options.engine.clone())
            }
        };
        Ok((target, tg_backend::resolve_engine_with_source(engine)?.0))
    }
}

impl ExecutionPlanner {
    /// Loading and computation do not overlap. During computation the result
    /// and state are live together with the graph. The CPU estimate includes
    /// these three contributions. Other engines must bind their own costs.
    pub fn plan_joint(
        &self,
        source: GraphSource<'_>,
        mode: LoadMode,
        opts: &PreflightOpts,
        task: &JointTask<'_>,
    ) -> Result<JointPlan> {
        let (target, engine) = task.request()?;
        if opts.target_op.is_some_and(|v| v != target) {
            return Err(Error::InvalidArgument(
                "preflight and job operators disagree".into(),
            ));
        }
        let import = self.preflight_import(
            source,
            &PreflightOpts {
                target_op: Some(target),
                ..*opts
            },
        )?;
        let load = import.costs.peak_host_bytes;
        let compute = import.execution_peak_bytes.ok_or_else(|| {
            Error::InvalidArgument("joint task needs a bounded execution estimate".into())
        })?;
        let resident_job_peak_bytes = ByteRange {
            lower_bytes: load.lower_bytes.max(compute.lower_bytes),
            upper_bytes: load
                .upper_bytes
                .zip(compute.upper_bytes)
                .map(|(a, b)| a.max(b)),
        };
        let eligible = matches!(engine, Engine::Auto | Engine::Cpu)
            && !matches!(
                target,
                ImportTarget::Mst {
                    algorithm: MstAlgorithm::Kruskal
                }
            );
        let (selected_mode, reason) = if mode != LoadMode::Auto {
            (import.select(mode)?, "explicit load mode")
        } else if eligible
            && import.execution_verdict == Some(Verdict::Exceeds)
            && import.scan_verdict == Some(Verdict::Fits)
        {
            (
                LoadMode::Lazy,
                "resident graph plus CPU state and output exceeds capacity",
            )
        } else {
            (
                import.recommendation.unwrap_or(LoadMode::Auto),
                "loader recommendation, execution rechecks live capacity",
            )
        };
        Ok(JointPlan {
            import,
            requested_mode: mode,
            selected_mode,
            resident_job_peak_bytes,
            reason,
        })
    }

    /// No retry after delivery starts. A sink failure cancels the operation
    /// without replaying a batch. Both phases borrow this planner's budget.
    pub fn run_joint(
        &self,
        source: GraphSource<'_>,
        mode: LoadMode,
        opts: &PreflightOpts,
        task: JointTask<'_>,
    ) -> Result<(JointPlan, JointResult)> {
        let mut plan = self.plan_joint(source, mode, opts, &task)?;
        // Do not turn a sampled estimate into a hard Full request. The
        // loader can refine incomplete probes before allocating any state.
        let load = if mode == LoadMode::Auto && plan.selected_mode == LoadMode::Full {
            LoadMode::Auto
        } else {
            plan.selected_mode
        };
        let graph = self.import(source, load, opts)?;
        let actual = if graph.is_disk_scanned() {
            LoadMode::Lazy
        } else {
            LoadMode::Full
        };
        if actual != plan.selected_mode {
            plan.selected_mode = actual;
            plan.reason = "loader refined the estimate at admission";
        }
        let output = match task {
            JointTask::Mst(options) => JointResult::Mst(self.run_mst(&graph, options)?),
            JointTask::Bfs {
                source,
                options,
                emit,
            } => JointResult::Bfs(self.run_bfs_batches(&graph, source, options, emit)?),
            JointTask::Wcc { options, emit } => {
                JointResult::Wcc(self.run_wcc_batches(&graph, options, emit)?)
            }
            JointTask::PageRank {
                params,
                options,
                emit,
            } => JointResult::PageRank(self.run_pagerank_batches(&graph, params, options, emit)?),
        };
        Ok((plan, output))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn metadata_only_probe_defers_to_the_loader_and_invokes_one_consumer() -> Result<()> {
        let root = tg_core::artifact::staging_dir(&std::env::temp_dir())?;
        let path = root.join("input.csv");
        std::fs::write(&path, "src,dst\n0,1\n1,2\n")?;
        let csv = CsvEdgeOpts::default().with_columns("src", "dst", None);
        let source = GraphSource::Csv {
            path: &path,
            opts: &csv,
        };
        let mut values = Vec::new();
        let mut emit = |start: usize, rows: &[u32]| {
            assert_eq!(start, values.len());
            values.extend_from_slice(rows);
            Ok(())
        };
        let task = JointTask::Bfs {
            source: 0,
            options: BatchOptions {
                engine: Some(Engine::Cpu),
                ..Default::default()
            },
            emit: &mut emit,
        };
        let planner = super::super::tests::planner(1 << 27);
        let opts = PreflightOpts {
            probe: Probe::Metadata,
            ..Default::default()
        };
        let pending = planner.plan_joint(source, LoadMode::Auto, &opts, &task)?;
        assert_eq!(pending.selected_mode, LoadMode::Auto);
        let (plan, run) = planner.run_joint(source, LoadMode::Auto, &opts, task)?;
        assert_eq!(plan.selected_mode, LoadMode::Full);
        assert_eq!(values, [0, 1, 2]);
        assert_eq!(plan.import.resident_cpu_kernel, Some(run.binding().kernel));
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
    #[test]
    fn preserves_algorithm_and_never_replays_a_failed_sink() -> Result<()> {
        let planner = super::super::tests::planner(1 << 24);
        let source = GraphSource::Edges {
            num_nodes_hint: Some(3),
            edges: &[(0, 1, 1.), (1, 2, 2.)],
            directed: false,
        };
        let task = JointTask::Mst(MstOptions {
            algorithm: Some(MstAlgorithm::Kruskal),
            engine: Some(Engine::Cpu),
        });
        let opts = PreflightOpts::default();
        let (plan, out) = planner.run_joint(source, LoadMode::Auto, &opts, task)?;
        assert_eq!(plan.selected_mode, LoadMode::Full);
        assert_eq!(Some(out.binding().kernel), plan.import.resident_cpu_kernel);
        let JointResult::Mst(forest) = out else {
            return Err(Error::Internal("wrong result".into()));
        };
        assert_eq!(forest.execution.actual_algorithm, MstAlgorithm::Kruskal);
        assert_eq!(forest.len(), 2);
        drop(forest);
        let mut calls = 0;
        let mut emit = |_: usize, items: &[u32]| {
            calls += 1;
            assert_eq!(items, &[0, 1, 2]);
            Err(Error::InvalidArgument("sink stopped".into()))
        };
        let task = JointTask::Bfs {
            source: 0,
            options: BatchOptions {
                engine: Some(Engine::Cpu),
                ..Default::default()
            },
            emit: &mut emit,
        };
        assert!(
            planner
                .plan_joint(
                    source,
                    LoadMode::Auto,
                    &PreflightOpts {
                        target_op: Some(ImportTarget::WccBatches),
                        ..opts
                    },
                    &task
                )
                .is_err()
        );
        let error = planner.run_joint(source, LoadMode::Full, &opts, task);
        assert!(matches!(error,Err(Error::InvalidArgument(reason)) if reason=="sink stopped"));
        assert_eq!(calls, 1);
        assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
        Ok(())
    }
}
