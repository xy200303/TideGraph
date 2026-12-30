//! Single-flight server-streaming PostgreSQL graph & analytics pipeline handler.
#![allow(clippy::result_large_err, unused_imports)]

use super::pb;
use super::service::{TideGraphGrpcService, to_space_proto};
use crate::auth::ApiPermissions;
use crate::error::tg_err_to_status;
use crate::query::resolve::resolve_snapshot_key;
use futures_core::Stream;
use std::collections::HashMap;
use std::pin::Pin;
use std::sync::Arc;
use tg_core::{
    CatalogSource, CausalSubgraphOpts, CausalTimeOrder, ContextEdge, ContextSubgraphOpts, CsrGraph,
    CsvEdgeOpts, DeltaEdgeRecord, Error, GraphSnapshot, ManagedSpaceInfo, PgEdgeOpts,
    StoredApiToken, causal_subgraph_catalog, causal_subgraph_snapshot, context_subgraph_catalog,
    context_subgraph_snapshot, import_graphar_uri,
};
use tg_runtime::{
    BuildOpts, Engine, ExecutionPlanner, Graph, GraphSource, ImportedGraph, LoadMode,
    PreflightOpts, QualityObjective, export_node_labels_pg, export_node_scores_pg, export_pg,
    load_vectors_pg,
};
use tokio::sync::mpsc;
use tonic::{Request, Response, Status};

impl TideGraphGrpcService {
    pub async fn handle_run_pg_pipeline(
        &self,
        req: Request<pb::RunPgPipelineRequest>,
    ) -> Result<
        Response<Pin<Box<dyn Stream<Item = Result<pb::PipelineProgress, Status>> + Send>>>,
        Status,
    > {
        let sid_check = req.get_ref().space_id.trim();
        if sid_check.is_empty() {
            return Err(Status::invalid_argument("space_id must not be empty"));
        }
        self.auth
            .authorize_space(&req, ApiPermissions::ADMIN, sid_check)?;
        let inner = req.into_inner();
        if !inner.dsn.trim().is_empty() {
            self.auth.validate_remote_target(&inner.dsn)?;
        }
        let sid = inner.space_id.trim().to_string();

        // Single-flight per-space guard: reject duplicate concurrent pipeline clicks immediately!
        let lock = self.space_pipeline_mutex(&sid)?;
        let Ok(owned_guard) = lock.try_lock_owned() else {
            return Err(Status::already_exists(format!(
                "pipeline is already running for space '{}'",
                sid
            )));
        };

        let engine = if inner.engine.trim().is_empty() {
            self.default_engine.clone()
        } else {
            Engine::parse_str(&inner.engine).map_err(tg_err_to_status)?
        };
        let mgr = Arc::clone(&self.space_mgr);
        let (tx, mut rx) = mpsc::channel::<Result<pb::PipelineProgress, Status>>(16);

        tokio::spawn(async move {
            let _hold_single_flight = owned_guard;
            let delay = inner.stage_delay_ms as u64;

            macro_rules! send_stage {
                ($stage:expr, $pct:expr, $msg:expr, $n:expr, $e:expr, $c:expr, $q:expr, $done:expr) => {{
                    if tx.is_closed() {
                        return;
                    }
                    let evt = pb::PipelineProgress {
                        stage: $stage.to_string(),
                        percent: $pct,
                        message: $msg,
                        num_nodes: $n as u64,
                        num_edges: $e as u64,
                        num_communities: $c as u32,
                        modularity: $q,
                        done: $done,
                    };
                    if tx.send(Ok(evt)).await.is_err() {
                        return;
                    }
                    if delay > 0 && !$done {
                        tokio::select! {
                            _ = tx.closed() => return,
                            _ = tokio::time::sleep(std::time::Duration::from_millis(delay)) => {}
                        }
                    }
                }};
            }

            // Stage 1: Load from PostgreSQL (`edges_query` / `vectors_query`) or load existing mounted space
            send_stage!(
                "pull_source",
                10,
                "loading source graph or embeddings".into(),
                0,
                0,
                0,
                0.0,
                false
            );
            if tx.is_closed() {
                return;
            }

            let mgr_load = Arc::clone(&mgr);
            let sid_load = sid.clone();
            let dsn = inner.dsn.clone();
            let edges_query = inner.edges_query.clone();
            let vectors_query = inner.vectors_query.clone();
            let knn_k = if inner.knn_top_k > 0 {
                inner.knn_top_k as usize
            } else {
                16
            };
            let knn_tau = inner.knn_threshold;
            let directed = inner.directed;
            let eng_build = engine.clone();

            let graph_res: Result<(Graph, Option<Graph>), Status> =
                tokio::task::spawn_blocking(move || {
                    if !edges_query.trim().is_empty() {
                        let opts = PgEdgeOpts::new().with_directed(directed);
                        let g =
                            tg_runtime::import_pg_with(&dsn, &edges_query, &opts, LoadMode::Auto)
                                .map_err(tg_err_to_status)?;
                        let knn_g = if !vectors_query.trim().is_empty() {
                            let vecs =
                                load_vectors_pg(&dsn, &vectors_query).map_err(tg_err_to_status)?;
                            let bopts = BuildOpts::new(knn_k, knn_tau);
                            Some(
                                vecs.build_cosine_knn_on(&bopts, eng_build)
                                    .map_err(tg_err_to_status)?,
                            )
                        } else {
                            None
                        };
                        Ok((g, knn_g))
                    } else if !vectors_query.trim().is_empty() {
                        let vecs =
                            load_vectors_pg(&dsn, &vectors_query).map_err(tg_err_to_status)?;
                        let bopts = BuildOpts::new(knn_k, knn_tau);
                        let g = vecs
                            .build_cosine_knn_on(&bopts, eng_build)
                            .map_err(tg_err_to_status)?;
                        Ok((g, None))
                    } else {
                        let sp = mgr_load
                            .get_or_wake_space(&sid_load)
                            .map_err(tg_err_to_status)?;
                        let csr = sp.load().materialize_csr().map_err(tg_err_to_status)?;
                        Ok((Graph::from_csr(csr), None))
                    }
                })
                .await
                .map_err(|e| Status::internal(format!("pipeline load panicked: {}", e)))
                .and_then(|r| r);

            let (g, knn_opt) = match graph_res {
                Ok(pair) => pair,
                Err(st) => {
                    let _ = tx.send(Err(st)).await;
                    return;
                }
            };

            let n_nodes = g.num_nodes();
            let n_edges = g.num_edges();
            send_stage!(
                "source_ready",
                35,
                format!("loaded {} nodes and {} edges", n_nodes, n_edges),
                n_nodes,
                n_edges,
                0,
                0.0,
                false
            );
            if tx.is_closed() {
                return;
            }

            let g_arc = Arc::new(g);
            let knn_arc = knn_opt.map(Arc::new);

            // Stage 2: Optional PageRank
            let mut pr_scores = None;
            if inner.run_pagerank {
                send_stage!(
                    "pagerank",
                    55,
                    "computing PageRank".into(),
                    n_nodes,
                    n_edges,
                    0,
                    0.0,
                    false
                );
                if tx.is_closed() {
                    return;
                }
                let g_pr = Arc::clone(&g_arc);
                let alpha = if inner.pagerank_alpha > 0.0 {
                    inner.pagerank_alpha
                } else {
                    0.85
                };
                let eng_pr = engine.clone();
                let res = tokio::task::spawn_blocking(move || {
                    g_pr.pagerank_on(alpha, 50, 1e-6, eng_pr)
                        .map_err(tg_err_to_status)
                })
                .await
                .map_err(|e| Status::internal(format!("PageRank panicked: {}", e)))
                .and_then(|r| r);
                match res {
                    Ok(pr) => pr_scores = Some(pr.scores),
                    Err(st) => {
                        let _ = tx.send(Err(st)).await;
                        return;
                    }
                }
            }

            // Stage 3: Optional Leiden community clustering
            let mut comm_labels: Option<tg_core::ResultBuffer<u32>> = None;
            let mut num_comms = 0_usize;
            let mut modularity = 0.0_f64;
            if inner.run_leiden {
                send_stage!(
                    "leiden",
                    75,
                    "running Leiden community clustering".into(),
                    n_nodes,
                    n_edges,
                    0,
                    0.0,
                    false
                );
                if tx.is_closed() {
                    return;
                }
                let g_ld = Arc::clone(&g_arc);
                let res_gamma = if inner.leiden_resolution > 0.0 {
                    inner.leiden_resolution
                } else {
                    1.0
                };
                let eng_ld = engine.clone();
                let res = tokio::task::spawn_blocking(move || {
                    g_ld.leiden_on(res_gamma, QualityObjective::Modularity, eng_ld)
                        .map_err(tg_err_to_status)
                })
                .await
                .map_err(|e| Status::internal(format!("Leiden panicked: {}", e)))
                .and_then(|r| r);
                match res {
                    Ok(c) => {
                        num_comms = c.num_communities;
                        modularity = c.modularity;
                        comm_labels = Some(c.labels);
                    }
                    Err(st) => {
                        let _ = tx.send(Err(st)).await;
                        return;
                    }
                }
            }

            if tx.is_closed() {
                return;
            }

            // Stage 4: Optional PostgreSQL COPY write-back + atomic SpaceManager mount
            send_stage!(
                "finalize",
                90,
                "writing results and publishing space snapshot".into(),
                n_nodes,
                n_edges,
                num_comms,
                modularity,
                false
            );
            if tx.is_closed() {
                return;
            }

            let dsn_out = inner.dsn.clone();
            let scores_tbl = inner.scores_out_table.clone();
            let comm_tbl = inner.communities_out_table.clone();
            let knn_tbl = inner.knn_edges_out_table.clone();
            let applied_seq = inner.applied_seq;
            let pg_tpl = inner.pg_delta_query_template.clone();
            let sid_mount = sid.clone();

            let fin_res = tokio::task::spawn_blocking(move || -> Result<(), Status> {
                if !dsn_out.trim().is_empty() {
                    if !scores_tbl.trim().is_empty()
                        && let Some(ref sc) = pr_scores
                    {
                        export_node_scores_pg(&g_arc, &dsn_out, &scores_tbl, sc)
                            .map_err(tg_err_to_status)?;
                    }
                    if !comm_tbl.trim().is_empty()
                        && let Some(ref lb) = comm_labels
                    {
                        export_node_labels_pg(&g_arc, &dsn_out, &comm_tbl, lb)
                            .map_err(tg_err_to_status)?;
                    }
                    if !knn_tbl.trim().is_empty()
                        && let Some(ref kg) = knn_arc
                    {
                        export_pg(kg, &dsn_out, &knn_tbl).map_err(tg_err_to_status)?;
                    }
                }
                if !inner.edges_query.trim().is_empty() || !inner.vectors_query.trim().is_empty() {
                    let csr = g_arc.as_csr().map_err(tg_err_to_status)?.clone();
                    let dsn_opt = (!dsn_out.trim().is_empty()).then_some(dsn_out);
                    let tpl_opt = (!pg_tpl.trim().is_empty()).then_some(pg_tpl);
                    let _ = mgr
                        .mount_space(&sid_mount, csr, applied_seq, dsn_opt, tpl_opt)
                        .map_err(tg_err_to_status)?;
                }
                Ok(())
            })
            .await
            .map_err(|e| Status::internal(format!("pipeline finalize panicked: {}", e)))
            .and_then(|r| r);

            if let Err(st) = fin_res {
                let _ = tx.send(Err(st)).await;
                return;
            }

            send_stage!(
                "done",
                100,
                "pipeline completed".into(),
                n_nodes,
                n_edges,
                num_comms,
                modularity,
                true
            );
        });

        let out_stream = futures_util::stream::unfold(
            std::mem::replace(&mut rx, mpsc::channel(1).1),
            |mut r| async move {
                let item = r.recv().await?;
                Some((item, r))
            },
        );
        Ok(Response::new(Box::pin(out_stream)))
    }
}
