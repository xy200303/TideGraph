//! Space mount, unmount, status, listing, and hibernation gRPC handlers.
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
    pub async fn handle_mount_space(
        &self,
        req: Request<pb::MountSpaceRequest>,
    ) -> Result<Response<pb::SpaceInfo>, Status> {
        let sid_check = req.get_ref().space_id.trim();
        if sid_check.is_empty() {
            return Err(Status::invalid_argument("space_id must not be empty"));
        }
        self.auth
            .authorize_space(&req, ApiPermissions::ADMIN, sid_check)?;
        let inner = req.into_inner();
        let svc = self.clone();
        let info = tokio::task::spawn_blocking(move || -> Result<ManagedSpaceInfo, Status> {
            let sid = inner.space_id.trim().to_string();
            let fmt = if inner.format.trim().is_empty() {
                if !inner.inline_edges.is_empty()
                    || inner.node_keys.is_empty() && inner.path.is_empty() && inner.dsn.is_empty()
                {
                    if inner.inline_edges.is_empty() {
                        "empty"
                    } else {
                        "edges"
                    }
                } else {
                    "edges"
                }
            } else {
                inner.format.trim()
            };

            if !matches!(fmt, "csv" | "graphar" | "ipc" | "pg") && !inner.mode.is_empty() {
                return Err(Status::invalid_argument(
                    "mode requires CSV, GraphAr, IPC or PostgreSQL",
                ));
            }
            if fmt != "csv" && !inner.timestamp_col.is_empty() {
                return Err(Status::invalid_argument("timestamp_col requires CSV"));
            }
            if !matches!(fmt, "ipc" | "pg") && inner.chunk_nodes != 0 {
                return Err(Status::invalid_argument(
                    "chunk_nodes requires IPC or PostgreSQL",
                ));
            }
            if matches!(fmt, "ipc" | "graphar") && inner.num_nodes_hint != 0 {
                return Err(Status::invalid_argument(
                    "catalog node counts come from the index",
                ));
            }
            let mut csr = match fmt {
                "empty" => {
                    let n = inner.node_keys.len().max(inner.num_nodes_hint as usize);
                    let g = CsrGraph::new_with_direction(
                        n,
                        vec![0_i64; n + 1],
                        Vec::new(),
                        Vec::new(),
                        inner.directed,
                    )
                    .map_err(tg_err_to_status)?;
                    if !inner.node_keys.is_empty() {
                        g.with_node_names(Some(inner.node_keys.clone()))
                            .map_err(tg_err_to_status)?
                    } else {
                        g
                    }
                }
                "edges" => {
                    let mut names = inner.node_keys.clone();
                    let mut key_map: HashMap<String, u32> = names
                        .iter()
                        .enumerate()
                        .map(|(i, k)| (k.clone(), i as u32))
                        .collect();
                    let mut intern = |id: u32, key: &str| -> u32 {
                        if !key.is_empty() {
                            if let Some(&existing) = key_map.get(key) {
                                existing
                            } else {
                                let assigned = names.len() as u32;
                                names.push(key.to_string());
                                key_map.insert(key.to_string(), assigned);
                                assigned
                            }
                        } else {
                            id
                        }
                    };

                    let mut typed_edges = Vec::with_capacity(inner.inline_edges.len());
                    let mut timestamps = inner
                        .inline_edges
                        .iter()
                        .any(|e| e.has_timestamp)
                        .then(|| Vec::with_capacity(inner.inline_edges.len()));
                    for e in &inner.inline_edges {
                        let u = intern(e.src, &e.src_key);
                        let v = intern(e.dst, &e.dst_key);
                        typed_edges.push((
                            u,
                            v,
                            e.weight,
                            u16::try_from(e.edge_type)
                                .map_err(|_| Status::invalid_argument("edge type exceeds u16"))?,
                            e.edge_seq_id,
                        ));
                        if let Some(ts) = &mut timestamps {
                            ts.push(if e.has_timestamp { e.timestamp_ms } else { 0 });
                        }
                    }
                    let hint = (inner.num_nodes_hint as usize).max(names.len());
                    let mut g = CsrGraph::from_typed_observations(
                        (hint > 0).then_some(hint),
                        &typed_edges,
                        None,
                        inner.directed,
                        timestamps.as_deref(),
                    )
                    .map_err(tg_err_to_status)?;
                    if !names.is_empty() {
                        if names.len() < g.num_nodes {
                            for idx in names.len()..g.num_nodes {
                                names.push(idx.to_string());
                            }
                        }
                        g = g.with_node_names(Some(names)).map_err(tg_err_to_status)?;
                    }
                    g
                }
                "csv" | "graphar" | "ipc" | "pg" => {
                    // IPC takes a prefix. Its parent must resolve inside the sandbox
                    // even though the prefix itself is not an existing file.
                    if fmt == "ipc"
                        && std::path::Path::new(inner.path.trim())
                            .file_name()
                            .is_none()
                    {
                        return Err(Status::invalid_argument("IPC requires a file prefix"));
                    }
                    let safe_path = if fmt == "pg" {
                        svc.auth.validate_remote_target(&inner.dsn)?;
                        std::path::PathBuf::new()
                    } else {
                        svc.auth.validate_local_path(&inner.path, fmt == "ipc")?
                    };
                    let requires_resident = !inner.node_types.is_empty()
                        || (fmt != "pg" && !inner.dsn.trim().is_empty())
                        || !inner.pg_delta_query_template.trim().is_empty();
                    let requested = if inner.mode.is_empty() {
                        LoadMode::Auto
                    } else {
                        inner.mode.parse::<LoadMode>().map_err(tg_err_to_status)?
                    };
                    let mode = match (requested, requires_resident) {
                        (LoadMode::Lazy, true) => {
                            return Err(Status::invalid_argument(
                                "lazy import cannot attach node_types or PG delta sync",
                            ));
                        }
                        (LoadMode::Auto, true) => LoadMode::Full,
                        _ => requested,
                    };
                    let opts = CsvEdgeOpts {
                        directed: inner.directed,
                        timestamp_col: (!inner.timestamp_col.is_empty())
                            .then_some(inner.timestamp_col),
                        cache_dir: Some(svc.space_mgr.cache_dir().join("csv")),
                        ..CsvEdgeOpts::default()
                    };
                    let pg_opts;
                    let source = if fmt == "pg" {
                        let hint = usize::try_from(inner.num_nodes_hint).map_err(|_| {
                            Status::invalid_argument("num_nodes_hint overflows usize")
                        })?;
                        let mut options = PgEdgeOpts::new()
                            .with_directed(inner.directed)
                            .with_direct_node_ids(inner.direct_node_ids)
                            .with_num_nodes_hint((hint > 0).then_some(hint))
                            .with_cache_dir(svc.space_mgr.cache_dir().join("pg"));
                        if inner.chunk_nodes != 0 {
                            options.chunk_nodes =
                                usize::try_from(inner.chunk_nodes).map_err(|_| {
                                    Status::invalid_argument("chunk_nodes overflows usize")
                                })?;
                        }
                        pg_opts = options;
                        GraphSource::Postgres {
                            dsn: &inner.dsn,
                            query: &inner.query,
                            opts: &pg_opts,
                        }
                    } else if fmt == "csv" {
                        GraphSource::Csv {
                            path: &safe_path,
                            opts: &opts,
                        }
                    } else {
                        let chunk_nodes = usize::try_from(inner.chunk_nodes)
                            .map_err(|_| Status::invalid_argument("chunk_nodes overflows usize"))?;
                        GraphSource::Catalog(
                            CatalogSource::from_format(fmt, &safe_path, chunk_nodes)
                                .map_err(tg_err_to_status)?,
                        )
                    };
                    match ExecutionPlanner::default()
                        .load(source, mode, &PreflightOpts::default())
                        .map_err(tg_err_to_status)?
                    {
                        ImportedGraph::Resident(graph) => *graph,
                        ImportedGraph::Catalog(catalog) => {
                            return svc
                                .space_mgr
                                .mount_disk_catalog(&sid, catalog, inner.applied_seq)
                                .map_err(tg_err_to_status);
                        }
                    }
                }
                "graphar_uri" => {
                    svc.auth.validate_remote_target(&inner.path)?;
                    import_graphar_uri(&inner.path).map_err(tg_err_to_status)?
                }
                other => {
                    return Err(Status::invalid_argument(format!(
                        "unsupported MountSpace format '{}'",
                        other
                    )));
                }
            };

            if !inner.node_types.is_empty() && csr.num_nodes > 0 {
                let mut nt_col = csr
                    .node_types
                    .take()
                    .unwrap_or_else(|| vec![0_u16; csr.num_nodes]);
                for entry in &inner.node_types {
                    let resolved = if !entry.node_key.is_empty() {
                        csr.lookup_node_id(&entry.node_key)
                    } else {
                        Some(entry.node_id)
                    };
                    if let Some(uid) = resolved
                        && (uid as usize) < nt_col.len()
                    {
                        nt_col[uid as usize] = u16::try_from(entry.node_type)
                            .map_err(|_| Status::invalid_argument("node type exceeds u16"))?;
                    }
                }
                csr = csr
                    .with_node_types(Some(nt_col))
                    .map_err(tg_err_to_status)?;
            }

            // Source credentials are only needed for an explicit delta subscription.
            let pg_dsn = (!inner.dsn.trim().is_empty()
                && !inner.pg_delta_query_template.trim().is_empty())
            .then_some(inner.dsn);
            let pg_tpl = (!inner.pg_delta_query_template.trim().is_empty())
                .then_some(inner.pg_delta_query_template);
            svc.space_mgr
                .mount_space(&sid, csr, inner.applied_seq, pg_dsn, pg_tpl)
                .map_err(tg_err_to_status)
        })
        .await
        .map_err(|e| Status::internal(format!("MountSpace worker panicked: {}", e)))??;

        Ok(Response::new(to_space_proto(info)))
    }

    pub async fn handle_unmount_space(
        &self,
        req: Request<pb::UnmountSpaceRequest>,
    ) -> Result<Response<pb::UnmountSpaceResponse>, Status> {
        self.auth
            .authorize_space(&req, ApiPermissions::ADMIN, &req.get_ref().space_id)?;
        let sid = req.into_inner().space_id;
        let unmounted = self
            .space_mgr
            .unmount_space(&sid)
            .map_err(tg_err_to_status)?;
        Ok(Response::new(pb::UnmountSpaceResponse {
            space_id: sid,
            unmounted,
        }))
    }

    pub async fn handle_get_space(
        &self,
        req: Request<pb::GetSpaceRequest>,
    ) -> Result<Response<pb::SpaceInfo>, Status> {
        self.auth
            .authorize_space(&req, ApiPermissions::READ, &req.get_ref().space_id)?;
        let inner = req.into_inner();
        let svc = self.clone();
        let info = tokio::task::spawn_blocking(move || -> Result<ManagedSpaceInfo, Status> {
            if inner.min_required_seq > 0 {
                if let Some((_, applied)) = svc
                    .space_mgr
                    .get_disk_catalog(&inner.space_id)
                    .map_err(tg_err_to_status)?
                {
                    if applied < inner.min_required_seq {
                        return Err(Status::failed_precondition(format!(
                            "stale watermark on space '{}': applied_seq ({}) < min_required_seq ({})",
                            inner.space_id, applied, inner.min_required_seq
                        )));
                    }
                } else {
                    let _ = svc
                        .space_mgr
                        .load_snapshot_at_least(&inner.space_id, inner.min_required_seq)
                        .map_err(tg_err_to_status)?;
                }
            }
            svc.space_mgr
                .space_info(&inner.space_id)
                .map_err(tg_err_to_status)
        })
        .await
        .map_err(|e| Status::internal(format!("GetSpace worker panicked: {}", e)))??;
        Ok(Response::new(to_space_proto(info)))
    }

    pub async fn handle_list_spaces(
        &self,
        req: Request<pb::ListSpacesRequest>,
    ) -> Result<Response<pb::ListSpacesResponse>, Status> {
        let principal = self
            .auth
            .authenticate_business(&req, ApiPermissions::READ)?;
        let spaces = self
            .space_mgr
            .list_spaces()
            .map_err(tg_err_to_status)?
            .into_iter()
            .filter(|s| principal.allows_space(&s.space_id))
            .map(to_space_proto)
            .collect();
        Ok(Response::new(pb::ListSpacesResponse { spaces }))
    }

    pub async fn handle_hibernate_space(
        &self,
        req: Request<pb::HibernateSpaceRequest>,
    ) -> Result<Response<pb::HibernateSpaceResponse>, Status> {
        self.auth
            .authorize_space(&req, ApiPermissions::ADMIN, &req.get_ref().space_id)?;
        let sid = req.into_inner().space_id;
        let mgr = Arc::clone(&self.space_mgr);
        let sid_cl = sid.clone();
        let hibernated = tokio::task::spawn_blocking(move || mgr.hibernate_space(&sid_cl))
            .await
            .map_err(|e| Status::internal(format!("HibernateSpace worker panicked: {}", e)))?
            .map_err(tg_err_to_status)?;
        Ok(Response::new(pb::HibernateSpaceResponse {
            space_id: sid,
            hibernated,
        }))
    }
}
