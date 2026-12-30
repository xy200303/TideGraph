//! Analytical `DoGet` operator dispatch over resolved `Graph` snapshots.
#![allow(clippy::result_large_err)]

use super::{extract_masked_subgraph, propagate::execute_propagate};
use crate::error::tg_err_to_status;
use crate::flight::results::{
    build_edge_batch_from_graph, build_hits_batch, build_indexed_score_batch,
    build_owned_column_batch, build_score_batch, build_u32_column_batch,
};
use crate::flight::ticket::QueryTicket;
use arrow_array::{Float32Array, RecordBatch, UInt32Array};
use arrow_schema::{DataType, Field, Schema};
use std::collections::HashMap;
use std::sync::Arc;
use tg_runtime::{Engine, Graph};
use tonic::Status;

pub(crate) fn run_query_on_graph(
    g: &Graph,
    ticket: &QueryTicket,
    engine: Engine,
    mask_opt: Option<&[u8]>,
) -> std::result::Result<RecordBatch, Status> {
    match ticket.op.as_str() {
        "pagerank" | "ppr" => {
            let res = if let Some(mask) = mask_opt {
                if !matches!(engine, Engine::Auto | Engine::Cpu | Engine::CpuRoaring) {
                    // Validate explicit GPU/plugin availability fail-fast (Red Line 1):
                    let dummy = Graph::from_csr(
                        tg_core::CsrGraph::new_with_direction(
                            0,
                            vec![0],
                            Vec::new(),
                            Vec::new(),
                            g.is_directed(),
                        )
                        .map_err(tg_err_to_status)?,
                    );
                    let _ = dummy
                        .pagerank_on(ticket.alpha, 1, ticket.tol_l1, engine)
                        .map_err(tg_err_to_status)?;
                }
                if ticket.op == "pagerank" {
                    g.pagerank_roaring(ticket.alpha, ticket.max_iters, ticket.tol_l1, mask)
                        .map_err(tg_err_to_status)?
                } else {
                    g.ppr_roaring(
                        &ticket.seeds,
                        ticket.alpha,
                        ticket.max_iters,
                        ticket.tol_l1,
                        mask,
                    )
                    .map_err(tg_err_to_status)?
                }
            } else if ticket.op == "pagerank" {
                g.pagerank_on(ticket.alpha, ticket.max_iters, ticket.tol_l1, engine)
                    .map_err(tg_err_to_status)?
            } else {
                g.ppr_on(
                    &ticket.seeds,
                    ticket.alpha,
                    ticket.max_iters,
                    ticket.tol_l1,
                    engine,
                )
                .map_err(tg_err_to_status)?
            };

            let mut meta = HashMap::new();
            meta.insert("iterations".to_string(), res.iterations.to_string());
            meta.insert("residual_l1".to_string(), res.residual_l1.to_string());
            build_score_batch(&res.scores, ticket.only_nonzero, ticket.top_k, meta)
        }
        "bfs" => {
            let src = ticket.effective_source();
            let hops = if let Some(mask) = mask_opt {
                if !matches!(engine, Engine::Auto | Engine::Cpu | Engine::CpuRoaring) {
                    let dummy = Graph::from_csr(
                        tg_core::CsrGraph::new_with_direction(
                            1,
                            vec![0, 0],
                            Vec::new(),
                            Vec::new(),
                            g.is_directed(),
                        )
                        .map_err(tg_err_to_status)?,
                    );
                    let _ = dummy.bfs_on(0, engine).map_err(tg_err_to_status)?;
                }
                let result = g.bfs_roaring(src, mask).map_err(tg_err_to_status)?;
                g.resource_budget()
                    .reserve_output::<u32>(result.capacity())
                    .and_then(|grant| grant.into_buffer(result))
                    .map_err(tg_err_to_status)?
            } else {
                g.bfs_on(src, engine).map_err(tg_err_to_status)?
            };
            build_owned_column_batch(g, "hops", Arc::new(hops.into_arrow()), HashMap::new())
        }
        "sssp" => {
            let src = ticket.effective_source();
            let delta = ticket.delta.max(0.0);
            let n = g.num_nodes();
            if (src as usize) >= n {
                return Err(Status::invalid_argument(format!(
                    "sssp source {} out of bounds for num_nodes {}",
                    src, n
                )));
            }
            let dists = if let Some(mask) = mask_opt {
                let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                if let Ok(sub_src) = allowed.binary_search(&src) {
                    let sub_dists = sub
                        .sssp_on(sub_src as u32, delta, engine)
                        .map_err(tg_err_to_status)?;
                    let mut full = g
                        .resource_budget()
                        .allocate_output::<f32>(n)
                        .map_err(tg_err_to_status)?;
                    full.fill(f32::INFINITY);
                    for (sub_idx, &orig_u) in allowed.iter().enumerate() {
                        full[orig_u as usize] = sub_dists[sub_idx];
                    }
                    full
                } else {
                    // Validate explicit engine even when `source` itself was masked out:
                    if sub.num_nodes() > 0 {
                        let _ = sub.sssp_on(0, delta, engine).map_err(tg_err_to_status)?;
                    } else {
                        let dummy = Graph::from_csr(
                            tg_core::CsrGraph::new_with_direction(
                                1,
                                vec![0, 0],
                                Vec::new(),
                                Vec::new(),
                                g.is_directed(),
                            )
                            .map_err(tg_err_to_status)?,
                        );
                        let _ = dummy.sssp_on(0, delta, engine).map_err(tg_err_to_status)?;
                    }
                    let mut full = g
                        .resource_budget()
                        .allocate_output::<f32>(n)
                        .map_err(tg_err_to_status)?;
                    full.fill(f32::INFINITY);
                    full
                }
            } else {
                g.sssp_on(src, delta, engine).map_err(tg_err_to_status)?
            };
            build_owned_column_batch(g, "distance", Arc::new(dists.into_arrow()), HashMap::new())
        }
        "leiden" => {
            let comm = if let Some(mask) = mask_opt {
                let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                let sub_res = sub
                    .leiden_on(
                        ticket.resolution,
                        tg_runtime::QualityObjective::Modularity,
                        engine,
                    )
                    .map_err(tg_err_to_status)?;
                let mut full_labels = g
                    .resource_budget()
                    .allocate_output::<u32>(g.num_nodes())
                    .map_err(tg_err_to_status)?;
                full_labels.fill(u32::MAX);
                for (sub_idx, &orig_u) in allowed.iter().enumerate() {
                    full_labels[orig_u as usize] = sub_res.labels[sub_idx];
                }
                let tg_runtime::CommunityResult {
                    num_communities,
                    modularity,
                    ..
                } = sub_res;
                tg_runtime::CommunityResult {
                    labels: full_labels,
                    num_communities,
                    modularity,
                }
            } else {
                g.leiden_on(
                    ticket.resolution,
                    tg_runtime::QualityObjective::Modularity,
                    engine,
                )
                .map_err(tg_err_to_status)?
            };
            let mut meta = HashMap::new();
            meta.insert(
                "num_communities".to_string(),
                comm.num_communities.to_string(),
            );
            meta.insert("modularity".to_string(), comm.modularity.to_string());
            build_owned_column_batch(g, "community", Arc::new(comm.labels.into_arrow()), meta)
        }
        "louvain" => {
            let comm = if let Some(mask) = mask_opt {
                let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                let sub_res = sub
                    .louvain_on(ticket.resolution, engine)
                    .map_err(tg_err_to_status)?;
                let mut full_labels = g
                    .resource_budget()
                    .allocate_output::<u32>(g.num_nodes())
                    .map_err(tg_err_to_status)?;
                full_labels.fill(u32::MAX);
                for (sub_idx, &orig_u) in allowed.iter().enumerate() {
                    full_labels[orig_u as usize] = sub_res.labels[sub_idx];
                }
                let tg_runtime::CommunityResult {
                    num_communities,
                    modularity,
                    ..
                } = sub_res;
                tg_runtime::CommunityResult {
                    labels: full_labels,
                    num_communities,
                    modularity,
                }
            } else {
                g.louvain_on(ticket.resolution, engine)
                    .map_err(tg_err_to_status)?
            };
            let mut meta = HashMap::new();
            meta.insert(
                "num_communities".to_string(),
                comm.num_communities.to_string(),
            );
            meta.insert("modularity".to_string(), comm.modularity.to_string());
            build_owned_column_batch(g, "community", Arc::new(comm.labels.into_arrow()), meta)
        }
        "wcc" | "scc" => {
            let components = |graph: &Graph| {
                if ticket.op == "scc" {
                    graph.scc_on(engine)
                } else {
                    graph.wcc_on(engine)
                }
            };
            let (labels, num_comp) = if let Some(mask) = mask_opt {
                let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                let sub_labels = components(&sub).map_err(tg_err_to_status)?;
                let nc = count_distinct_labels(&sub_labels);
                let mut full = g
                    .resource_budget()
                    .allocate_output::<u32>(g.num_nodes())
                    .map_err(tg_err_to_status)?;
                full.fill(u32::MAX);
                for (sub_idx, &orig_u) in allowed.iter().enumerate() {
                    full[orig_u as usize] = sub_labels[sub_idx];
                }
                (full, nc)
            } else {
                let lbs = components(g).map_err(tg_err_to_status)?;
                let nc = count_distinct_labels(&lbs);
                (lbs, nc)
            };
            let mut meta = HashMap::new();
            meta.insert("num_components".to_string(), num_comp.to_string());
            build_owned_column_batch(g, "component", Arc::new(labels.into_arrow()), meta)
        }
        "kcore" | "k_core" => {
            let (cores, max_core) = if let Some(mask) = mask_opt {
                let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                let sub_cores = sub.k_core_on(engine).map_err(tg_err_to_status)?;
                let mc = sub_cores.iter().copied().max().unwrap_or(0);
                let mut full = g
                    .resource_budget()
                    .allocate_output::<u32>(g.num_nodes())
                    .map_err(tg_err_to_status)?;
                full.fill(u32::MAX);
                for (sub_idx, &orig_u) in allowed.iter().enumerate() {
                    full[orig_u as usize] = sub_cores[sub_idx];
                }
                (full, mc)
            } else {
                let cs = g.k_core_on(engine).map_err(tg_err_to_status)?;
                let mc = cs.iter().copied().max().unwrap_or(0);
                (cs, mc)
            };
            let mut meta = HashMap::new();
            meta.insert("max_core".to_string(), max_core.to_string());
            build_owned_column_batch(g, "coreness", Arc::new(cores.into_arrow()), meta)
        }
        "betweenness" | "betweenness_centrality" => {
            let k_opt = (ticket.k_samples > 0).then_some(ticket.k_samples);
            if let Some(mask) = mask_opt {
                let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                let sub_scores = sub
                    .betweenness_centrality_on(k_opt, ticket.normalized, engine)
                    .map_err(tg_err_to_status)?;
                build_indexed_score_batch(
                    &allowed,
                    &sub_scores,
                    ticket.only_nonzero,
                    ticket.top_k,
                    HashMap::new(),
                )
            } else {
                let scores = g
                    .betweenness_centrality_on(k_opt, ticket.normalized, engine)
                    .map_err(tg_err_to_status)?;
                build_score_batch(&scores, ticket.only_nonzero, ticket.top_k, HashMap::new())
            }
        }
        "hits" => {
            let tol = ticket.effective_tol();
            if let Some(mask) = mask_opt {
                let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                let res = sub
                    .hits_on(ticket.max_iters, tol, engine)
                    .map_err(tg_err_to_status)?;
                let mut meta = HashMap::new();
                meta.insert("iterations".to_string(), res.iterations.to_string());
                meta.insert("residual_l1".to_string(), res.residual_l1.to_string());
                build_hits_batch(
                    Some(&allowed),
                    &res.hubs,
                    &res.authorities,
                    ticket.only_nonzero,
                    ticket.top_k,
                    meta,
                )
            } else {
                let res = g
                    .hits_on(ticket.max_iters, tol, engine)
                    .map_err(tg_err_to_status)?;
                let mut meta = HashMap::new();
                meta.insert("iterations".to_string(), res.iterations.to_string());
                meta.insert("residual_l1".to_string(), res.residual_l1.to_string());
                build_hits_batch(
                    None,
                    &res.hubs,
                    &res.authorities,
                    ticket.only_nonzero,
                    ticket.top_k,
                    meta,
                )
            }
        }
        "propagate" => execute_propagate(g, ticket, engine, mask_opt),
        "degrees" => {
            let degs = g.degrees().map_err(tg_err_to_status)?;
            build_u32_column_batch("degree", &degs, HashMap::new())
        }
        "bellman_ford" => {
            let src = ticket.effective_source();
            let n = g.num_nodes();
            let (has_neg_cycle, dists, preds) = if let Some(mask) = mask_opt {
                let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                if let Ok(sub_src) = allowed.binary_search(&src) {
                    let sub_res = sub
                        .bellman_ford_on(sub_src as u32, engine)
                        .map_err(tg_err_to_status)?;
                    let mut full_d = vec![f32::INFINITY; n];
                    let mut full_p = vec![u32::MAX; n];
                    for (sub_idx, &orig_u) in allowed.iter().enumerate() {
                        full_d[orig_u as usize] = sub_res.distances[sub_idx];
                        let p = sub_res.predecessors[sub_idx];
                        if p != u32::MAX {
                            full_p[orig_u as usize] = allowed[p as usize];
                        }
                    }
                    (sub_res.has_negative_cycle, full_d, full_p)
                } else {
                    (false, vec![f32::INFINITY; n], vec![u32::MAX; n])
                }
            } else {
                let res = g.bellman_ford_on(src, engine).map_err(tg_err_to_status)?;
                (res.has_negative_cycle, res.distances, res.predecessors)
            };
            let mut meta = HashMap::new();
            meta.insert("has_negative_cycle".to_string(), has_neg_cycle.to_string());
            let ids: Vec<u32> = (0..(n as u32)).collect();
            let schema = Arc::new(
                Schema::new(vec![
                    Field::new("node_id", DataType::UInt32, false),
                    Field::new("distance", DataType::Float32, false),
                    Field::new("predecessor", DataType::UInt32, false),
                ])
                .with_metadata(meta),
            );
            RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(UInt32Array::from(ids)),
                    Arc::new(Float32Array::from(dists)),
                    Arc::new(UInt32Array::from(preds)),
                ],
            )
            .map_err(|e| Status::internal(format!("RecordBatch construction failed: {}", e)))
        }
        "k_shortest_paths" => {
            let src = ticket.effective_source();
            let dst = ticket
                .target
                .or(ticket.sink)
                .ok_or_else(|| Status::invalid_argument("k_shortest_paths requires 'target'"))?;
            let k = ticket.k.or(ticket.top_k).unwrap_or(5);
            let paths = if let Some(mask) = mask_opt {
                let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                if let (Ok(sub_src), Ok(sub_dst)) =
                    (allowed.binary_search(&src), allowed.binary_search(&dst))
                {
                    let sub_paths = sub
                        .k_shortest_paths_on(sub_src as u32, sub_dst as u32, k, engine)
                        .map_err(tg_err_to_status)?;
                    sub_paths
                        .into_iter()
                        .map(|p| tg_runtime::ShortestPath {
                            distance: p.distance,
                            nodes: p.nodes.into_iter().map(|u| allowed[u as usize]).collect(),
                        })
                        .collect()
                } else {
                    Vec::new()
                }
            } else {
                g.k_shortest_paths_on(src, dst, k, engine)
                    .map_err(tg_err_to_status)?
            };
            let mut meta = HashMap::new();
            meta.insert("num_paths".to_string(), paths.len().to_string());
            let total_rows: usize = paths.iter().map(|p| p.nodes.len()).sum();
            let mut rank_col = Vec::with_capacity(total_rows);
            let mut step_col = Vec::with_capacity(total_rows);
            let mut node_col = Vec::with_capacity(total_rows);
            let mut dist_col = Vec::with_capacity(total_rows);
            for (r_idx, p) in paths.iter().enumerate() {
                for (s_idx, &u) in p.nodes.iter().enumerate() {
                    rank_col.push(r_idx as u32);
                    step_col.push(s_idx as u32);
                    node_col.push(u);
                    dist_col.push(p.distance);
                }
            }
            let schema = Arc::new(
                Schema::new(vec![
                    Field::new("path_rank", DataType::UInt32, false),
                    Field::new("step", DataType::UInt32, false),
                    Field::new("node_id", DataType::UInt32, false),
                    Field::new("distance", DataType::Float32, false),
                ])
                .with_metadata(meta),
            );
            RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(UInt32Array::from(rank_col)),
                    Arc::new(UInt32Array::from(step_col)),
                    Arc::new(UInt32Array::from(node_col)),
                    Arc::new(Float32Array::from(dist_col)),
                ],
            )
            .map_err(|e| Status::internal(format!("RecordBatch construction failed: {}", e)))
        }
        "find_cycle" => {
            let cyc = if let Some(mask) = mask_opt {
                let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                let sub_src = match ticket.source {
                    Some(s) => match allowed.binary_search(&s) {
                        Ok(idx) => Some(Some(idx as u32)),
                        Err(_) => None,
                    },
                    None => Some(None),
                };
                match sub_src {
                    Some(src_opt) => sub
                        .find_cycle_on(src_opt, engine)
                        .map_err(tg_err_to_status)?
                        .map(|v| {
                            v.into_iter()
                                .map(|u| allowed[u as usize])
                                .collect::<Vec<_>>()
                        }),
                    None => None,
                }
            } else {
                g.find_cycle_on(ticket.source, engine)
                    .map_err(tg_err_to_status)?
            };
            let mut meta = HashMap::new();
            let nodes = cyc.unwrap_or_default();
            meta.insert("has_cycle".to_string(), (!nodes.is_empty()).to_string());
            let steps: Vec<u32> = (0..(nodes.len() as u32)).collect();
            let schema = Arc::new(
                Schema::new(vec![
                    Field::new("step", DataType::UInt32, false),
                    Field::new("node_id", DataType::UInt32, false),
                ])
                .with_metadata(meta),
            );
            RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(UInt32Array::from(steps)),
                    Arc::new(UInt32Array::from(nodes)),
                ],
            )
            .map_err(|e| Status::internal(format!("RecordBatch construction failed: {}", e)))
        }
        "max_flow" => {
            let src = ticket.effective_source();
            let sink = ticket
                .sink
                .or(ticket.target)
                .ok_or_else(|| Status::invalid_argument("max_flow requires 'sink' or 'target'"))?;
            let n = g.num_nodes();
            let (flow, cut_col) = if let Some(mask) = mask_opt {
                let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                let sub_src = allowed.binary_search(&src).map_err(|_| {
                    Status::invalid_argument("max_flow source is excluded by roaring_mask")
                })?;
                let sub_sink = allowed.binary_search(&sink).map_err(|_| {
                    Status::invalid_argument("max_flow sink is excluded by roaring_mask")
                })?;
                let res = sub
                    .max_flow_on(sub_src as u32, sub_sink as u32, engine)
                    .map_err(tg_err_to_status)?;
                let mut full = vec![u32::MAX; n];
                for (sub_idx, &orig_u) in allowed.iter().enumerate() {
                    full[orig_u as usize] = u32::from(res.source_partition[sub_idx]);
                }
                (res.max_flow, full)
            } else {
                let res = g.max_flow_on(src, sink, engine).map_err(tg_err_to_status)?;
                let col: Vec<u32> = res.source_partition.into_iter().map(u32::from).collect();
                (res.max_flow, col)
            };
            let mut meta = HashMap::new();
            meta.insert("max_flow".to_string(), flow.to_string());
            build_u32_column_batch("in_source_cut", &cut_col, meta)
        }
        "k_truss" | "ktruss" => {
            let (max_truss, edges) = if let Some(mask) = mask_opt {
                let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                let res = sub.k_truss_on(engine).map_err(tg_err_to_status)?;
                let mapped: Vec<tg_runtime::TrussEdge> = res
                    .edges
                    .into_iter()
                    .map(|e| tg_runtime::TrussEdge {
                        src: allowed[e.src as usize],
                        dst: allowed[e.dst as usize],
                        trussness: e.trussness,
                    })
                    .collect();
                (res.max_truss, mapped)
            } else {
                let res = g.k_truss_on(engine).map_err(tg_err_to_status)?;
                (res.max_truss, res.edges)
            };
            let mut meta = HashMap::new();
            meta.insert("max_truss".to_string(), max_truss.to_string());
            let mut srcs = Vec::with_capacity(edges.len());
            let mut dsts = Vec::with_capacity(edges.len());
            let mut trs = Vec::with_capacity(edges.len());
            for e in edges {
                srcs.push(e.src);
                dsts.push(e.dst);
                trs.push(e.trussness);
            }
            let schema = Arc::new(
                Schema::new(vec![
                    Field::new("src", DataType::UInt32, false),
                    Field::new("dst", DataType::UInt32, false),
                    Field::new("trussness", DataType::UInt32, false),
                ])
                .with_metadata(meta),
            );
            RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(UInt32Array::from(srcs)),
                    Arc::new(UInt32Array::from(dsts)),
                    Arc::new(UInt32Array::from(trs)),
                ],
            )
            .map_err(|e| Status::internal(format!("RecordBatch construction failed: {}", e)))
        }
        "greedy_coloring" | "coloring" => {
            let (num_colors, colors) = if let Some(mask) = mask_opt {
                let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                let res = sub.greedy_coloring_on(engine).map_err(tg_err_to_status)?;
                let mut full = vec![u32::MAX; g.num_nodes()];
                for (sub_idx, &orig_u) in allowed.iter().enumerate() {
                    full[orig_u as usize] = res.colors[sub_idx];
                }
                (res.num_colors, full)
            } else {
                let res = g.greedy_coloring_on(engine).map_err(tg_err_to_status)?;
                (res.num_colors, res.colors)
            };
            let mut meta = HashMap::new();
            meta.insert("num_colors".to_string(), num_colors.to_string());
            build_u32_column_batch("color", &colors, meta)
        }
        "link_prediction" => {
            let metric_raw = ticket.metric.as_deref().unwrap_or("adamic_adar");
            let metric = tg_runtime::LinkPredictionMetric::parse_str(metric_raw)
                .map_err(tg_err_to_status)?;
            let pair_tuples: Vec<(u32, u32)> = ticket.pairs.iter().map(|&[u, v]| (u, v)).collect();
            let scores = if let Some(mask) = mask_opt {
                let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                let mut sub_pairs = Vec::new();
                let mut valid_indices = Vec::new();
                for (idx, &(u, v)) in pair_tuples.iter().enumerate() {
                    if let (Ok(su), Ok(sv)) = (allowed.binary_search(&u), allowed.binary_search(&v))
                    {
                        sub_pairs.push((su as u32, sv as u32));
                        valid_indices.push(idx);
                    }
                }
                let sub_scores = sub
                    .link_prediction_on(&sub_pairs, metric, engine)
                    .map_err(tg_err_to_status)?;
                let mut full_scores = g
                    .resource_budget()
                    .allocate_output::<f32>(pair_tuples.len())
                    .map_err(tg_err_to_status)?;
                for (idx, sc) in valid_indices.into_iter().zip(sub_scores) {
                    full_scores[idx] = sc;
                }
                full_scores
            } else {
                g.link_prediction_on(&pair_tuples, metric, engine)
                    .map_err(tg_err_to_status)?
            };
            let mut meta = HashMap::new();
            meta.insert("metric".to_string(), metric.as_str().to_string());
            let srcs: Vec<u32> = pair_tuples.iter().map(|p| p.0).collect();
            let dsts: Vec<u32> = pair_tuples.iter().map(|p| p.1).collect();
            let schema = Arc::new(
                Schema::new(vec![
                    Field::new("src", DataType::UInt32, false),
                    Field::new("dst", DataType::UInt32, false),
                    Field::new("score", DataType::Float32, false),
                ])
                .with_metadata(meta),
            );
            RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(UInt32Array::from(srcs)),
                    Arc::new(UInt32Array::from(dsts)),
                    Arc::new(scores.into_arrow()),
                ],
            )
            .map_err(|e| Status::internal(format!("RecordBatch construction failed: {}", e)))
        }
        "max_weight_matching" | "matching" => {
            let res = if let Some(mask) = mask_opt {
                let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                let sub_res = sub
                    .max_weight_matching_on(ticket.max_cardinality, engine)
                    .map_err(tg_err_to_status)?;
                tg_runtime::MatchingResult {
                    total_weight: sub_res.total_weight,
                    pairs: sub_res
                        .pairs
                        .into_iter()
                        .map(|(u, v, w)| {
                            let ou = allowed[u as usize];
                            let ov = allowed[v as usize];
                            if ou < ov { (ou, ov, w) } else { (ov, ou, w) }
                        })
                        .collect(),
                }
            } else {
                g.max_weight_matching_on(ticket.max_cardinality, engine)
                    .map_err(tg_err_to_status)?
            };
            let mut meta = HashMap::new();
            meta.insert("total_weight".to_string(), res.total_weight.to_string());
            meta.insert("num_matches".to_string(), res.pairs.len().to_string());
            let mut srcs = Vec::with_capacity(res.pairs.len());
            let mut dsts = Vec::with_capacity(res.pairs.len());
            let mut wts = Vec::with_capacity(res.pairs.len());
            for (u, v, w) in res.pairs {
                srcs.push(u);
                dsts.push(v);
                wts.push(w);
            }
            let schema = Arc::new(
                Schema::new(vec![
                    Field::new("src", DataType::UInt32, false),
                    Field::new("dst", DataType::UInt32, false),
                    Field::new("weight", DataType::Float32, false),
                ])
                .with_metadata(meta),
            );
            RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(UInt32Array::from(srcs)),
                    Arc::new(UInt32Array::from(dsts)),
                    Arc::new(Float32Array::from(wts)),
                ],
            )
            .map_err(|e| Status::internal(format!("RecordBatch construction failed: {}", e)))
        }
        "steiner_tree" => {
            let terms: &[u32] = if !ticket.terminals.is_empty() {
                &ticket.terminals
            } else {
                &ticket.seeds
            };
            let edges = if let Some(mask) = mask_opt {
                let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                let mut sub_terms = Vec::with_capacity(terms.len());
                for &t in terms {
                    let idx = allowed.binary_search(&t).map_err(|_| {
                        Status::invalid_argument(format!(
                            "steiner_tree terminal {} is excluded by roaring_mask",
                            t
                        ))
                    })?;
                    sub_terms.push(idx as u32);
                }
                let sub_edges = sub
                    .steiner_tree_on(&sub_terms, engine)
                    .map_err(tg_err_to_status)?;
                sub_edges
                    .into_iter()
                    .map(|(u, v, w)| {
                        let ou = allowed[u as usize];
                        let ov = allowed[v as usize];
                        if ou < ov { (ou, ov, w) } else { (ov, ou, w) }
                    })
                    .collect()
            } else {
                g.steiner_tree_on(terms, engine).map_err(tg_err_to_status)?
            };
            let total_w: f64 = edges.iter().map(|e| e.2 as f64).sum();
            let mut meta = HashMap::new();
            meta.insert("total_weight".to_string(), total_w.to_string());
            let mut srcs = Vec::with_capacity(edges.len());
            let mut dsts = Vec::with_capacity(edges.len());
            let mut wts = Vec::with_capacity(edges.len());
            for (u, v, w) in edges {
                srcs.push(u);
                dsts.push(v);
                wts.push(w);
            }
            let schema = Arc::new(
                Schema::new(vec![
                    Field::new("src", DataType::UInt32, false),
                    Field::new("dst", DataType::UInt32, false),
                    Field::new("weight", DataType::Float32, false),
                ])
                .with_metadata(meta),
            );
            RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(UInt32Array::from(srcs)),
                    Arc::new(UInt32Array::from(dsts)),
                    Arc::new(Float32Array::from(wts)),
                ],
            )
            .map_err(|e| Status::internal(format!("RecordBatch construction failed: {}", e)))
        }
        "subgraph" | "induced_subgraph" | "filter_nodes" => {
            let sub = match ticket.op.as_str() {
                "subgraph" => {
                    if let Some(mask) = mask_opt {
                        g.subgraph_roaring(&ticket.seeds, ticket.hops, mask)
                            .map_err(tg_err_to_status)?
                    } else {
                        g.subgraph(&ticket.seeds, ticket.hops)
                            .map_err(tg_err_to_status)?
                    }
                }
                "induced_subgraph" => g
                    .induced_subgraph(&ticket.nodes)
                    .map_err(tg_err_to_status)?,
                _ => {
                    let mask = mask_opt.ok_or_else(|| {
                        Status::invalid_argument(
                            "op 'filter_nodes' requires 'roaring_mask_hex' or 'roaring_mask'",
                        )
                    })?;
                    g.filter_nodes_roaring(mask).map_err(tg_err_to_status)?
                }
            };
            build_edge_batch_from_graph(&sub)
        }
        other => Err(Status::invalid_argument(format!(
            "unsupported Flight query op '{}'",
            other
        ))),
    }
}

fn count_distinct_labels(labels: &[u32]) -> usize {
    // Built-in WCC numbers components in first-seen order. Other plugins
    // can return arbitrary IDs, so only skip sorting after verifying density.
    let mut next = 0;
    if labels.iter().copied().filter(|&v| v != u32::MAX).all(|v| {
        if v == next {
            next += 1;
        }
        v < next
    }) {
        return next as usize;
    }
    let mut uniq: Vec<u32> = labels.iter().copied().filter(|&v| v != u32::MAX).collect();
    uniq.sort_unstable();
    uniq.dedup();
    uniq.len()
}
