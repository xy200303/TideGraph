/* C99 ABI header for TideGraph (crates/ffi), maintained by hand and checked by scripts/check_abi.py. */

#ifndef TIDEGRAPH_H
#define TIDEGRAPH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Library version. scripts/check_versions.py keeps it equal to the workspace Cargo.toml. */
#define TG_VERSION_MAJOR 0
#define TG_VERSION_MINOR 5
#define TG_VERSION_PATCH 7
#define TG_VERSION_STRING "0.5.7"

#ifdef __cplusplus
extern "C" {
#endif

/* Apache Arrow C Data Interface structs (ABI-frozen standard) */
#ifndef ARROW_C_DATA_INTERFACE
#define ARROW_C_DATA_INTERFACE

struct ArrowSchema {
    const char* format;
    const char* name;
    const char* metadata;
    int64_t flags;
    int64_t n_children;
    struct ArrowSchema** children;
    struct ArrowSchema* dictionary;
    void (*release)(struct ArrowSchema*);
    void* private_data;
};

struct ArrowArray {
    int64_t length;
    int64_t null_count;
    int64_t offset;
    int64_t n_buffers;
    int64_t n_children;
    const void** buffers;
    struct ArrowArray** children;
    struct ArrowArray* dictionary;
    void (*release)(struct ArrowArray*);
    void* private_data;
};

#endif /* ARROW_C_DATA_INTERFACE */

typedef enum TgStatus {
    TG_STATUS_OK = 0,
    TG_STATUS_INVALID_ARGUMENT = 1,
    TG_STATUS_IO_ERROR = 2,
    TG_STATUS_BACKEND_UNAVAILABLE = 3,
    TG_STATUS_RUNTIME_ERROR = 4,
    TG_STATUS_BACKEND_UNSUPPORTED = 5,
    TG_STATUS_PANIC_CAUGHT = 99,
} TgStatus;

typedef enum TgEngine {
    TG_ENGINE_DEFAULT = -1,
    TG_ENGINE_AUTO = 0,
    TG_ENGINE_CPU = 1,
    TG_ENGINE_CPU_ROARING = 2,
    TG_ENGINE_GPU = 3,
    TG_ENGINE_GPU_CUDA = 4,
    TG_ENGINE_GPU_WGPU = 5,
} TgEngine;

typedef enum TgLinkPredictionMetric {
    TG_LINK_PRED_COMMON_NEIGHBORS = 0,
    TG_LINK_PRED_JACCARD = 1,
    TG_LINK_PRED_ADAMIC_ADAR = 2,
    TG_LINK_PRED_RESOURCE_ALLOCATION = 3,
} TgLinkPredictionMetric;

typedef struct TgGraph TgGraph;
typedef struct TgFeatureSet TgFeatureSet;
typedef struct TgVectorSet TgVectorSet;
typedef struct TgImplicitGraph TgImplicitGraph;
typedef struct TgMetaStore TgMetaStore;

typedef struct TgByteBuffer {
    uint8_t* data;
    size_t len;
    size_t cap;
} TgByteBuffer;

typedef struct TgF32Buffer {
    float* data;
    size_t len;
    size_t cap;
} TgF32Buffer;

typedef struct TgU32Buffer {
    uint32_t* data;
    size_t len;
    size_t cap;
} TgU32Buffer;

typedef struct TgU64Buffer {
    uint64_t* data;
    size_t len;
    size_t cap;
} TgU64Buffer;

typedef struct TgCsvEdgeOptions {
    bool has_header;
    uint8_t delimiter;
    bool directed;
    const char* src_col;
    const char* dst_col;
    const char* weight_col;
    const char* nodes_csv_path;
    const char* node_col;
    bool nodes_has_header;
    size_t chunk_nodes;
    const char* cache_dir;
} TgCsvEdgeOptions;

typedef struct TgCsvFeatureOptions {
    bool has_header;
    uint8_t delimiter;
    uint8_t item_sep;
    bool weighted_idf;
    const char* node_col;
    const char* features_col;
    size_t tile_nodes;
    const char* cache_dir;
} TgCsvFeatureOptions;

typedef struct TgPgEdgeOptions {
    bool directed;
    bool direct_node_ids;
    size_t num_nodes_hint;
    const char* nodes_query;
    size_t chunk_nodes;
    const char* cache_dir;
} TgPgEdgeOptions;

const char* tg_last_error_message(void);
TgStatus tg_set_engine(TgEngine engine);
TgStatus tg_set_engine_name(const char* engine_name);
TgStatus tg_current_engine_name(char** out_name);
TgStatus tg_list_backends_json(char** out_json);
TgStatus tg_connect_cluster(
    const char* const* peer_addrs,
    size_t peer_count,
    const char* cluster_name
);
void tg_string_free(char* s);
void tg_reset_engine(void);
const char* tg_version_string(void);

/* 1. Import, Scan (Out-of-Core < 1 MB), and Export Existing Graphs */
TgStatus tg_import_csv(
    const char* csv_path,
    bool has_header,
    uint8_t delimiter,
    bool directed,
    TgGraph** out_graph
);

TgStatus tg_import_csv_ex(
    const char* csv_path,
    const TgCsvEdgeOptions* opts,
    TgGraph** out_graph
);

TgStatus tg_scan_csv(
    const char* csv_path,
    const TgCsvEdgeOptions* opts,
    TgGraph** out_graph
);

TgStatus tg_import_graphar(
    const char* root_dir,
    TgGraph** out_graph
);

TgStatus tg_import_ipc_mmap(
    const char* ipc_path,
    TgGraph** out_graph
);

TgStatus tg_scan_graphar(
    const char* root_dir,
    TgGraph** out_graph
);

TgStatus tg_scan_ipc(
    const char* ipc_path,
    size_t chunk_nodes,
    TgGraph** out_graph
);

TgStatus tg_import_edges(
    size_t num_nodes_hint,
    const uint32_t* src_ids,
    const uint32_t* dst_ids,
    const float* weights,
    size_t num_edges,
    bool directed,
    TgGraph** out_graph
);

TgStatus tg_import_temporal_edges(
    size_t num_nodes_hint,
    const uint32_t* src_ids,
    const uint32_t* dst_ids,
    const float* weights,
    const int64_t* timestamps_ms,
    size_t num_edges,
    bool directed,
    TgGraph** out_graph
);

TgStatus tg_import_arrow_batch(
    struct ArrowArray* batch_array,
    struct ArrowSchema* batch_schema,
    const char* src_col,
    const char* dst_col,
    const char* weight_col,
    const char* timestamp_col,
    bool directed,
    TgGraph** out_graph
);

TgStatus tg_import_csr(
    size_t num_nodes,
    const int64_t* indptr,
    size_t indptr_len,
    const uint32_t* indices,
    const float* weights,
    size_t num_edges,
    TgGraph** out_graph
);

TgStatus tg_export_graphar(
    const TgGraph* graph,
    const char* root_dir,
    size_t chunk_nodes
);

TgStatus tg_export_ipc(
    const TgGraph* graph,
    const char* ipc_path
);

TgStatus tg_export_csv(
    const TgGraph* graph,
    const char* csv_path,
    size_t max_edges
);

/* 2. Load Features / Vectors & Build Graphs by Computation */
TgStatus tg_load_features_csv(
    const char* csv_path,
    bool has_header,
    uint8_t delimiter,
    uint8_t item_sep,
    bool weighted_idf,
    TgFeatureSet** out_features
);

TgStatus tg_load_features_csv_ex(
    const char* csv_path,
    const TgCsvFeatureOptions* opts,
    TgFeatureSet** out_features
);

TgStatus tg_scan_features_csv(
    const char* csv_path,
    const TgCsvFeatureOptions* opts,
    TgFeatureSet** out_features
);

TgStatus tg_load_features_parquet(
    const char* parquet_path,
    const char* node_col,
    const char* features_col,
    bool weighted_idf,
    TgFeatureSet** out_features
);

TgStatus tg_encode_features_csr(
    size_t num_nodes,
    const int64_t* indptr,
    size_t indptr_len,
    const uint32_t* indices,
    size_t indices_len,
    bool weighted_idf,
    TgFeatureSet** out_features
);

TgStatus tg_features_dimensions(
    const TgFeatureSet* features,
    size_t* out_num_nodes,
    size_t* out_num_features
);

TgStatus tg_features_is_disk_scanned(
    const TgFeatureSet* features,
    bool* out_disk_scanned
);

void tg_features_free(TgFeatureSet* features);

TgStatus tg_load_vectors(
    const float* flat_data,
    size_t total_floats,
    size_t dim,
    TgVectorSet** out_vectors
);

void tg_vectors_free(TgVectorSet* vectors);

TgStatus tg_build_jaccard(
    const TgFeatureSet* features,
    size_t top_k,
    float threshold_tau,
    const char* out_dir,
    TgEngine engine,
    TgGraph** out_graph
);

TgStatus tg_build_minhash(
    const TgFeatureSet* features,
    size_t top_k,
    float threshold_tau,
    const char* out_dir,
    TgEngine engine,
    TgGraph** out_graph
);

TgStatus tg_build_cosine_knn(
    const TgVectorSet* vectors,
    size_t top_k,
    float threshold_tau,
    const char* out_dir,
    TgEngine engine,
    TgGraph** out_graph
);

TgStatus tg_build_cosine_knn_f16(
    const TgVectorSet* vectors,
    size_t top_k,
    float threshold_tau,
    const char* out_dir,
    TgEngine engine,
    TgGraph** out_graph
);

/* 3. Routine Topology Properties, Subgraphs & Zero-Copy Views */
TgStatus tg_graph_is_disk_scanned(
    const TgGraph* graph,
    bool* out_disk_scanned
);

TgStatus tg_graph_stats(
    const TgGraph* graph,
    size_t* out_num_nodes,
    size_t* out_num_edges,
    bool* out_directed,
    double* out_density
);

TgStatus tg_graph_degree(
    const TgGraph* graph,
    size_t node_id,
    uint32_t* out_degree
);

TgStatus tg_graph_has_edge(
    const TgGraph* graph,
    size_t src,
    size_t dst,
    bool* out_exists,
    float* out_weight
);

TgStatus tg_graph_subgraph(
    const TgGraph* graph,
    const uint32_t* seeds,
    size_t seeds_len,
    size_t hops,
    TgGraph** out_subgraph
);

TgStatus tg_graph_as_raw_csr(
    const TgGraph* graph,
    size_t* out_num_nodes,
    size_t* out_num_edges,
    const int64_t** out_indptr,
    const uint32_t** out_indices,
    const float** out_weights
);

TgStatus tg_graph_export_arrow_csr(
    const TgGraph* graph,
    struct ArrowArray* out_indptr_array,
    struct ArrowSchema* out_indptr_schema,
    struct ArrowArray* out_indices_array,
    struct ArrowSchema* out_indices_schema,
    struct ArrowArray* out_weights_array,
    struct ArrowSchema* out_weights_schema
);

/* 4. Centrality & Graph Mining Suite */
TgStatus tg_graph_degree_centrality(
    const TgGraph* graph,
    bool weighted,
    TgEngine engine,
    TgF32Buffer* out_scores
);

TgStatus tg_graph_eigenvector_centrality(
    const TgGraph* graph,
    uint32_t max_iters,
    float tol,
    TgEngine engine,
    TgF32Buffer* out_scores
);

TgStatus tg_graph_katz_centrality(
    const TgGraph* graph,
    float alpha,
    float beta,
    uint32_t max_iters,
    float tol,
    TgEngine engine,
    TgF32Buffer* out_scores
);

TgStatus tg_graph_pagerank(
    const TgGraph* graph,
    float alpha,
    uint32_t max_iters,
    float tol_l1,
    TgEngine engine,
    TgF32Buffer* out_scores
);

TgStatus tg_graph_ppr(
    const TgGraph* graph,
    const uint32_t* seeds,
    size_t seeds_len,
    float alpha,
    uint32_t max_iters,
    float tol_l1,
    TgEngine engine,
    TgF32Buffer* out_scores
);

TgStatus tg_features_implicit_ppr(
    const TgFeatureSet* features,
    const uint32_t* seed_nodes,
    size_t seed_len,
    float alpha,
    uint32_t max_iters,
    float tol_l1,
    TgEngine engine,
    TgF32Buffer* out_node_scores,
    TgF32Buffer* out_feature_scores
);

TgStatus tg_graph_hits(
    const TgGraph* graph,
    uint32_t max_iters,
    float tol,
    TgEngine engine,
    TgF32Buffer* out_hubs,
    TgF32Buffer* out_authorities
);

TgStatus tg_graph_betweenness_centrality(
    const TgGraph* graph,
    size_t k_samples,
    bool normalized,
    TgEngine engine,
    TgF32Buffer* out_scores
);

TgStatus tg_graph_closeness_centrality(
    const TgGraph* graph,
    size_t k_samples,
    bool harmonic,
    TgEngine engine,
    TgF32Buffer* out_scores
);

TgStatus tg_graph_bfs(
    const TgGraph* graph,
    uint32_t source,
    TgEngine engine,
    TgU32Buffer* out_hops
);

TgStatus tg_graph_sssp(
    const TgGraph* graph,
    uint32_t source,
    float delta,
    TgEngine engine,
    TgF32Buffer* out_distances
);

TgStatus tg_graph_wcc(
    const TgGraph* graph,
    TgEngine engine,
    TgU32Buffer* out_components
);

TgStatus tg_graph_scc(
    const TgGraph* graph,
    TgEngine engine,
    TgU32Buffer* out_components
);

TgStatus tg_graph_toposort(
    const TgGraph* graph,
    TgEngine engine,
    TgU32Buffer* out_order
);

TgStatus tg_graph_leiden(
    const TgGraph* graph,
    float resolution,
    TgEngine engine,
    TgU32Buffer* out_labels,
    size_t* out_num_communities,
    double* out_modularity
);

TgStatus tg_graph_louvain(
    const TgGraph* graph,
    float resolution,
    TgEngine engine,
    TgU32Buffer* out_labels,
    size_t* out_num_communities,
    double* out_modularity
);

TgStatus tg_graph_lpa(
    const TgGraph* graph,
    uint32_t max_iters,
    TgEngine engine,
    TgU32Buffer* out_labels,
    size_t* out_num_communities
);

TgStatus tg_graph_k_core(
    const TgGraph* graph,
    TgEngine engine,
    TgU32Buffer* out_cores
);

TgStatus tg_graph_triangles(
    const TgGraph* graph,
    TgEngine engine,
    uint64_t* out_total_triangles,
    TgU64Buffer* out_per_node_triangles,
    TgF32Buffer* out_local_clustering
);

/* 4. Topology queries, operators and vertex names */
TgStatus tg_graph_neighbors(
    const TgGraph* graph,
    size_t node_id,
    TgU32Buffer* out_indices,
    TgF32Buffer* out_weights
);

TgStatus tg_graph_degree_histogram(const TgGraph* graph, TgU64Buffer* out_histogram);

TgStatus tg_graph_transpose(const TgGraph* graph, TgGraph** out_graph);

TgStatus tg_graph_induced_subgraph(
    const TgGraph* graph,
    const uint32_t* nodes,
    size_t nodes_len,
    TgGraph** out_graph
);

TgStatus tg_graph_filter_edges(const TgGraph* graph, float min_weight, TgGraph** out_graph);

TgStatus tg_graph_filter_time_window(
    const TgGraph* graph,
    int64_t min_ts_ms,
    int64_t max_ts_ms,
    TgGraph** out_graph
);

TgStatus tg_graph_add_edges(
    TgGraph* graph,
    const uint32_t* src_ids,
    const uint32_t* dst_ids,
    const float* weights,
    size_t num_edges
);

TgStatus tg_graph_add_temporal_edges(
    TgGraph* graph,
    const uint32_t* src_ids,
    const uint32_t* dst_ids,
    const float* weights,
    const int64_t* timestamps_ms,
    size_t num_edges
);

TgStatus tg_graph_remove_edges(
    TgGraph* graph,
    const uint32_t* src_ids,
    const uint32_t* dst_ids,
    size_t num_edges
);

TgStatus tg_graph_compact(TgGraph* graph);

TgStatus tg_graph_pending_delta_edges(const TgGraph* graph, size_t* out_pending_edges);

TgStatus tg_graph_mst(
    const TgGraph* graph,
    TgEngine engine,
    TgU32Buffer* out_src,
    TgU32Buffer* out_dst,
    TgF32Buffer* out_weights
);

/* `out_found == false` means no path exists; the path buffer is then empty and the call succeeds. */
TgStatus tg_graph_astar(
    const TgGraph* graph,
    uint32_t source,
    uint32_t target,
    TgEngine engine,
    bool* out_found,
    float* out_distance,
    TgU32Buffer* out_path
);

TgStatus tg_graph_articulation_points(
    const TgGraph* graph,
    TgEngine engine,
    TgU32Buffer* out_points
);

TgStatus tg_graph_bridges(
    const TgGraph* graph,
    TgEngine engine,
    TgU32Buffer* out_src,
    TgU32Buffer* out_dst
);

/* `k_samples == 0` runs exact Brandes instead of a K-pivot approximation. */
TgStatus tg_graph_harmonic_centrality(
    const TgGraph* graph,
    size_t k_samples,
    TgEngine engine,
    TgF32Buffer* out_scores
);

TgStatus tg_graph_clustering_coefficient(
    const TgGraph* graph,
    TgEngine engine,
    TgF32Buffer* out_coefficients
);

/* Negative-weight shortest paths, Top-K loopless simple paths, cycle extraction, Dinic max-flow/min-cut,
   K-Truss edge peeling, Welsh-Powell coloring, link prediction, Edmonds Blossom matching & Steiner tree. */
TgStatus tg_graph_bellman_ford(
    const TgGraph* graph,
    uint32_t source,
    TgEngine engine,
    bool* out_has_negative_cycle,
    TgF32Buffer* out_distances,
    TgU32Buffer* out_predecessors
);

TgStatus tg_graph_k_shortest_paths(
    const TgGraph* graph,
    uint32_t source,
    uint32_t target,
    size_t k,
    TgEngine engine,
    TgF32Buffer* out_distances,
    TgU32Buffer* out_path_offsets,
    TgU32Buffer* out_path_nodes
);

TgStatus tg_graph_find_cycle(
    const TgGraph* graph,
    bool has_source,
    uint32_t source,
    TgEngine engine,
    bool* out_has_cycle,
    TgU32Buffer* out_cycle
);

TgStatus tg_graph_max_flow(
    const TgGraph* graph,
    uint32_t source,
    uint32_t sink,
    TgEngine engine,
    double* out_max_flow,
    TgByteBuffer* out_source_partition
);

TgStatus tg_graph_k_truss(
    const TgGraph* graph,
    TgEngine engine,
    uint32_t* out_max_truss,
    TgU32Buffer* out_src,
    TgU32Buffer* out_dst,
    TgU32Buffer* out_trussness
);

/* Welsh-Powell greedy proper vertex coloring (heuristic upper bound `num_colors >= chi(G)`). */
TgStatus tg_graph_greedy_coloring(
    const TgGraph* graph,
    TgEngine engine,
    uint32_t* out_num_colors,
    TgU32Buffer* out_colors
);

TgStatus tg_graph_link_prediction(
    const TgGraph* graph,
    const uint32_t* src_ids,
    const uint32_t* dst_ids,
    size_t num_pairs,
    TgLinkPredictionMetric metric,
    TgEngine engine,
    TgF32Buffer* out_scores
);

TgStatus tg_graph_max_weight_matching(
    const TgGraph* graph,
    bool max_cardinality,
    TgEngine engine,
    double* out_total_weight,
    TgU32Buffer* out_src,
    TgU32Buffer* out_dst,
    TgF32Buffer* out_weights
);

/* Kou-Markowsky-Berman `2(1 - 1/|L|)`-approximation Steiner Tree (NP-hard on general graphs). */
TgStatus tg_graph_steiner_tree(
    const TgGraph* graph,
    const uint32_t* terminals,
    size_t terminals_len,
    TgEngine engine,
    TgU32Buffer* out_src,
    TgU32Buffer* out_dst,
    TgF32Buffer* out_weights
);

/* Vertex names passed to `import_*`; `*out_names` is null and `*out_count` is 0 when absent. */
TgStatus tg_graph_node_names(
    const TgGraph* graph,
    char*** out_names,
    size_t* out_count
);

void tg_node_names_free(char** names, size_t count);

/* Pure zero-compute Cosmos.gl (@cosmos.gl/graph) HTML export & explicit 2D ForceAtlas2 layout.
   Optional `coords_x`/`coords_y`, `communities`, and `node_scores` may be NULL or length `attr_len == num_nodes`. */
TgStatus tg_export_html(
    const TgGraph* graph,
    const char* html_path,
    size_t max_nodes,
    size_t max_edges,
    const float* coords_x,
    const float* coords_y,
    const uint32_t* communities,
    const float* node_scores,
    size_t attr_len
);

TgStatus tg_graph_layout_forceatlas2(
    const TgGraph* graph,
    uint32_t iterations,
    const uint32_t* communities,
    size_t communities_len,
    TgF32Buffer* out_x,
    TgF32Buffer* out_y
);

/* Programmable graph construction, edge mapping, synchronous message passing, and zero-edge ImplicitGraph. */
TgStatus tg_build_from_kernel_json(
    const char* nodes_json,
    const char* spec_json,
    TgEngine engine,
    TgGraph** out_graph
);

TgStatus tg_graph_map_edges_kernel_json(
    const TgGraph* graph,
    const char* nodes_json,
    const char* spec_json,
    TgGraph** out_graph
);

TgStatus tg_graph_propagate_json(
    const TgGraph* graph,
    const char* spec_json,
    TgEngine engine,
    TgF32Buffer* out_states,
    size_t* out_channels,
    uint32_t* out_iterations,
    float* out_residual_l1
);

TgStatus tg_implicit_graph_create(
    size_t num_nodes,
    size_t dim,
    const float* query_factors,
    size_t query_len,
    const float* key_factors,
    size_t key_len,
    const char* feature_map_json,
    TgImplicitGraph** out_implicit
);

TgStatus tg_implicit_graph_pagerank(
    const TgImplicitGraph* implicit_graph,
    const uint32_t* seeds,
    size_t seeds_len,
    float alpha,
    uint32_t max_iters,
    float tol_l1,
    TgF32Buffer* out_scores
);

TgStatus tg_implicit_graph_hits(
    const TgImplicitGraph* implicit_graph,
    uint32_t max_iters,
    float tol,
    TgF32Buffer* out_hubs,
    TgF32Buffer* out_authorities
);

TgStatus tg_implicit_graph_materialize_topk(
    const TgImplicitGraph* implicit_graph,
    size_t top_k,
    float threshold_tau,
    TgGraph** out_graph
);

void tg_implicit_graph_free(TgImplicitGraph* implicit_graph);

/* Streaming delta snapshot compaction & PostgreSQL binary COPY connector (`--features postgres`). */
TgStatus tg_graph_compact_to_ipc(
    const TgGraph* graph,
    const char* ipc_path
);

TgStatus tg_import_pg(
    const char* dsn,
    const char* query,
    bool directed,
    TgGraph** out_graph
);

TgStatus tg_import_pg_ex(
    const char* dsn,
    const char* query,
    const TgPgEdgeOptions* opts,
    TgGraph** out_graph
);

TgStatus tg_scan_pg(
    const char* dsn,
    const char* query,
    const TgPgEdgeOptions* opts,
    TgGraph** out_graph
);

TgStatus tg_load_vectors_pg(
    const char* dsn,
    const char* query,
    TgVectorSet** out_vectors,
    size_t* out_num_nodes,
    size_t* out_dim
);

TgStatus tg_export_pg(
    const TgGraph* graph,
    const char* dsn,
    const char* table,
    size_t* out_rows
);

TgStatus tg_export_node_scores_pg(
    const TgGraph* graph,
    const char* dsn,
    const char* table,
    const float* scores,
    size_t scores_len,
    size_t* out_rows
);

TgStatus tg_export_node_labels_pg(
    const TgGraph* graph,
    const char* dsn,
    const char* table,
    const uint32_t* labels,
    size_t labels_len,
    size_t* out_rows
);

bool tg_has_postgres_backend(void);
bool tg_has_redb_backend(void);
bool tg_has_object_store_backend(void);

/* Typed provenance edges, object_store GraphAr URI reader, GraphRAG ContextSubgraph & CausalSubgraph. */
TgStatus tg_import_graphar_uri(
    const char* uri,
    TgGraph** out_graph
);

TgStatus tg_import_typed_edges(
    size_t num_nodes_hint,
    const uint32_t* src_ids,
    const uint32_t* dst_ids,
    const float* weights,
    const uint16_t* edge_types,
    const int64_t* edge_seq_ids,
    size_t num_edges,
    const uint16_t* node_types,
    size_t node_types_len,
    bool directed,
    TgGraph** out_graph
);

TgStatus tg_graph_add_typed_edges(
    TgGraph* graph,
    const uint32_t* src_ids,
    const uint32_t* dst_ids,
    const float* weights,
    const uint16_t* edge_types,
    const int64_t* edge_seq_ids,
    size_t num_edges
);

TgStatus tg_graph_set_node_types(
    TgGraph* graph,
    const uint32_t* node_ids,
    const uint16_t* node_types,
    size_t count
);

TgStatus tg_graph_context_subgraph_json(
    const TgGraph* graph,
    const char* opts_json,
    char** out_result_json,
    TgGraph** out_subgraph
);

TgStatus tg_graph_causal_subgraph_json(
    const TgGraph* graph,
    const char* opts_json,
    char** out_result_json,
    TgGraph** out_subgraph
);

/* Portable 32-bit RoaringBitmap node-mask serialization & zero-copy masked graph analytics. */
TgStatus tg_encode_roaring(
    const uint32_t* nodes,
    size_t nodes_len,
    TgByteBuffer* out_bytes
);

TgStatus tg_decode_roaring(
    const uint8_t* roaring_bytes,
    size_t bytes_len,
    TgU32Buffer* out_nodes
);

TgStatus tg_graph_filter_nodes_roaring(
    const TgGraph* graph,
    const uint8_t* roaring_bytes,
    size_t bytes_len,
    TgGraph** out_graph
);

TgStatus tg_graph_subgraph_roaring(
    const TgGraph* graph,
    const uint32_t* seeds,
    size_t seeds_len,
    size_t hops,
    const uint8_t* roaring_bytes,
    size_t bytes_len,
    TgGraph** out_graph
);

TgStatus tg_graph_bfs_roaring(
    const TgGraph* graph,
    uint32_t source,
    const uint8_t* roaring_bytes,
    size_t bytes_len,
    TgU32Buffer* out_hops
);

TgStatus tg_graph_pagerank_roaring(
    const TgGraph* graph,
    float alpha,
    uint32_t max_iters,
    float tol_l1,
    const uint8_t* roaring_bytes,
    size_t bytes_len,
    TgF32Buffer* out_scores
);

TgStatus tg_graph_ppr_roaring(
    const TgGraph* graph,
    const uint32_t* seeds,
    size_t seeds_len,
    float alpha,
    uint32_t max_iters,
    float tol_l1,
    const uint8_t* roaring_bytes,
    size_t bytes_len,
    TgF32Buffer* out_scores
);

TgStatus tg_graph_leiden_roaring(
    const TgGraph* graph,
    float resolution,
    const uint8_t* roaring_bytes,
    size_t bytes_len,
    TgU32Buffer* out_labels,
    size_t* out_num_communities,
    double* out_modularity
);

/* Embedded pure-Rust redb MVCC space-scoped vertex dictionary & watermarks (`--features redb`). */
TgStatus tg_meta_store_open(
    const char* db_path,
    TgMetaStore** out_store
);

void tg_meta_store_free(TgMetaStore* store);

TgStatus tg_meta_intern_nodes(
    const TgMetaStore* store,
    const char* const* keys,
    size_t keys_len,
    TgU32Buffer* out_ids
);

TgStatus tg_meta_lookup_id(
    const TgMetaStore* store,
    const char* key,
    bool* out_found,
    uint32_t* out_id
);

TgStatus tg_meta_lookup_key(
    const TgMetaStore* store,
    uint32_t node_id,
    bool* out_found,
    char** out_key
);

TgStatus tg_meta_num_nodes(
    const TgMetaStore* store,
    uint32_t* out_num_nodes
);

TgStatus tg_meta_set_watermark(
    const TgMetaStore* store,
    const char* graph_name,
    int64_t last_seq_id,
    const char* snapshot_path
);

TgStatus tg_meta_get_watermark_json(
    const TgMetaStore* store,
    const char* graph_name,
    char** out_json
);

TgStatus tg_meta_intern_space_nodes(
    const TgMetaStore* store,
    const char* space_id,
    const char* const* keys,
    size_t keys_len,
    TgU32Buffer* out_ids
);

/* Resolve `ids` (`u32`) back to external vertex keys inside `space_id`; free `*out_keys` via `tg_node_names_free`. */
TgStatus tg_meta_resolve_space_nodes(
    const TgMetaStore* store,
    const char* space_id,
    const uint32_t* ids,
    size_t ids_len,
    char*** out_keys,
    size_t* out_count
);

/* Exponential Random Graph Model (ERGM) parameter inference (`exact_mple`, Raftery `sampled_mple`,
   or parallel multi-chain `mcmc_mle`) and Tie-No-Tie (`TNT`) network simulation.
   Free `*out_result_json` via `tg_string_free`, and `*out_sim_graph` via `tg_graph_free`. */
TgStatus tg_graph_ergm_fit_json(
    const TgGraph* graph,
    const char* opts_json,
    TgEngine engine,
    char** out_result_json
);

TgStatus tg_graph_ergm_simulate_json(
    const TgGraph* graph,
    const char* opts_json,
    TgEngine engine,
    TgGraph** out_sim_graph
);

TgStatus tg_graph_ergm_gof_json(
    const TgGraph* graph,
    const char* opts_json,
    TgEngine engine,
    char** out_result_json
);

void tg_graph_free(TgGraph* graph);
void tg_byte_buffer_free(TgByteBuffer buf);
void tg_f32_buffer_free(TgF32Buffer buf);
void tg_u32_buffer_free(TgU32Buffer buf);
void tg_u64_buffer_free(TgU64Buffer buf);

#ifdef __cplusplus
}
#endif

#endif /* TIDEGRAPH_H */
