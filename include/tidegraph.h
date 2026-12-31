/* C99 ABI header for TideGraph (crates/ffi), maintained by hand and checked by scripts/check_abi.py. */

#ifndef TIDEGRAPH_H
#define TIDEGRAPH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Library version. scripts/check_versions.py keeps it equal to the workspace Cargo.toml. */
#define TG_VERSION_MAJOR 0
#define TG_VERSION_MINOR 6
#define TG_VERSION_PATCH 0
#define TG_VERSION_STRING "0.6.0"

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

#ifndef ARROW_C_STREAM_INTERFACE
#define ARROW_C_STREAM_INTERFACE
struct ArrowArrayStream {
    int (*get_schema)(struct ArrowArrayStream*, struct ArrowSchema*);
    int (*get_next)(struct ArrowArrayStream*, struct ArrowArray*);
    const char* (*get_last_error)(struct ArrowArrayStream*);
    void (*release)(struct ArrowArrayStream*);
    void* private_data;
};
#endif /* ARROW_C_STREAM_INTERFACE */

typedef enum TgStatus {
    TG_STATUS_OK = 0,
    TG_STATUS_INVALID_ARGUMENT = 1,
    TG_STATUS_IO_ERROR = 2,
    TG_STATUS_BACKEND_UNAVAILABLE = 3,
    TG_STATUS_RUNTIME_ERROR = 4,
    TG_STATUS_BACKEND_UNSUPPORTED = 5,
    TG_STATUS_CANCELLED = 6,
    TG_STATUS_BUDGET_EXCEEDED = 7,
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

/* Numeric result columns use Arrow C Data. For each column pass a distinct,
 * writable pair of empty ArrowArray and ArrowSchema slots, including for
 * zero-length results. On success the array owns the values independently
 * of the graph and schema. Release both slots using their callbacks.
 * Nothing is published on error. Byte buffers are for serialized blobs.
 * Arrow C format strings for numeric vector results:
 *   I (UInt32) for node IDs, components, labels, hop counts, path offsets,
 *     predecessors, core numbers, trussness and colors.
 *   L (UInt64) for degree histograms and per-node triangle counts.
 *   C (UInt8) for the source partition returned by tg_graph_max_flow.
 *   f (Float32) for scores, distances, weights, coordinates and states.
 * tg_graph_triangles requires both result pairs as well as the scalar total.
 * CSR export and structured results describe their child types separately. */

/* Use the matching TG_*_OPTIONS_INIT macro. NULL options request native defaults.
 * A non-NULL pointer must expose version and struct_size. For a supported version,
 * the caller supplies that many initialized bytes, with at least the full v1 layout.
 * Unknown flags are errors. Extra trailing bytes without new flags are ignored.
 * TG_IMPORT_HOST_LIMIT applies to features, catalog, Arrow and PG.
 * TG_IMPORT_SCRATCH_LIMIT applies to Arrow and PG.
 * A set flag with a zero value explicitly disables that resource. */
#define TG_IMPORT_OPTIONS_VERSION 1u
#define TG_IMPORT_HOST_LIMIT 1u
#define TG_IMPORT_SCRATCH_LIMIT 2u

typedef struct TgArrowEdgeOptions {
    uint32_t version;
    uint32_t struct_size;
    uint32_t flags;
    bool directed;
    bool retain_extra_properties;
    const char* src_col;
    const char* dst_col;
    const char* weight_col;
    const char* timestamp_col;
    const char* edge_type_col;
    const char* edge_seq_id_col;
    size_t num_nodes_hint; /* zero infers from endpoints */
    size_t chunk_nodes; /* zero selects the native default */
    const char* cache_dir;
    const char* mode;
    size_t host_limit_bytes;
    size_t scratch_limit_bytes;
} TgArrowEdgeOptions;
#define TG_ARROW_EDGE_OPTIONS_INIT { TG_IMPORT_OPTIONS_VERSION, sizeof(TgArrowEdgeOptions), 0, true, true, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, NULL, NULL, 0, 0 }

typedef struct TgCsvEdgeOptions {
    uint32_t version;
    uint32_t struct_size;
    uint32_t flags;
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
    const char* timestamp_col;
    const char* mode; /* NULL or "auto", "full", "lazy" */
} TgCsvEdgeOptions;
#define TG_CSV_EDGE_OPTIONS_INIT { TG_IMPORT_OPTIONS_VERSION, sizeof(TgCsvEdgeOptions), 0, true, 0, false, NULL, NULL, NULL, NULL, NULL, true, 0, NULL, NULL, NULL }

typedef struct TgFeatureLoadOptions {
    uint32_t version;
    uint32_t struct_size;
    uint32_t flags;
    bool has_header;
    uint8_t delimiter;
    uint8_t item_sep;
    bool weighted_idf;
    const char* node_col;
    const char* features_col;
    size_t tile_nodes;
    const char* cache_dir;
    const char* mode; /* NULL defaults to auto */
    size_t host_limit_bytes;
} TgFeatureLoadOptions;
#define TG_FEATURE_LOAD_OPTIONS_INIT { TG_IMPORT_OPTIONS_VERSION, sizeof(TgFeatureLoadOptions), 0, true, 0, 0, true, NULL, NULL, 0, NULL, NULL, 0 }

typedef struct TgPgEdgeOptions {
    uint32_t version;
    uint32_t struct_size;
    uint32_t flags;
    bool directed;
    bool direct_node_ids;
    size_t num_nodes_hint;
    const char* nodes_query;
    size_t chunk_nodes;
    const char* cache_dir;
    const char* mode; /* NULL defaults to auto */
    size_t host_limit_bytes;
    size_t scratch_limit_bytes;
} TgPgEdgeOptions;
#define TG_PG_EDGE_OPTIONS_INIT { TG_IMPORT_OPTIONS_VERSION, sizeof(TgPgEdgeOptions), 0, true, false, 0, NULL, 0, NULL, NULL, 0, 0 }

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
/* Compare before passing handles or options to the linked library. */
#define TG_ABI_VERSION 2u
uint32_t tg_abi_version(void);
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

/* Read-only probe. Free the returned UTF-8 JSON with tg_string_free. */
TgStatus tg_preflight_csv_json(
    const char* csv_path,
    const TgCsvEdgeOptions* opts,
    char** out_json
);

/* Optional target: mst, bfs_batches, wcc_batches or pagerank_batches.
 * Only mst accepts an algorithm. NULL or empty omits the option. */
TgStatus tg_preflight_csv_for_json(
    const char* csv_path,
    const TgCsvEdgeOptions* opts,
    const char* target_op,
    const char* algorithm,
    char** out_json
);

/* NULL options select auto. Strings are borrowed only during the call.
 * Keep all files immutable while any lazy graph or borrowed view is alive. */
typedef struct TgCatalogOptions {
    uint32_t version;
    uint32_t struct_size;
    uint32_t flags;
    const char* mode;       /* NULL, "auto", "full" or "lazy" */
    size_t chunk_nodes;     /* IPC only, 0 uses the default */
    size_t host_limit_bytes;
} TgCatalogOptions;
#define TG_CATALOG_OPTIONS_INIT { TG_IMPORT_OPTIONS_VERSION, sizeof(TgCatalogOptions), 0, NULL, 0, 0 }

TgStatus tg_import_graphar(
    const char* root_dir,
    const TgCatalogOptions* opts,
    TgGraph** out_graph
);

TgStatus tg_import_ipc(
    const char* ipc_path,
    const TgCatalogOptions* opts,
    TgGraph** out_graph
);

/* format must be "graphar" or "ipc". Free JSON with tg_string_free. */
TgStatus tg_preflight_catalog_json(
    const char* path,
    const char* format,
    const TgCatalogOptions* opts,
    char** out_json
);

/* Optional target: mst, bfs_batches, wcc_batches or pagerank_batches.
 * Only mst accepts an algorithm. NULL or empty omits the option. */
TgStatus tg_preflight_catalog_for_json(
    const char* path,
    const char* format,
    const TgCatalogOptions* opts,
    const char* target_op,
    const char* algorithm,
    char** out_json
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

/* Both calls borrow the schema and consume one exported array, including on
 * errors after transfer. Only release an array if its release pointer is still
 * set. Export a fresh array for import after preflight. Free JSON with tg_string_free. */
TgStatus tg_import_arrow_batch(
    struct ArrowArray* batch_array,
    const struct ArrowSchema* batch_schema,
    const TgArrowEdgeOptions* opts,
    TgGraph** out_graph
);

TgStatus tg_preflight_arrow_json(
    struct ArrowArray* batch_array,
    const struct ArrowSchema* batch_schema,
    const TgArrowEdgeOptions* opts,
    char** out_json
);

/* Optional target: mst, bfs_batches, wcc_batches or pagerank_batches.
 * Only mst accepts an algorithm. NULL or empty omits the option. */
TgStatus tg_preflight_arrow_for_json(
    struct ArrowArray* batch_array,
    const struct ArrowSchema* batch_schema,
    const TgArrowEdgeOptions* opts,
    const char* target_op,
    const char* algorithm,
    char** out_json
);

/* Import a forward-only Arrow C Stream synchronously. Provide valid callbacks
 * and non-nullable struct rows. The stream moves after argument validation.
 * Release it only if stream->release is still set on return. Each returned
 * array has independent ownership. Producer errors abort before publication.
 * A stream with a schema and no batches represents an empty edge set. */
TgStatus tg_import_arrow_stream(
    struct ArrowArrayStream* stream,
    const TgArrowEdgeOptions* opts,
    TgGraph** out_graph
);

/* Direct access to a server graph space. Requires tg-ffi/flight. No Worker
 * registration. The endpoint is a numeric IPv4:port or [IPv6]:port on a trusted
 * network or local tunnel (plaintext HTTP/2). NULL token omits authentication.
 * The client owns its connection. Do not free during a call. Overlapping calls
 * on a client fail. Snapshot handles are immutable and independently owned. */
typedef struct TgSpaceClient TgSpaceClient;
typedef struct TgEditSnapshot TgEditSnapshot;

typedef struct TgEditInfo {
    int64_t applied_seq;
    size_t num_nodes;
    bool directed;
} TgEditInfo;

typedef struct TgSpaceReceipt {
    int64_t applied_seq;
    size_t num_nodes;
    size_t num_edges; /* adjacency entries, including mirrors */
    size_t logical_num_edges;
    size_t num_self_loops;
    bool directed;
    bool disk_scanned;
} TgSpaceReceipt;

TgStatus tg_space_client_connect(
    const char* address, const char* token, uint64_t timeout_ms, TgSpaceClient** out_client
);
void tg_space_client_free(TgSpaceClient* client);

TgStatus tg_space_edit_snapshot(
    const TgSpaceClient* client, const char* name,
    TgEditSnapshot** out_snapshot, TgEditInfo* out_info
);
void tg_edit_snapshot_free(TgEditSnapshot* snapshot);

/* ADMIN mounts/replaces a graph. cache_dir must be NULL or empty. Both writes
 * borrow a batch schema, consume the array or stream after validation and clear
 * outputs on failure. Release input slots only if release is still set. Stream
 * callbacks run synchronously on the calling thread and must return promptly.
 * expected_rows counts input rows before mirroring. No automatic write retries.
 * After a timeout, check server state and the application log before retrying. */
TgStatus tg_space_import_arrow_batch(
    const TgSpaceClient* client, const char* name, struct ArrowArray* batch,
    const struct ArrowSchema* schema, int64_t seq_id,
    const TgArrowEdgeOptions* opts, TgSpaceReceipt* out
);
TgStatus tg_space_import_arrow_stream(
    const TgSpaceClient* client, const char* name, struct ArrowArrayStream* stream,
    size_t expected_rows, int64_t seq_id, const TgArrowEdgeOptions* opts, TgSpaceReceipt* out
);

/* WRITE requires a current parent from the same space. Supply non-null columns
 * src:uint32, dst:uint32, edge_seq_id:int64. Count each undirected edge once.
 * The parent is borrowed. Resolve IDs again on conflict. The new seq_id must
 * advance applied_seq. NULL host_limit_bytes uses the server default. */
TgStatus tg_space_remove_edges_by_id(
    const TgSpaceClient* client, const TgEditSnapshot* parent, struct ArrowArray* batch,
    const struct ArrowSchema* schema, int64_t seq_id, const size_t* host_limit_bytes, TgSpaceReceipt* out
);
TgStatus tg_space_remove_edges_by_id_stream(
    const TgSpaceClient* client, const TgEditSnapshot* parent, struct ArrowArrayStream* stream,
    size_t expected_rows, int64_t seq_id, const size_t* host_limit_bytes, TgSpaceReceipt* out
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
/* opts may be NULL for defaults. Parquet reads Utf8 and List<Utf8> columns. */
TgStatus tg_load_features_csv(
    const char* path,
    const TgFeatureLoadOptions* opts,
    TgFeatureSet** out_features
);
TgStatus tg_load_features_parquet(
    const char* path,
    const TgFeatureLoadOptions* opts,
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

/* The options and UTF-8 strings are borrowed until the call returns.
 * NULL options use K=32, tau=0.30 for sparse inputs or 0.45 for vectors.
 * tile_nodes=0 uses the runtime default. neighbors accepts "directed"
 * (default), "union" or "mutual". Disk output requires a new out_dir.
 * work_dir is the optional checkpoint root. Release results with tg_graph_free. */
#define TG_BUILD_OPTIONS_VERSION 1u
#define TG_BUILD_DISK_OUTPUT 1u
typedef struct TgBuildOptions {
    uint32_t version;
    uint32_t struct_size;
    uint32_t flags;
    size_t top_k;
    float threshold_tau;
    size_t tile_nodes;
    const char* neighbors;
    const char* work_dir;
    const char* out_dir;
} TgBuildOptions;
#define TG_BUILD_OPTIONS_INIT(k, tau) { TG_BUILD_OPTIONS_VERSION, sizeof(TgBuildOptions), 0, (k), (tau), 0, NULL, NULL, NULL }

TgStatus tg_build_jaccard(
    const TgFeatureSet* features,
    const TgBuildOptions* opts,
    TgEngine engine,
    TgGraph** out_graph
);

TgStatus tg_build_minhash(
    const TgFeatureSet* features,
    const TgBuildOptions* opts,
    TgEngine engine,
    TgGraph** out_graph
);

TgStatus tg_build_cosine_knn(
    const TgVectorSet* vectors,
    const TgBuildOptions* opts,
    TgEngine engine,
    TgGraph** out_graph
);

TgStatus tg_build_cosine_knn_f16(
    const TgVectorSet* vectors,
    const TgBuildOptions* opts,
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

/* Counts come from the same snapshot. Unrequested outputs may be NULL. */
TgStatus tg_graph_edge_counts(
    const TgGraph* graph,
    size_t* out_entries,
    size_t* out_logical_edges,
    size_t* out_self_loops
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
    struct ArrowArray* out_scores,
    struct ArrowSchema* out_scores_schema
);

/* Scores use non-nullable float32 columns.
 * Supply independent empty slots. Failure leaves both slots untouched.
 * Invoke each release callback once, in either order. The array retains
 * its memory reservation independently of the graph and schema. */
TgStatus tg_graph_eigenvector_centrality(
    const TgGraph* graph,
    uint32_t max_iters,
    float tol,
    TgEngine engine,
    struct ArrowArray* out_scores,
    struct ArrowSchema* out_schema
);

TgStatus tg_graph_katz_centrality(
    const TgGraph* graph,
    float alpha,
    float beta,
    uint32_t max_iters,
    float tol,
    TgEngine engine,
    struct ArrowArray* out_scores,
    struct ArrowSchema* out_schema
);

TgStatus tg_graph_pagerank(
    const TgGraph* graph,
    float alpha,
    uint32_t max_iters,
    float tol_l1,
    TgEngine engine,
    struct ArrowArray* out_scores,
    struct ArrowSchema* out_schema
);

TgStatus tg_graph_ppr(
    const TgGraph* graph,
    const uint32_t* seeds,
    size_t seeds_len,
    float alpha,
    uint32_t max_iters,
    float tol_l1,
    TgEngine engine,
    struct ArrowArray* out_scores,
    struct ArrowSchema* out_schema
);

TgStatus tg_features_implicit_ppr(
    const TgFeatureSet* features,
    const uint32_t* seed_nodes,
    size_t seed_len,
    float alpha,
    uint32_t max_iters,
    float tol_l1,
    TgEngine engine,
    struct ArrowArray* out_node_scores,
    struct ArrowSchema* out_node_scores_schema,
    struct ArrowArray* out_feature_scores,
    struct ArrowSchema* out_feature_scores_schema
);

TgStatus tg_graph_hits(
    const TgGraph* graph,
    uint32_t max_iters,
    float tol,
    TgEngine engine,
    struct ArrowArray* out_hubs,
    struct ArrowSchema* out_hubs_schema,
    struct ArrowArray* out_authorities,
    struct ArrowSchema* out_authorities_schema
);

TgStatus tg_graph_betweenness_centrality(
    const TgGraph* graph,
    size_t k_samples,
    bool normalized,
    TgEngine engine,
    struct ArrowArray* out_scores,
    struct ArrowSchema* out_scores_schema
);

TgStatus tg_graph_closeness_centrality(
    const TgGraph* graph,
    size_t k_samples,
    bool harmonic,
    TgEngine engine,
    struct ArrowArray* out_scores,
    struct ArrowSchema* out_scores_schema
);

TgStatus tg_graph_bfs(
    const TgGraph* graph,
    uint32_t source,
    TgEngine engine,
    struct ArrowArray* out_hops,
    struct ArrowSchema* out_hops_schema
);

/* One-way cancellation signal. tg_cancel may run concurrently with a job.
 * Keep the token alive through open and all concurrent tg_cancel calls.
 * A returned cursor retains its own reference. Free the handle exactly once. */
typedef struct TgCancellation TgCancellation;
TgStatus tg_cancellation_new(TgCancellation** out);
TgStatus tg_cancel(const TgCancellation* token);
void tg_cancellation_free(TgCancellation* token);

/* Versioned options for ordered results. NULL selects defaults. Set a limit flag
 * to distinguish an explicit zero from an omitted limit. Paths are UTF-8.
 * HOST is before the worker watermark. SCRATCH=0 forbids state spill.
 * CACHE=0 keeps one window. Omitted CACHE selects the operator policy. */
#define TG_BATCH_OPTIONS_VERSION 1u
#define TG_BATCH_HOST_LIMIT 1u
#define TG_BATCH_SCRATCH_LIMIT 2u
#define TG_BATCH_CACHE_LIMIT 4u
typedef struct TgBatchOptions {
    uint32_t version;
    uint32_t struct_size;
    uint32_t flags;
    size_t host_limit_bytes;
    size_t scratch_limit_bytes;
    size_t chunk_cache_limit_bytes;
    const char* scratch_dir;
    const TgCancellation* cancellation;
} TgBatchOptions;
#define TG_BATCH_OPTIONS_INIT { TG_BATCH_OPTIONS_VERSION, sizeof(TgBatchOptions), 0, 0, 0, 0, NULL, NULL }

typedef struct TgBatchCursor TgBatchCursor;

/* Release returned JSON with tg_string_free. */
TgStatus tg_graph_explain_bfs_batches_json(
    const TgGraph* graph, uint32_t source, TgEngine engine,
    const TgBatchOptions* opts, char** out_json
);

/* Completes traversal synchronously. The returned cursor owns the result,
 * so the graph can be closed immediately. Use one reader per cursor. */
TgStatus tg_graph_bfs_open(
    const TgGraph* graph, uint32_t source, TgEngine engine,
    const TgBatchOptions* opts, TgBatchCursor** out_cursor
);

/* WCC returns dense labels in ascending node order. */
TgStatus tg_graph_explain_wcc_batches_json(
    const TgGraph* graph, TgEngine engine,
    const TgBatchOptions* opts, char** out_json
);

/* Completes traversal synchronously. The returned cursor owns the result,
 * so the graph can be closed immediately. Use one reader per cursor. */
TgStatus tg_graph_wcc_open(
    const TgGraph* graph, TgEngine engine,
    const TgBatchOptions* opts, TgBatchCursor** out_cursor
);

/* PageRank uses the same cursor and limits. Scores are delivered after all
 * iterations. Check work.converged in the report before publishing scores. */
TgStatus tg_graph_explain_pagerank_batches_json(
    const TgGraph* graph, float alpha, uint32_t max_iters, float tol_l1,
    TgEngine engine, const TgBatchOptions* opts, char** out_json
);
TgStatus tg_graph_pagerank_open(
    const TgGraph* graph, float alpha, uint32_t max_iters, float tol_l1,
    TgEngine engine, const TgBatchOptions* opts, TgBatchCursor** out_cursor
);

/* Return the first global node ID and one read-only Arrow array.
 * BFS and WCC return uint32 (format I), PageRank returns float32 (format f).
 * In BFS, UINT32_MAX denotes unreachable nodes. Supply distinct empty/released slots.
 * Release array and schema exactly once before advancing. On success with
 * array.release == NULL the stream is exhausted. Errors leave outputs unchanged.
 * A live array pins the workspace even if the cursor is freed. */
TgStatus tg_batch_next(
    TgBatchCursor* cursor, size_t* out_first_node,
    struct ArrowArray* out_array, struct ArrowSchema* out_schema
);

/* Final plan and I/O counts after end of stream. Free with tg_string_free. */
TgStatus tg_batch_report_json(const TgBatchCursor* cursor, char** out_json);

/* Close early to cancel delivery. NULL is allowed. */
void tg_batch_free(TgBatchCursor* cursor);

TgStatus tg_graph_sssp(
    const TgGraph* graph,
    uint32_t source,
    float delta,
    TgEngine engine,
    struct ArrowArray* out_distances,
    struct ArrowSchema* out_distances_schema
);

TgStatus tg_graph_wcc(
    const TgGraph* graph,
    TgEngine engine,
    struct ArrowArray* out_components,
    struct ArrowSchema* out_components_schema
);

TgStatus tg_graph_scc(
    const TgGraph* graph,
    TgEngine engine,
    struct ArrowArray* out_components,
    struct ArrowSchema* out_components_schema
);

TgStatus tg_graph_toposort(
    const TgGraph* graph,
    TgEngine engine,
    struct ArrowArray* out_order,
    struct ArrowSchema* out_order_schema
);

TgStatus tg_graph_leiden(
    const TgGraph* graph,
    float resolution,
    TgEngine engine,
    struct ArrowArray* out_labels,
    struct ArrowSchema* out_labels_schema,
    size_t* out_num_communities,
    double* out_modularity
);

TgStatus tg_graph_louvain(
    const TgGraph* graph,
    float resolution,
    TgEngine engine,
    struct ArrowArray* out_labels,
    struct ArrowSchema* out_labels_schema,
    size_t* out_num_communities,
    double* out_modularity
);

TgStatus tg_graph_lpa(
    const TgGraph* graph,
    uint32_t max_iters,
    TgEngine engine,
    struct ArrowArray* out_labels,
    struct ArrowSchema* out_labels_schema,
    size_t* out_num_communities
);

TgStatus tg_graph_k_core(
    const TgGraph* graph,
    TgEngine engine,
    struct ArrowArray* out_cores,
    struct ArrowSchema* out_cores_schema
);

TgStatus tg_graph_triangles(
    const TgGraph* graph,
    TgEngine engine,
    uint64_t* out_total_triangles,
    struct ArrowArray* out_per_node_triangles,
    struct ArrowSchema* out_per_node_triangles_schema,
    struct ArrowArray* out_local_clustering,
    struct ArrowSchema* out_local_clustering_schema
);

/* 4. Topology queries, operators and vertex names */
TgStatus tg_graph_neighbors(
    const TgGraph* graph,
    size_t node_id,
    struct ArrowArray* out_indices,
    struct ArrowSchema* out_indices_schema,
    struct ArrowArray* out_weights,
    struct ArrowSchema* out_weights_schema
);

TgStatus tg_graph_degree_histogram(const TgGraph* graph, struct ArrowArray* out_histogram,
    struct ArrowSchema* out_histogram_schema);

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

/* Atomically delete unique nonzero edge identities from the visible version.
 * Pass a non-null Arrow struct<src:uint32,dst:uint32,edge_seq_id:int64>.
 * Supply one orientation per undirected edge. The schema stays with the caller.
 * The array is moved before column validation. Release it only if release
 * remains non-NULL on return. An error leaves all graph rows unchanged. */
TgStatus tg_graph_remove_edges_by_id(
    TgGraph* graph,
    struct ArrowArray* batch_array,
    const struct ArrowSchema* batch_schema
);

/* Install a new immutable IPC generation on a disk graph. Use a fresh prefix.
 * A completed file set belongs to the caller even if installation fails.
 * A non-NULL cancellation handle must remain live until this call returns. */
TgStatus tg_graph_compact_disk(
    TgGraph* graph,
    const char* ipc_path,
    const TgCancellation* cancellation
);

TgStatus tg_graph_compact(TgGraph* graph);

TgStatus tg_graph_pending_delta_edges(const TgGraph* graph, size_t* out_pending_edges);

/* NULL selects Boruvka. Explicit algorithm must be "boruvka" or "kruskal".
 * Release the plan with tg_string_free. Neither call changes the graph. */
TgStatus tg_graph_explain_mst_json(
    const TgGraph* graph,
    TgEngine engine,
    const char* algorithm,
    char** out_json
);

/* On success the caller owns an Arrow struct<src:uint32,dst:uint32,weight:float32>.
 * Release the two top-level objects exactly once, even for an empty forest.
 * Pass NULL to skip the report. Otherwise free the returned report with
 * tg_string_free, independently of both Arrow owners. On failure the report
 * is NULL and the caller's empty Arrow outputs are unchanged. */
TgStatus tg_graph_mst_run(
    const TgGraph* graph,
    TgEngine engine,
    const char* algorithm,
    struct ArrowArray* out_array,
    struct ArrowSchema* out_schema,
    char** out_execution_json
);

/* `out_found == false` means no path exists; the path buffer is then empty and the call succeeds. */
TgStatus tg_graph_astar(
    const TgGraph* graph,
    uint32_t source,
    uint32_t target,
    TgEngine engine,
    bool* out_found,
    float* out_distance,
    struct ArrowArray* out_path,
    struct ArrowSchema* out_path_schema
);

TgStatus tg_graph_articulation_points(
    const TgGraph* graph,
    TgEngine engine,
    struct ArrowArray* out_points,
    struct ArrowSchema* out_points_schema
);

TgStatus tg_graph_bridges(
    const TgGraph* graph,
    TgEngine engine,
    struct ArrowArray* out_src,
    struct ArrowSchema* out_src_schema,
    struct ArrowArray* out_dst,
    struct ArrowSchema* out_dst_schema
);

/* `k_samples == 0` runs exact Brandes instead of a K-pivot approximation. */
TgStatus tg_graph_harmonic_centrality(
    const TgGraph* graph,
    size_t k_samples,
    TgEngine engine,
    struct ArrowArray* out_scores,
    struct ArrowSchema* out_scores_schema
);

TgStatus tg_graph_clustering_coefficient(
    const TgGraph* graph,
    TgEngine engine,
    struct ArrowArray* out_coefficients,
    struct ArrowSchema* out_coefficients_schema
);

/* Negative-weight shortest paths, Top-K loopless simple paths, cycle extraction, Dinic max-flow/min-cut,
   K-Truss edge peeling, Welsh-Powell coloring, link prediction, Edmonds Blossom matching & Steiner tree. */
TgStatus tg_graph_bellman_ford(
    const TgGraph* graph,
    uint32_t source,
    TgEngine engine,
    bool* out_has_negative_cycle,
    struct ArrowArray* out_distances,
    struct ArrowSchema* out_distances_schema,
    struct ArrowArray* out_predecessors,
    struct ArrowSchema* out_predecessors_schema
);

TgStatus tg_graph_k_shortest_paths(
    const TgGraph* graph,
    uint32_t source,
    uint32_t target,
    size_t k,
    TgEngine engine,
    struct ArrowArray* out_distances,
    struct ArrowSchema* out_distances_schema,
    struct ArrowArray* out_path_offsets,
    struct ArrowSchema* out_path_offsets_schema,
    struct ArrowArray* out_path_nodes,
    struct ArrowSchema* out_path_nodes_schema
);

TgStatus tg_graph_find_cycle(
    const TgGraph* graph,
    bool has_source,
    uint32_t source,
    TgEngine engine,
    bool* out_has_cycle,
    struct ArrowArray* out_cycle,
    struct ArrowSchema* out_cycle_schema
);

TgStatus tg_graph_max_flow(
    const TgGraph* graph,
    uint32_t source,
    uint32_t sink,
    TgEngine engine,
    double* out_max_flow,
    struct ArrowArray* out_source_partition,
    struct ArrowSchema* out_source_partition_schema
);

TgStatus tg_graph_k_truss(
    const TgGraph* graph,
    TgEngine engine,
    uint32_t* out_max_truss,
    struct ArrowArray* out_src,
    struct ArrowSchema* out_src_schema,
    struct ArrowArray* out_dst,
    struct ArrowSchema* out_dst_schema,
    struct ArrowArray* out_trussness,
    struct ArrowSchema* out_trussness_schema
);

/* Welsh-Powell greedy proper vertex coloring (heuristic upper bound `num_colors >= chi(G)`). */
TgStatus tg_graph_greedy_coloring(
    const TgGraph* graph,
    TgEngine engine,
    uint32_t* out_num_colors,
    struct ArrowArray* out_colors,
    struct ArrowSchema* out_colors_schema
);

TgStatus tg_graph_link_prediction(
    const TgGraph* graph,
    const uint32_t* src_ids,
    const uint32_t* dst_ids,
    size_t num_pairs,
    TgLinkPredictionMetric metric,
    TgEngine engine,
    struct ArrowArray* out_scores,
    struct ArrowSchema* out_scores_schema
);

TgStatus tg_graph_max_weight_matching(
    const TgGraph* graph,
    bool max_cardinality,
    TgEngine engine,
    double* out_total_weight,
    struct ArrowArray* out_src,
    struct ArrowSchema* out_src_schema,
    struct ArrowArray* out_dst,
    struct ArrowSchema* out_dst_schema,
    struct ArrowArray* out_weights,
    struct ArrowSchema* out_weights_schema
);

/* Kou-Markowsky-Berman `2(1 - 1/|L|)`-approximation Steiner Tree (NP-hard on general graphs). */
TgStatus tg_graph_steiner_tree(
    const TgGraph* graph,
    const uint32_t* terminals,
    size_t terminals_len,
    TgEngine engine,
    struct ArrowArray* out_src,
    struct ArrowSchema* out_src_schema,
    struct ArrowArray* out_dst,
    struct ArrowSchema* out_dst_schema,
    struct ArrowArray* out_weights,
    struct ArrowSchema* out_weights_schema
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
    struct ArrowArray* out_x,
    struct ArrowSchema* out_x_schema,
    struct ArrowArray* out_y,
    struct ArrowSchema* out_y_schema
);

/* Programmable graph construction, edge mapping, synchronous message passing, and zero-edge ImplicitGraph. */
/* Both paths are optional UTF-8 strings. NULL or empty out_dir keeps the
 * graph resident. A non-empty out_dir creates a new GraphAr snapshot and
 * returns a disk-backed graph. Resumable work_dir requires out_dir.
 * The caller owns the strings. On failure *out_graph is NULL. */
TgStatus tg_build_edges_json(
    const char* nodes_json,
    const char* spec_json,
    TgEngine engine,
    const char* out_dir,
    const char* work_dir,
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
    struct ArrowArray* out_states,
    struct ArrowSchema* out_states_schema,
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
    struct ArrowArray* out_scores,
    struct ArrowSchema* out_schema
);

TgStatus tg_implicit_graph_hits(
    const TgImplicitGraph* implicit_graph,
    uint32_t max_iters,
    float tol,
    struct ArrowArray* out_hubs,
    struct ArrowSchema* out_hubs_schema,
    struct ArrowArray* out_authorities,
    struct ArrowSchema* out_authorities_schema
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

/* Zero timeout keeps preflight offline. Free JSON with tg_string_free. */
TgStatus tg_preflight_pg_json(
    const char* dsn,
    const char* query,
    const TgPgEdgeOptions* opts,
    uint32_t explain_timeout_ms,
    char** out_json
);

/* Optional target: mst, bfs_batches, wcc_batches or pagerank_batches.
 * Only mst accepts an algorithm. NULL or empty omits the option. */
TgStatus tg_preflight_pg_for_json(
    const char* dsn,
    const char* query,
    const TgPgEdgeOptions* opts,
    uint32_t explain_timeout_ms,
    const char* target_op,
    const char* algorithm,
    char** out_json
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

/* Both subgraph calls accept an optional JSON "engine" string. An explicit
 * backend must support the requested input layout. Unknown fields are errors.
 * Provide at least one output. Free results via tg_string_free and tg_graph_free. */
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
    struct ArrowArray* out_nodes,
    struct ArrowSchema* out_nodes_schema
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
    struct ArrowArray* out_hops,
    struct ArrowSchema* out_hops_schema
);

TgStatus tg_graph_pagerank_roaring(
    const TgGraph* graph,
    float alpha,
    uint32_t max_iters,
    float tol_l1,
    const uint8_t* roaring_bytes,
    size_t bytes_len,
    struct ArrowArray* out_scores,
    struct ArrowSchema* out_schema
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
    struct ArrowArray* out_scores,
    struct ArrowSchema* out_schema
);

TgStatus tg_graph_leiden_roaring(
    const TgGraph* graph,
    float resolution,
    const uint8_t* roaring_bytes,
    size_t bytes_len,
    struct ArrowArray* out_labels,
    struct ArrowSchema* out_labels_schema,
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
    struct ArrowArray* out_ids,
    struct ArrowSchema* out_ids_schema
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
    struct ArrowArray* out_ids,
    struct ArrowSchema* out_ids_schema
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

/* Fixed-membership Bernoulli SBM. method must be "analytic_mle".
 * Supply one non-null uint32 ("I") per internal node, offset=0, null_count=0.
 * On a call with all required pointers present, labels is consumed and released
 * before return, including on error. labels_schema is borrowed. All output slots
 * must be distinct and empty. On error no output ownership is transferred.
 * group_sizes: uint64[group_count]. pairs: struct ordered by right, then left
 * (left <= right). Children are left, right (uint32), possible_dyads,
 * observed_edges (uint64), probability (nullable float64, null = no dyads).
 * Release each top-level array and schema independently. The optional execution
 * string contains the plan and timings only. Free it using tg_string_free. */
TgStatus tg_graph_sbm_fit(
    const TgGraph* graph,
    struct ArrowArray* labels,
    const struct ArrowSchema* labels_schema,
    uint32_t group_count,
    const char* method,
    TgEngine engine,
    struct ArrowArray* out_group_sizes,
    struct ArrowSchema* out_group_sizes_schema,
    struct ArrowArray* out_pairs,
    struct ArrowSchema* out_pairs_schema,
    uint64_t* out_possible_dyads,
    uint64_t* out_observed_edges,
    char** out_execution_json
);

/* Exponential Random Graph Model (ERGM) parameter inference (`exact_mple`, Raftery `sampled_mple`,
   or parallel multi-chain `mcmc_mle`) and Tie-No-Tie (`TNT`) network simulation.
   Fit requests require "method" ("mple" or "mcmc_mle"). "neg_sample_ratio" defaults
   to 0 (full MPLE). A positive ratio permits sampling, including for MCMC initialization.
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

#ifdef __cplusplus
}
#endif

#endif /* TIDEGRAPH_H */
