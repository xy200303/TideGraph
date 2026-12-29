// C++20 RAII wrapper around the TideGraph C ABI (tidegraph.h).
// Owns native handles, converts status codes to tidegraph::Error and exposes CSR arrays as std::span.
// All computation happens in the Rust library; nothing here duplicates it.

#ifndef TIDEGRAPH_HPP
#define TIDEGRAPH_HPP

#include <cstdint>
#include <optional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <tidegraph.h>
#include <tidegraph/error.hpp>
#include <tidegraph/arrow_batch.hpp>
#include <tidegraph/arrow_options.hpp>
#include <tidegraph/remote.hpp>
#include <tidegraph/batches.hpp>
#include <tidegraph/sbm.hpp>

namespace tidegraph {

inline void set_engine(TgEngine engine) {
    check_status(tg_set_engine(engine));
}

inline void set_engine_name(const std::string& engine_name) {
    check_status(tg_set_engine_name(engine_name.c_str()));
}

[[nodiscard]] inline std::string current_engine_name() {
    char* raw = nullptr;
    check_status(tg_current_engine_name(&raw));
    std::string out = raw != nullptr ? std::string{raw} : std::string{};
    tg_string_free(raw);
    return out;
}

[[nodiscard]] inline std::string list_backends_json() {
    char* raw = nullptr;
    check_status(tg_list_backends_json(&raw));
    std::string out = raw != nullptr ? std::string{raw} : std::string{};
    tg_string_free(raw);
    return out;
}

inline void connect_cluster(
    const std::vector<std::string>& peers,
    const std::string& cluster_name = "distributed"
) {
    std::vector<const char*> ptrs;
    ptrs.reserve(peers.size());
    for (const auto& p : peers) {
        ptrs.push_back(p.c_str());
    }
    check_status(tg_connect_cluster(
        ptrs.empty() ? nullptr : ptrs.data(),
        ptrs.size(),
        cluster_name.empty() ? nullptr : cluster_name.c_str()
    ));
}

inline void reset_engine() noexcept {
    tg_reset_engine();
}

/// Version of the linked native library, as reported by the C ABI.
[[nodiscard]] inline std::string_view version() noexcept {
    const char* raw = tg_version_string();
    return raw != nullptr ? std::string_view{raw} : std::string_view{};
}

struct TriangleStats {
    uint64_t total_triangles{0};
    std::vector<uint64_t> per_node_triangles;
    std::vector<float> local_clustering;
};

struct CsvEdgeOpts {
    bool has_header{true};
    char delimiter{','};
    bool directed{false};
    std::string src_col{};
    std::string dst_col{};
    std::string weight_col{};
    std::string nodes_csv_path{};
    std::string node_col{};
    bool nodes_has_header{true};
    size_t chunk_nodes{250000};
    std::string cache_dir{};
    std::string timestamp_col{};
    std::string mode{"auto"};
};

struct FeatureLoadOpts {
    std::string mode{"auto"};
    std::optional<size_t> host_limit_bytes{};
    bool has_header{true};
    char delimiter{','};
    char item_sep{'|'};
    bool weighted_idf{true};
    std::string node_col{};
    std::string features_col{};
    size_t tile_nodes{250000};
    std::string cache_dir{};
};

struct PgEdgeOpts {
    bool directed{true};
    bool direct_node_ids{false};
    size_t num_nodes_hint{0};
    std::string nodes_query{};
    size_t chunk_nodes{65536};
    std::string cache_dir{};
    std::string mode{"auto"};
    std::optional<size_t> host_limit_bytes{};
    std::optional<size_t> scratch_limit_bytes{};
};

struct AStarResult {
    bool found{false};
    float distance{0.0f};
    std::vector<uint32_t> path;
};

struct BellmanFordResult {
    bool has_negative_cycle{false};
    std::vector<float> distances;
    std::vector<uint32_t> predecessors;
};

struct ShortestPath {
    float distance{0.0f};
    std::vector<uint32_t> nodes;
};

struct MaxFlowResult {
    double max_flow{0.0};
    std::vector<uint8_t> source_partition;
};

struct TrussEdge {
    uint32_t src{0};
    uint32_t dst{0};
    uint32_t trussness{2};
};

struct KTrussResult {
    uint32_t max_truss{0};
    std::vector<TrussEdge> edges;
};

struct ColoringResult {
    uint32_t num_colors{0};
    std::vector<uint32_t> colors;
};

struct MatchingResult {
    double total_weight{0.0};
    std::vector<std::tuple<uint32_t, uint32_t, float>> pairs;
};

/// One Arrow C Data Interface export of the CSR arrays.
///
/// The buffers stay owned by the graph, so the exported arrays are valid while the graph handle
/// lives. Move-only: the release callbacks run exactly once, when the value is destroyed.
struct ArrowCsr {
    ArrowArray indptr{};
    ArrowSchema indptr_schema{};
    ArrowArray indices{};
    ArrowSchema indices_schema{};
    ArrowArray weights{};
    ArrowSchema weights_schema{};

    ArrowCsr() = default;
    ArrowCsr(const ArrowCsr&) = delete;
    ArrowCsr& operator=(const ArrowCsr&) = delete;

    ArrowCsr(ArrowCsr&& other) noexcept
        : indptr(other.indptr),
          indptr_schema(other.indptr_schema),
          indices(other.indices),
          indices_schema(other.indices_schema),
          weights(other.weights),
          weights_schema(other.weights_schema) {
        other.forget();
    }

    ArrowCsr& operator=(ArrowCsr&& other) noexcept {
        if (this != &other) {
            release_all();
            indptr = other.indptr;
            indptr_schema = other.indptr_schema;
            indices = other.indices;
            indices_schema = other.indices_schema;
            weights = other.weights;
            weights_schema = other.weights_schema;
            other.forget();
        }
        return *this;
    }

    ~ArrowCsr() { release_all(); }

    void release_all() noexcept {
        release_array(indptr);
        release_schema(indptr_schema);
        release_array(indices);
        release_schema(indices_schema);
        release_array(weights);
        release_schema(weights_schema);
    }

private:
    void forget() noexcept {
        indptr.release = nullptr;
        indptr_schema.release = nullptr;
        indices.release = nullptr;
        indices_schema.release = nullptr;
        weights.release = nullptr;
        weights_schema.release = nullptr;
    }

    static void release_array(ArrowArray& array) noexcept {
        if (array.release != nullptr) {
            array.release(&array);
            array.release = nullptr;
        }
    }

    static void release_schema(ArrowSchema& schema) noexcept {
        if (schema.release != nullptr) {
            schema.release(&schema);
            schema.release = nullptr;
        }
    }
};

struct PropagateResult {
    std::vector<float> states;
    size_t channels{1};
    uint32_t iterations{0};
    float residual_l1{0.0f};
};

class Graph {
public:
    explicit Graph(TgGraph* raw) : ptr_(raw) { refresh_stats(); }
    ~Graph() { tg_graph_free(ptr_); }

    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;

    Graph(Graph&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          num_nodes_(other.num_nodes_),
          num_edges_(other.num_edges_),
          directed_(other.directed_),
          density_(other.density_) {}

    Graph& operator=(Graph&& other) noexcept {
        if (this != &other) {
            tg_graph_free(ptr_);
            ptr_ = std::exchange(other.ptr_, nullptr);
            num_nodes_ = other.num_nodes_;
            num_edges_ = other.num_edges_;
            directed_ = other.directed_;
            density_ = other.density_;
        }
        return *this;
    }

    // Routine O(1) Topology Properties (safe on both InMemory and <1MB DiskScanned graphs)
    [[nodiscard]] size_t num_nodes() const noexcept { return num_nodes_; }
    [[nodiscard]] size_t num_edges() const noexcept { return num_edges_; }
    [[nodiscard]] size_t logical_num_edges() const {
        size_t count = 0;
        check_status(tg_graph_edge_counts(ptr_, nullptr, &count, nullptr));
        return count;
    }
    [[nodiscard]] size_t num_self_loops() const {
        size_t count = 0;
        check_status(tg_graph_edge_counts(ptr_, nullptr, nullptr, &count));
        return count;
    }
    [[nodiscard]] bool is_empty() const noexcept { return num_nodes_ == 0 || num_edges_ == 0; }
    [[nodiscard]] bool is_directed() const noexcept { return directed_; }
    [[nodiscard]] bool is_disk_scanned() const {
        bool out = false;
        check_status(tg_graph_is_disk_scanned(ptr_, &out));
        return out;
    }
    [[nodiscard]] double density() const noexcept { return density_; }
    [[nodiscard]] double average_degree() const noexcept {
        return num_nodes_ == 0 ? 0.0 : static_cast<double>(num_edges_) / static_cast<double>(num_nodes_);
    }
    [[nodiscard]] const TgGraph* raw() const noexcept { return ptr_; }

    [[nodiscard]] uint32_t degree(size_t node_id) const {
        uint32_t d = 0;
        check_status(tg_graph_degree(ptr_, node_id, &d));
        return d;
    }

    [[nodiscard]] bool has_edge(size_t src, size_t dst) const {
        bool exists = false;
        check_status(tg_graph_has_edge(ptr_, src, dst, &exists, nullptr));
        return exists;
    }

    [[nodiscard]] std::optional<float> edge_weight(size_t src, size_t dst) const {
        bool exists = false;
        float w = 0.0f;
        check_status(tg_graph_has_edge(ptr_, src, dst, &exists, &w));
        if (!exists) return std::nullopt;
        return w;
    }

    [[nodiscard]] Graph subgraph(std::span<const uint32_t> seeds, size_t hops = 1) const {
        TgGraph* sub = nullptr;
        check_status(tg_graph_subgraph(ptr_, seeds.data(), seeds.size(), hops, &sub));
        return Graph(sub);
    }

    // Zero-Copy In-Memory CSR Views
    [[nodiscard]] std::span<const int64_t> as_indptr() const {
        size_t n = 0, e = 0;
        const int64_t* ip = nullptr;
        const uint32_t* id = nullptr;
        const float* wt = nullptr;
        check_status(tg_graph_as_raw_csr(ptr_, &n, &e, &ip, &id, &wt));
        return {ip, n + 1};
    }

    [[nodiscard]] std::span<const uint32_t> as_indices() const {
        size_t n = 0, e = 0;
        const int64_t* ip = nullptr;
        const uint32_t* id = nullptr;
        const float* wt = nullptr;
        check_status(tg_graph_as_raw_csr(ptr_, &n, &e, &ip, &id, &wt));
        return {id, e};
    }

    [[nodiscard]] std::span<const float> as_weights() const {
        size_t n = 0, e = 0;
        const int64_t* ip = nullptr;
        const uint32_t* id = nullptr;
        const float* wt = nullptr;
        check_status(tg_graph_as_raw_csr(ptr_, &n, &e, &ip, &id, &wt));
        return {wt, e};
    }

    // Export
    void export_graphar(const std::string& root_dir, size_t chunk_nodes = 250000) const {
        check_status(tg_export_graphar(ptr_, root_dir.c_str(), chunk_nodes));
    }

    void export_ipc(const std::string& ipc_path) const {
        check_status(tg_export_ipc(ptr_, ipc_path.c_str()));
    }

    void export_csv(const std::string& csv_path, size_t max_edges = 1000) const {
        check_status(tg_export_csv(ptr_, csv_path.c_str(), max_edges));
    }

    void export_html(
        const std::string& html_path,
        size_t max_nodes = 100000,
        size_t max_edges = 500000,
        std::span<const uint32_t> communities = {},
        std::span<const float> node_scores = {},
        std::span<const float> coords_x = {},
        std::span<const float> coords_y = {}
    ) const {
        if ((!communities.empty() && communities.size() != num_nodes_)
            || (!node_scores.empty() && node_scores.size() != num_nodes_)
            || (coords_x.empty() != coords_y.empty())
            || (!coords_x.empty() && (coords_x.size() != num_nodes_ || coords_y.size() != num_nodes_))) {
            throw Error(TG_STATUS_INVALID_ARGUMENT, "export_html optional spans must have length num_nodes()");
        }
        const float* cx = coords_x.empty() ? nullptr : coords_x.data();
        const float* cy = coords_y.empty() ? nullptr : coords_y.data();
        const uint32_t* cm = communities.empty() ? nullptr : communities.data();
        const float* sc = node_scores.empty() ? nullptr : node_scores.data();
        check_status(tg_export_html(
            ptr_, html_path.c_str(), max_nodes, max_edges, cx, cy, cm, sc, num_nodes_
        ));
    }

    [[nodiscard]] std::pair<std::vector<float>, std::vector<float>> layout_forceatlas2(
        uint32_t iterations = 120,
        std::span<const uint32_t> communities = {}
    ) const {
        detail::NumericColumn<float> x_buf{}, y_buf{};
        const uint32_t* cm = communities.empty() ? nullptr : communities.data();
        check_status(tg_graph_layout_forceatlas2(
            ptr_, iterations, cm, communities.size(), &x_buf.array, &x_buf.schema, &y_buf.array, &y_buf.schema
        ));
        return {x_buf.copy(), y_buf.copy()};
    }

    // Centrality & Graph Mining Suite
    [[nodiscard]] std::vector<float> degree_centrality(
        bool weighted = false,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        detail::NumericColumn<float> buf{};
        check_status(tg_graph_degree_centrality(ptr_, weighted, engine, &buf.array, &buf.schema));
        return buf.copy();
    }

    [[nodiscard]] std::vector<float> eigenvector_centrality(
        uint32_t max_iters = 100,
        float tol = 1e-6f,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        detail::NumericColumn<float> scores;
        check_status(tg_graph_eigenvector_centrality(ptr_, max_iters, tol, engine, &scores.array, &scores.schema));
        return scores.copy();
    }

    [[nodiscard]] std::vector<float> katz_centrality(
        float alpha = 0.1f,
        float beta = 1.0f,
        uint32_t max_iters = 100,
        float tol = 1e-6f,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        detail::NumericColumn<float> scores;
        check_status(tg_graph_katz_centrality(ptr_, alpha, beta, max_iters, tol, engine, &scores.array, &scores.schema));
        return scores.copy();
    }

    [[nodiscard]] std::vector<float> pagerank(
        float alpha = 0.85f,
        uint32_t max_iters = 50,
        float tol_l1 = 1e-6f,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        detail::NumericColumn<float> scores;
        check_status(tg_graph_pagerank(ptr_, alpha, max_iters, tol_l1, engine, &scores.array, &scores.schema));
        return scores.copy();
    }

    [[nodiscard]] std::vector<float> ppr(
        std::span<const uint32_t> seeds,
        float alpha = 0.85f,
        uint32_t max_iters = 50,
        float tol_l1 = 1e-6f,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        detail::NumericColumn<float> scores;
        check_status(tg_graph_ppr(ptr_, seeds.data(), seeds.size(), alpha, max_iters, tol_l1, engine, &scores.array, &scores.schema));
        return scores.copy();
    }

    [[nodiscard]] std::pair<std::vector<float>, std::vector<float>> hits(
        uint32_t max_iters = 100,
        float tol = 1e-6f,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        detail::NumericColumn<float> h, a;
        check_status(tg_graph_hits(ptr_, max_iters, tol, engine, &h.array, &h.schema, &a.array, &a.schema));
        return {h.copy(), a.copy()};
    }

    [[nodiscard]] std::vector<float> betweenness_centrality(
        size_t k_samples = 0,
        bool normalized = true,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        detail::NumericColumn<float> buf{};
        check_status(tg_graph_betweenness_centrality(ptr_, k_samples, normalized, engine, &buf.array, &buf.schema));
        return buf.copy();
    }

    [[nodiscard]] std::vector<float> closeness_centrality(
        size_t k_samples = 0,
        bool harmonic = false,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        detail::NumericColumn<float> buf{};
        check_status(tg_graph_closeness_centrality(ptr_, k_samples, harmonic, engine, &buf.array, &buf.schema));
        return buf.copy();
    }

    [[nodiscard]] std::string explain_bfs_batches_json(
        uint32_t source, const BatchOptions& options = {}
    ) const {
        return detail::explain_bfs_batches_json(ptr_, source, options);
    }

    /// The span is valid only inside visit. Throw to stop delivery.
    template<class Visit>
    [[nodiscard]] std::string bfs_batches(
        uint32_t source, Visit&& visit, const BatchOptions& options = {}
    ) const {
        return detail::deliver<uint32_t>(std::forward<Visit>(visit), options,
            [&](const TgBatchOptions* opts, TgBatchCursor** out) {
                return tg_graph_bfs_open(ptr_, source, options.engine, opts, out);
            });
    }

    [[nodiscard]] std::string explain_wcc_batches_json(
        const BatchOptions& options = {}
    ) const {
        return detail::explain_wcc_batches_json(ptr_, options);
    }

    /// The span is valid only inside visit. Throw to stop delivery.
    template<class Visit>
    [[nodiscard]] std::string wcc_batches(
        Visit&& visit, const BatchOptions& options = {}
    ) const {
        return detail::deliver<uint32_t>(std::forward<Visit>(visit), options,
            [&](const TgBatchOptions* opts, TgBatchCursor** out) {
                return tg_graph_wcc_open(ptr_, options.engine, opts, out);
            });
    }

    [[nodiscard]] std::string explain_pagerank_batches_json(
        const PageRankParams& params = {}, const BatchOptions& options = {}
    ) const {
        return detail::explain_pagerank_batches_json(ptr_, params, options);
    }

    /// Scores are valid only inside visit. Inspect work.converged in the returned report.
    template<class Visit>
    [[nodiscard]] std::string pagerank_batches(
        Visit&& visit, const PageRankParams& params = {}, const BatchOptions& options = {}
    ) const {
        return detail::deliver<float>(std::forward<Visit>(visit), options,
            [&](const TgBatchOptions* opts, TgBatchCursor** out) {
                return tg_graph_pagerank_open(ptr_, params.alpha, params.max_iters, params.tol_l1,
                                              options.engine, opts, out);
            });
    }

    [[nodiscard]] std::vector<uint32_t> bfs(
        uint32_t source,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        detail::NumericColumn<uint32_t> buf{};
        check_status(tg_graph_bfs(ptr_, source, engine, &buf.array, &buf.schema));
        return buf.copy();
    }

    [[nodiscard]] std::vector<float> sssp(
        uint32_t source,
        float delta = 0.5f,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        detail::NumericColumn<float> buf{};
        check_status(tg_graph_sssp(ptr_, source, delta, engine, &buf.array, &buf.schema));
        return buf.copy();
    }

    [[nodiscard]] std::vector<uint32_t> wcc(TgEngine engine = TG_ENGINE_DEFAULT) const {
        detail::NumericColumn<uint32_t> buf{};
        check_status(tg_graph_wcc(ptr_, engine, &buf.array, &buf.schema));
        return buf.copy();
    }

    [[nodiscard]] std::vector<uint32_t> scc(TgEngine engine = TG_ENGINE_DEFAULT) const {
        detail::NumericColumn<uint32_t> buf{};
        check_status(tg_graph_scc(ptr_, engine, &buf.array, &buf.schema));
        return buf.copy();
    }

    [[nodiscard]] std::vector<uint32_t> toposort(TgEngine engine = TG_ENGINE_DEFAULT) const {
        detail::NumericColumn<uint32_t> buf{};
        check_status(tg_graph_toposort(ptr_, engine, &buf.array, &buf.schema));
        return buf.copy();
    }

    [[nodiscard]] std::pair<std::vector<uint32_t>, double> leiden(
        float resolution = 1.0f,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        detail::NumericColumn<uint32_t> buf{};
        size_t num_comm = 0;
        double q = 0.0;
        check_status(tg_graph_leiden(ptr_, resolution, engine, &buf.array, &buf.schema, &num_comm, &q));
        return {buf.copy(), q};
    }

    [[nodiscard]] std::vector<uint32_t> lpa(
        uint32_t max_iters = 30,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        detail::NumericColumn<uint32_t> buf{};
        size_t num_comm = 0;
        check_status(tg_graph_lpa(ptr_, max_iters, engine, &buf.array, &buf.schema, &num_comm));
        return buf.copy();
    }

    [[nodiscard]] std::vector<uint32_t> k_core(TgEngine engine = TG_ENGINE_DEFAULT) const {
        detail::NumericColumn<uint32_t> buf{};
        check_status(tg_graph_k_core(ptr_, engine, &buf.array, &buf.schema));
        return buf.copy();
    }

    [[nodiscard]] TriangleStats triangles(TgEngine engine = TG_ENGINE_DEFAULT) const {
        uint64_t total = 0;
        detail::NumericColumn<uint64_t> u64_buf{};
        detail::NumericColumn<float> f32_buf{};
        check_status(tg_graph_triangles(ptr_, engine, &total, &u64_buf.array, &u64_buf.schema, &f32_buf.array, &f32_buf.schema));
        auto per_node = u64_buf.copy();
        return TriangleStats{total, std::move(per_node), f32_buf.copy()};
    }

    [[nodiscard]] std::pair<std::vector<uint32_t>, double> louvain(
        float resolution = 1.0f,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        detail::NumericColumn<uint32_t> labels{};
        size_t num_communities = 0;
        double modularity = 0.0;
        check_status(
            tg_graph_louvain(ptr_, resolution, engine, &labels.array, &labels.schema, &num_communities, &modularity));
        return {labels.copy(), modularity};
    }

    // Structural queries and transforms
    [[nodiscard]] std::pair<std::vector<uint32_t>, std::vector<float>> neighbors(
        size_t node_id
    ) const {
        detail::NumericColumn<uint32_t> indices{};
        detail::NumericColumn<float> weights{};
        check_status(tg_graph_neighbors(ptr_, node_id, &indices.array, &indices.schema, &weights.array, &weights.schema));
        return {indices.copy(), weights.copy()};
    }

    [[nodiscard]] std::vector<uint64_t> degree_histogram() const {
        detail::NumericColumn<uint64_t> buf{};
        check_status(tg_graph_degree_histogram(ptr_, &buf.array, &buf.schema));
        auto out = buf.copy();
        return out;
    }

    [[nodiscard]] Graph transpose() const {
        TgGraph* out = nullptr;
        check_status(tg_graph_transpose(ptr_, &out));
        return Graph(out);
    }

    [[nodiscard]] Graph induced_subgraph(std::span<const uint32_t> nodes) const {
        TgGraph* out = nullptr;
        check_status(tg_graph_induced_subgraph(ptr_, nodes.data(), nodes.size(), &out));
        return Graph(out);
    }

    [[nodiscard]] Graph filter_nodes_roaring(std::span<const uint8_t> roaring_bytes) const {
        TgGraph* out = nullptr;
        check_status(tg_graph_filter_nodes_roaring(
            ptr_, roaring_bytes.data(), roaring_bytes.size(), &out
        ));
        return Graph(out);
    }

    [[nodiscard]] Graph subgraph_roaring(
        std::span<const uint32_t> seeds,
        size_t hops,
        std::span<const uint8_t> roaring_bytes
    ) const {
        TgGraph* out = nullptr;
        check_status(tg_graph_subgraph_roaring(
            ptr_, seeds.data(), seeds.size(), hops, roaring_bytes.data(), roaring_bytes.size(), &out
        ));
        return Graph(out);
    }

    [[nodiscard]] std::vector<uint32_t> bfs_roaring(
        uint32_t source,
        std::span<const uint8_t> roaring_bytes
    ) const {
        detail::NumericColumn<uint32_t> buf{};
        check_status(tg_graph_bfs_roaring(
            ptr_, source, roaring_bytes.data(), roaring_bytes.size(), &buf.array, &buf.schema
        ));
        return buf.copy();
    }

    [[nodiscard]] std::vector<float> pagerank_roaring(
        std::span<const uint8_t> roaring_bytes,
        float alpha = 0.85f,
        uint32_t max_iters = 50,
        float tol_l1 = 1e-6f
    ) const {
        detail::NumericColumn<float> scores;
        check_status(tg_graph_pagerank_roaring(
            ptr_, alpha, max_iters, tol_l1, roaring_bytes.data(), roaring_bytes.size(), &scores.array, &scores.schema
        ));
        return scores.copy();
    }

    [[nodiscard]] std::vector<float> ppr_roaring(
        std::span<const uint32_t> seeds,
        std::span<const uint8_t> roaring_bytes,
        float alpha = 0.85f,
        uint32_t max_iters = 50,
        float tol_l1 = 1e-6f
    ) const {
        detail::NumericColumn<float> scores;
        check_status(tg_graph_ppr_roaring(
            ptr_, seeds.data(), seeds.size(), alpha, max_iters, tol_l1,
            roaring_bytes.data(), roaring_bytes.size(), &scores.array, &scores.schema
        ));
        return scores.copy();
    }

    [[nodiscard]] std::pair<std::vector<uint32_t>, double> leiden_roaring(
        std::span<const uint8_t> roaring_bytes,
        float resolution = 1.0f
    ) const {
        detail::NumericColumn<uint32_t> buf{};
        size_t num_comm = 0;
        double q = 0.0;
        check_status(tg_graph_leiden_roaring(
            ptr_, resolution, roaring_bytes.data(), roaring_bytes.size(), &buf.array, &buf.schema, &num_comm, &q
        ));
        return {buf.copy(), q};
    }

    [[nodiscard]] Graph filter_edges(float min_weight) const {
        TgGraph* out = nullptr;
        check_status(tg_graph_filter_edges(ptr_, min_weight, &out));
        return Graph(out);
    }

    [[nodiscard]] Graph filter_time_window(int64_t min_ts_ms, int64_t max_ts_ms) const {
        TgGraph* out = nullptr;
        check_status(tg_graph_filter_time_window(ptr_, min_ts_ms, max_ts_ms, &out));
        return Graph(out);
    }

    void add_edges(
        std::span<const uint32_t> src_ids,
        std::span<const uint32_t> dst_ids,
        std::span<const float> weights = {}
    ) {
        if (src_ids.size() != dst_ids.size() || (!weights.empty() && weights.size() != src_ids.size())) {
            throw Error(TG_STATUS_INVALID_ARGUMENT, "add_edges span lengths must match");
        }
        const float* wt_ptr = weights.empty() ? nullptr : weights.data();
        check_status(tg_graph_add_edges(ptr_, src_ids.data(), dst_ids.data(), wt_ptr, src_ids.size()));
        refresh_stats();
    }

    void add_temporal_edges(
        std::span<const uint32_t> src_ids,
        std::span<const uint32_t> dst_ids,
        std::span<const int64_t> timestamps_ms,
        std::span<const float> weights = {}
    ) {
        if (src_ids.size() != dst_ids.size() || src_ids.size() != timestamps_ms.size()
            || (!weights.empty() && weights.size() != src_ids.size())) {
            throw Error(TG_STATUS_INVALID_ARGUMENT, "add_temporal_edges span lengths must match");
        }
        const float* wt_ptr = weights.empty() ? nullptr : weights.data();
        check_status(tg_graph_add_temporal_edges(
            ptr_, src_ids.data(), dst_ids.data(), wt_ptr, timestamps_ms.data(), src_ids.size()
        ));
        refresh_stats();
    }

    void remove_edges(
        std::span<const uint32_t> src_ids,
        std::span<const uint32_t> dst_ids
    ) {
        if (src_ids.size() != dst_ids.size()) {
            throw Error(TG_STATUS_INVALID_ARGUMENT, "remove_edges span lengths must match");
        }
        check_status(tg_graph_remove_edges(ptr_, src_ids.data(), dst_ids.data(), src_ids.size()));
        refresh_stats();
    }

    void add_typed_edges(
        std::span<const uint32_t> src_ids,
        std::span<const uint32_t> dst_ids,
        std::span<const float> weights = {},
        std::span<const uint16_t> edge_types = {},
        std::span<const int64_t> edge_seq_ids = {}
    ) {
        if (src_ids.size() != dst_ids.size()
            || (!weights.empty() && weights.size() != src_ids.size())
            || (!edge_types.empty() && edge_types.size() != src_ids.size())
            || (!edge_seq_ids.empty() && edge_seq_ids.size() != src_ids.size())) {
            throw Error(TG_STATUS_INVALID_ARGUMENT, "add_typed_edges span lengths must match");
        }
        check_status(tg_graph_add_typed_edges(
            ptr_,
            src_ids.empty() ? nullptr : src_ids.data(),
            dst_ids.empty() ? nullptr : dst_ids.data(),
            weights.empty() ? nullptr : weights.data(),
            edge_types.empty() ? nullptr : edge_types.data(),
            edge_seq_ids.empty() ? nullptr : edge_seq_ids.data(),
            src_ids.size()
        ));
        refresh_stats();
    }

    void set_node_types(
        std::span<const uint32_t> node_ids,
        std::span<const uint16_t> node_types
    ) {
        if (node_ids.size() != node_types.size()) {
            throw Error(TG_STATUS_INVALID_ARGUMENT, "set_node_types span lengths must match");
        }
        check_status(tg_graph_set_node_types(
            ptr_,
            node_ids.empty() ? nullptr : node_ids.data(),
            node_types.empty() ? nullptr : node_types.data(),
            node_ids.size()
        ));
    }

    /// Rank an anchor neighborhood. JSON options accept an optional engine.
    [[nodiscard]] std::pair<std::string, Graph> context_subgraph_json(const std::string& opts_json) const {
        char* raw_json = nullptr;
        TgGraph* out_sub = nullptr;
        check_status(tg_graph_context_subgraph_json(ptr_, opts_json.c_str(), &raw_json, &out_sub));
        std::string res_json = raw_json ? std::string(raw_json) : std::string{};
        tg_string_free(raw_json);
        return {std::move(res_json), Graph(out_sub)};
    }

    /// Follow temporal paths. JSON options accept an optional engine.
    [[nodiscard]] std::pair<std::string, Graph> causal_subgraph_json(const std::string& opts_json) const {
        char* raw_json = nullptr;
        TgGraph* out_sub = nullptr;
        check_status(tg_graph_causal_subgraph_json(ptr_, opts_json.c_str(), &raw_json, &out_sub));
        std::string res_json = raw_json ? std::string(raw_json) : std::string{};
        tg_string_free(raw_json);
        return {std::move(res_json), Graph(out_sub)};
    }

    void compact() {
        check_status(tg_graph_compact(ptr_));
        refresh_stats();
    }

    // The schema is borrowed. Release the array only if ownership was not moved.
    void remove_edges_by_id(ArrowArray* batch, const ArrowSchema* schema) {
        check_status(tg_graph_remove_edges_by_id(ptr_, batch, schema));
        refresh_stats();
    }

    void compact_disk(const std::string& ipc_path, const TgCancellation* cancel = nullptr) {
        check_status(tg_graph_compact_disk(ptr_, ipc_path.c_str(), cancel));
        refresh_stats();
    }

    void compact_to_ipc(const std::string& ipc_path) const {
        check_status(tg_graph_compact_to_ipc(ptr_, ipc_path.c_str()));
    }

    size_t export_pg(const std::string& dsn, const std::string& table) const {
        size_t rows = 0;
        check_status(tg_export_pg(ptr_, dsn.c_str(), table.c_str(), &rows));
        return rows;
    }

    size_t export_node_scores_pg(
        const std::string& dsn,
        const std::string& table,
        std::span<const float> scores
    ) const {
        size_t rows = 0;
        check_status(tg_export_node_scores_pg(
            ptr_, dsn.c_str(), table.c_str(),
            scores.empty() ? nullptr : scores.data(), scores.size(), &rows
        ));
        return rows;
    }

    size_t export_node_labels_pg(
        const std::string& dsn,
        const std::string& table,
        std::span<const uint32_t> labels
    ) const {
        size_t rows = 0;
        check_status(tg_export_node_labels_pg(
            ptr_, dsn.c_str(), table.c_str(),
            labels.empty() ? nullptr : labels.data(), labels.size(), &rows
        ));
        return rows;
    }

    [[nodiscard]] size_t pending_delta_edges() const {
        size_t out = 0;
        check_status(tg_graph_pending_delta_edges(ptr_, &out));
        return out;
    }

    [[nodiscard]] std::vector<std::string> node_names() const {
        char** names = nullptr;
        size_t count = 0;
        check_status(tg_graph_node_names(ptr_, &names, &count));
        std::vector<std::string> out;
        try {
            out.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                out.emplace_back(names[i] != nullptr ? names[i] : "");
            }
        } catch (...) {
            tg_node_names_free(names, count);
            throw;
        }
        tg_node_names_free(names, count);
        return out;
    }

    // Structural operators
    [[nodiscard]] std::string explain_mst_json(
        TgEngine engine = TG_ENGINE_DEFAULT, const char* algorithm = nullptr
    ) const {
        char* raw = nullptr;
        check_status(tg_graph_explain_mst_json(ptr_, engine, algorithm, &raw));
        const std::unique_ptr<char, decltype(&tg_string_free)> owner(raw, &tg_string_free);
        return std::string(raw);
    }

    [[nodiscard]] std::vector<std::tuple<uint32_t, uint32_t, float>> mst(
        TgEngine engine = TG_ENGINE_DEFAULT, const char* algorithm = nullptr,
        std::string* execution_json = nullptr
    ) const {
        detail::ArrowBatch batch;
        char* raw = nullptr;
        check_status(tg_graph_mst_run(ptr_, engine, algorithm, &batch.array, &batch.schema,
                                      execution_json ? &raw : nullptr));
        const std::unique_ptr<char, decltype(&tg_string_free)> owner(raw, &tg_string_free);
        if (execution_json) *execution_json = raw;
        const auto& array = batch.array;
        std::vector<std::tuple<uint32_t, uint32_t, float>> edges;
        if (array.length == 0) return edges;
        const auto src = static_cast<const uint32_t*>(array.children[0]->buffers[1]);
        const auto dst = static_cast<const uint32_t*>(array.children[1]->buffers[1]);
        const auto weights = static_cast<const float*>(array.children[2]->buffers[1]);
        edges.reserve(static_cast<size_t>(array.length));
        for (int64_t i = 0; i < array.length; ++i) {
            edges.emplace_back(src[i], dst[i], weights[i]);
        }
        return edges;
    }

    [[nodiscard]] AStarResult astar(
        uint32_t source,
        uint32_t target,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        AStarResult result;
        detail::NumericColumn<uint32_t> path{};
        check_status(
            tg_graph_astar(ptr_, source, target, engine, &result.found, &result.distance, &path.array, &path.schema));
        result.path = path.copy();
        return result;
    }

    [[nodiscard]] std::vector<uint32_t> articulation_points(
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        detail::NumericColumn<uint32_t> buf{};
        check_status(tg_graph_articulation_points(ptr_, engine, &buf.array, &buf.schema));
        return buf.copy();
    }

    [[nodiscard]] std::vector<std::pair<uint32_t, uint32_t>> bridges(
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        detail::NumericColumn<uint32_t> src{};
        detail::NumericColumn<uint32_t> dst{};
        check_status(tg_graph_bridges(ptr_, engine, &src.array, &src.schema, &dst.array, &dst.schema));
        const auto src_values = src.values();
        const auto dst_values = dst.values();
        if (src_values.size() != dst_values.size()) {
            throw std::runtime_error("inconsistent TideGraph edge columns");
        }
        std::vector<std::pair<uint32_t, uint32_t>> edges;
        edges.reserve(src_values.size());
        for (size_t i = 0; i < src_values.size(); ++i) {
            edges.emplace_back(src_values[i], dst_values[i]);
        }


        return edges;
    }

    [[nodiscard]] std::vector<float> harmonic_centrality(
        size_t k_samples = 0,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        detail::NumericColumn<float> buf{};
        check_status(tg_graph_harmonic_centrality(ptr_, k_samples, engine, &buf.array, &buf.schema));
        return buf.copy();
    }

    [[nodiscard]] std::vector<float> clustering_coefficient(
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        detail::NumericColumn<float> buf{};
        check_status(tg_graph_clustering_coefficient(ptr_, engine, &buf.array, &buf.schema));
        return buf.copy();
    }

    [[nodiscard]] BellmanFordResult bellman_ford(
        uint32_t source,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        BellmanFordResult res;
        detail::NumericColumn<float> dists{};
        detail::NumericColumn<uint32_t> preds{};
        check_status(tg_graph_bellman_ford(
            ptr_, source, engine, &res.has_negative_cycle, &dists.array, &dists.schema, &preds.array, &preds.schema
        ));
        res.distances = dists.copy();
        res.predecessors = preds.copy();
        return res;
    }

    [[nodiscard]] std::vector<ShortestPath> k_shortest_paths(
        uint32_t source,
        uint32_t target,
        size_t k = 5,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        detail::NumericColumn<float> dists{};
        detail::NumericColumn<uint32_t> offsets{};
        detail::NumericColumn<uint32_t> nodes{};
        check_status(tg_graph_k_shortest_paths(
            ptr_, source, target, k, engine, &dists.array, &dists.schema, &offsets.array, &offsets.schema, &nodes.array, &nodes.schema
        ));
        auto d_vec = dists.values();
        auto o_vec = offsets.values();
        auto n_vec = nodes.values();
        if (o_vec.size() != d_vec.size() + 1 || o_vec.front() || o_vec.back() != n_vec.size()) {
            throw std::runtime_error("inconsistent TideGraph path columns");
        }
        std::vector<ShortestPath> out;
        out.reserve(d_vec.size());
        for (size_t i = 0; i < d_vec.size(); ++i) {
            uint32_t s = o_vec[i];
            uint32_t e = o_vec[i + 1];
            if (e < s || e > n_vec.size()) {
                throw std::runtime_error("invalid TideGraph path range");
            }
            out.push_back(ShortestPath{
                d_vec[i],
                std::vector<uint32_t>(n_vec.begin() + s, n_vec.begin() + e)
            });
        }
        return out;
    }

    [[nodiscard]] std::optional<std::vector<uint32_t>> find_cycle(
        std::optional<uint32_t> source = std::nullopt,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        bool has_cyc = false;
        detail::NumericColumn<uint32_t> cyc{};
        check_status(tg_graph_find_cycle(
            ptr_, source.has_value(), source.value_or(0), engine, &has_cyc, &cyc.array, &cyc.schema
        ));
        auto nodes = cyc.copy();
        if (!has_cyc) {
            return std::nullopt;
        }
        return nodes;
    }

    [[nodiscard]] MaxFlowResult max_flow(
        uint32_t source,
        uint32_t sink,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        MaxFlowResult res;
        detail::NumericColumn<uint8_t> part{};
        check_status(tg_graph_max_flow(ptr_, source, sink, engine, &res.max_flow, &part.array, &part.schema));
        res.source_partition = part.copy();
        return res;
    }

    [[nodiscard]] KTrussResult k_truss(
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        KTrussResult res;
        detail::NumericColumn<uint32_t> src{};
        detail::NumericColumn<uint32_t> dst{};
        detail::NumericColumn<uint32_t> tr{};
        check_status(tg_graph_k_truss(ptr_, engine, &res.max_truss, &src.array, &src.schema, &dst.array, &dst.schema, &tr.array, &tr.schema));
        const auto src_values = src.values();
        const auto dst_values = dst.values();
        const auto tr_values = tr.values();
        if (src_values.size() != dst_values.size() || src_values.size() != tr_values.size()) {
            throw std::runtime_error("inconsistent TideGraph edge columns");
        }
        res.edges.reserve(src_values.size());
        for (size_t i = 0; i < src_values.size(); ++i) {
            res.edges.push_back(TrussEdge{src_values[i], dst_values[i], tr_values[i]});
        }



        return res;
    }

    /// Welsh-Powell greedy proper vertex coloring (heuristic upper bound `num_colors >= chi(G)`;
    /// minimum chromatic number is NP-hard).
    [[nodiscard]] ColoringResult greedy_coloring(
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        ColoringResult res;
        detail::NumericColumn<uint32_t> cols{};
        check_status(tg_graph_greedy_coloring(ptr_, engine, &res.num_colors, &cols.array, &cols.schema));
        res.colors = cols.copy();
        return res;
    }

    [[nodiscard]] std::vector<float> link_prediction(
        std::span<const uint32_t> src_ids,
        std::span<const uint32_t> dst_ids,
        TgLinkPredictionMetric metric = TG_LINK_PRED_ADAMIC_ADAR,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        if (src_ids.size() != dst_ids.size()) {
            throw Error(TG_STATUS_INVALID_ARGUMENT, "link_prediction span lengths must match");
        }
        detail::NumericColumn<float> scores{};
        check_status(tg_graph_link_prediction(
            ptr_,
            src_ids.empty() ? nullptr : src_ids.data(),
            dst_ids.empty() ? nullptr : dst_ids.data(),
            src_ids.size(),
            metric,
            engine,
            &scores.array, &scores.schema
        ));
        return scores.copy();
    }

    [[nodiscard]] MatchingResult max_weight_matching(
        bool max_cardinality = false,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        MatchingResult res;
        detail::NumericColumn<uint32_t> src{};
        detail::NumericColumn<uint32_t> dst{};
        detail::NumericColumn<float> wts{};
        check_status(tg_graph_max_weight_matching(
            ptr_, max_cardinality, engine, &res.total_weight, &src.array, &src.schema, &dst.array, &dst.schema, &wts.array, &wts.schema
        ));
        const auto src_values = src.values();
        const auto dst_values = dst.values();
        const auto wts_values = wts.values();
        if (src_values.size() != dst_values.size() || src_values.size() != wts_values.size()) {
            throw std::runtime_error("inconsistent TideGraph edge columns");
        }
        res.pairs.reserve(src_values.size());
        for (size_t i = 0; i < src_values.size(); ++i) {
            res.pairs.emplace_back(src_values[i], dst_values[i], wts_values[i]);
        }



        return res;
    }

    /// Kou-Markowsky-Berman `2(1 - 1/|L|)`-approximation Steiner Tree over `terminals`
    /// (general graph Steiner Tree is NP-hard; returns a bounded-ratio approximate tree).
    [[nodiscard]] std::vector<std::tuple<uint32_t, uint32_t, float>> steiner_tree(
        std::span<const uint32_t> terminals,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        detail::NumericColumn<uint32_t> src{};
        detail::NumericColumn<uint32_t> dst{};
        detail::NumericColumn<float> wts{};
        check_status(tg_graph_steiner_tree(
            ptr_,
            terminals.empty() ? nullptr : terminals.data(),
            terminals.size(),
            engine,
            &src.array, &src.schema,
            &dst.array, &dst.schema,
            &wts.array, &wts.schema
        ));
        const auto src_values = src.values();
        const auto dst_values = dst.values();
        const auto wts_values = wts.values();
        if (src_values.size() != dst_values.size() || src_values.size() != wts_values.size()) {
            throw std::runtime_error("inconsistent TideGraph edge columns");
        }
        std::vector<std::tuple<uint32_t, uint32_t, float>> edges;
        edges.reserve(src_values.size());
        for (size_t i = 0; i < src_values.size(); ++i) {
            edges.emplace_back(src_values[i], dst_values[i], wts_values[i]);
        }



        return edges;
    }

    /// Arrow C Data Interface export of the CSR arrays. Buffers stay owned by the graph, so the
    /// exported arrays remain valid until this handle is destroyed.
    [[nodiscard]] ArrowCsr export_arrow_csr() const {
        ArrowCsr out;
        check_status(tg_graph_export_arrow_csr(
            ptr_,
            &out.indptr,
            &out.indptr_schema,
            &out.indices,
            &out.indices_schema,
            &out.weights,
            &out.weights_schema
        ));
        return out;
    }

    [[nodiscard]] Graph map_edges_kernel_json(
        const std::string& spec_json,
        const std::string& nodes_json = ""
    ) const {
        TgGraph* out = nullptr;
        const char* nj = nodes_json.empty() ? nullptr : nodes_json.c_str();
        check_status(tg_graph_map_edges_kernel_json(ptr_, nj, spec_json.c_str(), &out));
        return Graph(out);
    }

    [[nodiscard]] PropagateResult propagate_json(
        const std::string& spec_json,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        detail::NumericColumn<float> states{};
        size_t channels = 1;
        uint32_t iters = 0;
        float res = 0.0f;
        check_status(tg_graph_propagate_json(
            ptr_, spec_json.c_str(), engine, &states.array, &states.schema, &channels, &iters, &res
        ));
        return PropagateResult{states.copy(), channels, iters, res};
    }

    /// One group per internal node ID. Missing probability denotes no dyads.
    [[nodiscard]] SbmFitResult sbm_fit(std::span<const uint32_t> labels, uint32_t group_count,
                                       const std::string& method, TgEngine engine = TG_ENGINE_DEFAULT) const {
        return detail::sbm_fit(ptr_, labels, group_count, method, engine);
    }

    /// Fit an Exponential Random Graph Model (`ERGM`) from JSON `ErgmFitOpts` (`exact_mple`,
    /// Raftery `sampled_mple`, or multi-chain `mcmc_mle`), returning JSON `ErgmFitResult`.
    [[nodiscard]] std::string ergm_fit_json(
        const std::string& opts_json,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        char* raw_json = nullptr;
        check_status(tg_graph_ergm_fit_json(ptr_, opts_json.c_str(), engine, &raw_json));
        if (raw_json == nullptr) return "{}";
        std::string out(raw_json);
        tg_string_free(raw_json);
        return out;
    }

    /// Simulate a binary simple `Graph` from an Exponential Random Graph Model via Tie-No-Tie MCMC.
    [[nodiscard]] Graph ergm_simulate_json(
        const std::string& opts_json,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        TgGraph* out = nullptr;
        check_status(tg_graph_ergm_simulate_json(ptr_, opts_json.c_str(), engine, &out));
        return Graph(out);
    }

    /// Evaluate ERGM Goodness-of-Fit diagnostics (`ergm_gof`) from JSON `ErgmGofOpts`, returning JSON `ErgmGofResult`.
    [[nodiscard]] std::string ergm_gof_json(
        const std::string& opts_json,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        char* raw_json = nullptr;
        check_status(tg_graph_ergm_gof_json(ptr_, opts_json.c_str(), engine, &raw_json));
        if (raw_json == nullptr) return "{}";
        std::string out(raw_json);
        tg_string_free(raw_json);
        return out;
    }

private:
    void refresh_stats() {
        if (!ptr_) return;
        check_status(tg_graph_stats(ptr_, &num_nodes_, &num_edges_, &directed_, &density_));
    }

    TgGraph* ptr_{nullptr};
    size_t num_nodes_{0};
    size_t num_edges_{0};
    bool directed_{true};
    double density_{0.0};
};

struct BuildOpts {
    size_t top_k{32};
    std::optional<float> threshold_tau{};
    size_t tile_nodes{0};
    std::string neighbors{"directed"};
    std::string work_dir{};
    std::string out_dir{};
    bool return_disk_scanned{false};
    TgEngine engine{TG_ENGINE_DEFAULT};

    // All three C strings borrow this object for the duration of the call.
    [[nodiscard]] TgBuildOptions as_c(float default_tau) const & {
        auto borrowed = [](const std::string& value) {
            if (value.find('\0') != std::string::npos) {
                throw std::invalid_argument("embedded NUL in build options");
            }
            return value.empty() ? nullptr : value.c_str();
        };
        TgBuildOptions o = TG_BUILD_OPTIONS_INIT(top_k, threshold_tau.value_or(default_tau));
        o.tile_nodes = tile_nodes;
        o.neighbors = borrowed(neighbors);
        o.work_dir = borrowed(work_dir);
        o.out_dir = borrowed(out_dir);
        if (return_disk_scanned) o.flags |= TG_BUILD_DISK_OUTPUT;
        return o;
    }
    TgBuildOptions as_c(float) const && = delete;
};

class FeatureSet {
public:
    explicit FeatureSet(TgFeatureSet* raw) noexcept : ptr_(raw) {}
    ~FeatureSet() { tg_features_free(ptr_); }

    FeatureSet(const FeatureSet&) = delete;
    FeatureSet& operator=(const FeatureSet&) = delete;
    FeatureSet(FeatureSet&& other) noexcept : ptr_(std::exchange(other.ptr_, nullptr)) {}
    FeatureSet& operator=(FeatureSet&& other) noexcept {
        if (this != &other) {
            tg_features_free(ptr_);
            ptr_ = std::exchange(other.ptr_, nullptr);
        }
        return *this;
    }

    [[nodiscard]] std::pair<size_t, size_t> dimensions() const {
        size_t n = 0, m = 0;
        check_status(tg_features_dimensions(ptr_, &n, &m));
        return {n, m};
    }

    /// Build an exact Top-K Jaccard similarity graph via lossless PPJoin prefix pruning.
    [[nodiscard]] Graph build_jaccard(const BuildOpts& opts = {}) const {
        TgGraph* out = nullptr;
        const auto raw = opts.as_c(0.30f);
        check_status(tg_build_jaccard(ptr_, &raw, opts.engine, &out));
        return Graph(out);
    }

    /// Build an approximate Top-K Jaccard similarity graph using 64-byte DOPH MinHash sketches.
    [[nodiscard]] Graph build_minhash(const BuildOpts& opts = {}) const {
        TgGraph* out = nullptr;
        const auto raw = opts.as_c(0.30f);
        check_status(tg_build_minhash(ptr_, &raw, opts.engine, &out));
        return Graph(out);
    }

    [[nodiscard]] std::pair<std::vector<float>, std::vector<float>> implicit_ppr(
        std::span<const uint32_t> seeds,
        float alpha = 0.85f,
        uint32_t max_iters = 30,
        float tol_l1 = 1e-6f,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const {
        detail::NumericColumn<float> ns{}, fs{};
        check_status(tg_features_implicit_ppr(
            ptr_, seeds.data(), seeds.size(), alpha, max_iters, tol_l1, engine, &ns.array, &ns.schema, &fs.array, &fs.schema
        ));
        auto node_v = ns.copy();
        auto feat_v = fs.copy();
        return {std::move(node_v), std::move(feat_v)};
    }

    [[nodiscard]] bool is_disk_scanned() const {
        bool out = false;
        check_status(tg_features_is_disk_scanned(ptr_, &out));
        return out;
    }

    [[nodiscard]] const TgFeatureSet* raw() const noexcept { return ptr_; }

private:
    TgFeatureSet* ptr_{nullptr};
};

class VectorSet {
public:
    explicit VectorSet(TgVectorSet* raw) noexcept : ptr_(raw) {}
    ~VectorSet() { tg_vectors_free(ptr_); }

    VectorSet(const VectorSet&) = delete;
    VectorSet& operator=(const VectorSet&) = delete;
    VectorSet(VectorSet&& other) noexcept : ptr_(std::exchange(other.ptr_, nullptr)) {}
    VectorSet& operator=(VectorSet&& other) noexcept {
        if (this != &other) {
            tg_vectors_free(ptr_);
            ptr_ = std::exchange(other.ptr_, nullptr);
        }
        return *this;
    }

    /// Build an exact `f32` brute-force tiled Top-K Cosine KNN graph.
    [[nodiscard]] Graph build_cosine_knn(const BuildOpts& opts = {}) const {
        TgGraph* out = nullptr;
        const auto raw = opts.as_c(0.45f);
        check_status(tg_build_cosine_knn(ptr_, &raw, opts.engine, &out));
        return Graph(out);
    }

    /// Build an IEEE-754 `f16` half-precision quantized approximate Top-K Cosine KNN graph.
    [[nodiscard]] Graph build_cosine_knn_f16(const BuildOpts& opts = {}) const {
        TgGraph* out = nullptr;
        const auto raw = opts.as_c(0.45f);
        check_status(tg_build_cosine_knn_f16(ptr_, &raw, opts.engine, &out));
        return Graph(out);
    }

private:
    TgVectorSet* ptr_{nullptr};
};

// Free-standing Zero-Context Loaders (`tidegraph::import_*`, `tidegraph::scan_*`, `tidegraph::load_*`)

[[nodiscard]] inline Graph import_csv(
    const std::string& csv_path,
    bool has_header = true,
    char delimiter = ',',
    bool directed = false
) {
    TgGraph* out = nullptr;
    check_status(tg_import_csv(
        csv_path.c_str(), has_header, static_cast<uint8_t>(delimiter), directed, &out
    ));
    return Graph(out);
}

namespace detail {
inline TgCsvEdgeOptions csv_options(const CsvEdgeOpts& opts) {
    TgCsvEdgeOptions c_opts = TG_CSV_EDGE_OPTIONS_INIT;
    c_opts.has_header = opts.has_header;
    c_opts.delimiter = static_cast<uint8_t>(opts.delimiter);
    c_opts.directed = opts.directed;
    c_opts.src_col = opts.src_col.empty() ? nullptr : opts.src_col.c_str();
    c_opts.dst_col = opts.dst_col.empty() ? nullptr : opts.dst_col.c_str();
    c_opts.weight_col = opts.weight_col.empty() ? nullptr : opts.weight_col.c_str();
    c_opts.nodes_csv_path = opts.nodes_csv_path.empty() ? nullptr : opts.nodes_csv_path.c_str();
    c_opts.node_col = opts.node_col.empty() ? nullptr : opts.node_col.c_str();
    c_opts.nodes_has_header = opts.nodes_has_header;
    c_opts.chunk_nodes = opts.chunk_nodes;
    c_opts.cache_dir = opts.cache_dir.empty() ? nullptr : opts.cache_dir.c_str();
    c_opts.timestamp_col = opts.timestamp_col.empty() ? nullptr : opts.timestamp_col.c_str();
    c_opts.mode = opts.mode.c_str();
    return c_opts;
}
} // namespace detail

[[nodiscard]] inline std::string preflight_csv_json(
    const std::string& csv_path, const CsvEdgeOpts& opts = {}
) {
    const auto c_opts = detail::csv_options(opts);
    char* raw = nullptr;
    check_status(tg_preflight_csv_json(csv_path.c_str(), &c_opts, &raw));
    const std::unique_ptr<char, decltype(&tg_string_free)> owner(raw, &tg_string_free);
    return raw ? std::string{raw} : std::string{};
}

[[nodiscard]] inline Graph import_csv(
    const std::string& csv_path,
    const CsvEdgeOpts& opts
) {
    const auto c_opts = detail::csv_options(opts);
    TgGraph* out = nullptr;
    check_status(tg_import_csv_ex(csv_path.c_str(), &c_opts, &out));
    return Graph(out);
}

struct CatalogOpts {
    std::string mode = "auto";
    size_t chunk_nodes = 0;
    std::optional<size_t> host_limit_bytes = std::nullopt;
};

namespace detail {
inline TgCatalogOptions catalog_options(const CatalogOpts& opts) {
    TgCatalogOptions out = TG_CATALOG_OPTIONS_INIT;
    out.mode = opts.mode.c_str();
    out.chunk_nodes = opts.chunk_nodes;
    if (opts.host_limit_bytes.has_value()) out.flags |= TG_IMPORT_HOST_LIMIT;
    out.host_limit_bytes = opts.host_limit_bytes.value_or(0);
    return out;
}
} // namespace detail

[[nodiscard]] inline std::string preflight_catalog_json(
    const std::string& path, const std::string& format, const CatalogOpts& opts = {}
) {
    const auto options = detail::catalog_options(opts);
    char* raw = nullptr;
    check_status(tg_preflight_catalog_json(path.c_str(), format.c_str(), &options, &raw));
    const std::unique_ptr<char, decltype(&tg_string_free)> owner(raw, &tg_string_free);
    return raw ? std::string{raw} : std::string{};
}

[[nodiscard]] inline Graph import_graphar(const std::string& root_dir, const CatalogOpts& opts = {}) {
    const auto options = detail::catalog_options(opts);
    TgGraph* out = nullptr;
    check_status(tg_import_graphar(root_dir.c_str(), &options, &out));
    return Graph(out);
}

[[nodiscard]] inline Graph import_ipc(const std::string& ipc_path, const CatalogOpts& opts = {}) {
    const auto options = detail::catalog_options(opts);
    TgGraph* out = nullptr;
    check_status(tg_import_ipc(ipc_path.c_str(), &options, &out));
    return Graph(out);
}

[[nodiscard]] inline Graph import_edges(
    std::span<const uint32_t> src_ids,
    std::span<const uint32_t> dst_ids,
    std::span<const float> weights = {},
    bool directed = false,
    size_t num_nodes_hint = 0
) {
    TgGraph* out = nullptr;
    const float* wt_ptr = weights.empty() ? nullptr : weights.data();
    check_status(tg_import_edges(
        num_nodes_hint, src_ids.data(), dst_ids.data(), wt_ptr, src_ids.size(), directed, &out
    ));
    return Graph(out);
}

[[nodiscard]] inline Graph import_temporal_edges(
    std::span<const uint32_t> src_ids,
    std::span<const uint32_t> dst_ids,
    std::span<const int64_t> timestamps_ms,
    std::span<const float> weights = {},
    bool directed = false,
    size_t num_nodes_hint = 0
) {
    if (src_ids.size() != dst_ids.size() || src_ids.size() != timestamps_ms.size()
        || (!weights.empty() && weights.size() != src_ids.size())) {
        throw Error(TG_STATUS_INVALID_ARGUMENT, "import_temporal_edges span lengths must match");
    }
    TgGraph* out = nullptr;
    const float* wt_ptr = weights.empty() ? nullptr : weights.data();
    check_status(tg_import_temporal_edges(
        num_nodes_hint, src_ids.data(), dst_ids.data(), wt_ptr, timestamps_ms.data(),
        src_ids.size(), directed, &out
    ));
    return Graph(out);
}

// Each call consumes its own exported array. The schema remains caller-owned.
[[nodiscard]] inline std::string preflight_arrow_json(
    ArrowArray* batch, const ArrowSchema* schema, const ArrowEdgeOpts& opts = {}
) {
    auto options = detail::arrow_options(opts);
    char* raw = nullptr;
    check_status(tg_preflight_arrow_json(batch, schema, &options, &raw));
    const std::unique_ptr<char, decltype(&tg_string_free)> owner(raw, &tg_string_free);
    return raw ? std::string{raw} : std::string{};
}

[[nodiscard]] inline Graph import_arrow_batch(
    ArrowArray* batch, const ArrowSchema* schema, const ArrowEdgeOpts& opts = {}
) {
    auto options = detail::arrow_options(opts);
    TgGraph* out = nullptr;
    check_status(tg_import_arrow_batch(batch, schema, &options, &out));
    return Graph(out);
}

// Borrow the slot. After transfer the producer's release pointer is null.
[[nodiscard]] inline Graph import_arrow_stream(
    ArrowArrayStream* stream, const ArrowEdgeOpts& opts = {}
) {
    auto options = detail::arrow_options(opts);
    TgGraph* out = nullptr;
    check_status(tg_import_arrow_stream(stream, &options, &out));
    return Graph(out);
}

[[nodiscard]] inline Graph import_csr(
    size_t num_nodes,
    std::span<const int64_t> indptr,
    std::span<const uint32_t> indices,
    std::span<const float> weights
) {
    TgGraph* out = nullptr;
    check_status(tg_import_csr(
        num_nodes, indptr.data(), indptr.size(), indices.data(), weights.data(), indices.size(), &out
    ));
    return Graph(out);
}

namespace detail {
inline TgFeatureLoadOptions feature_options(const FeatureLoadOpts& opts) {
    TgFeatureLoadOptions c_opts = TG_FEATURE_LOAD_OPTIONS_INIT;
    c_opts.has_header = opts.has_header;
    c_opts.delimiter = static_cast<uint8_t>(opts.delimiter);
    c_opts.item_sep = static_cast<uint8_t>(opts.item_sep);
    c_opts.weighted_idf = opts.weighted_idf;
    c_opts.node_col = opts.node_col.empty() ? nullptr : opts.node_col.c_str();
    c_opts.features_col = opts.features_col.empty() ? nullptr : opts.features_col.c_str();
    c_opts.tile_nodes = opts.tile_nodes;
    c_opts.cache_dir = opts.cache_dir.empty() ? nullptr : opts.cache_dir.c_str();
    c_opts.mode = opts.mode.c_str();
    if (opts.host_limit_bytes.has_value()) c_opts.flags |= TG_IMPORT_HOST_LIMIT;
    c_opts.host_limit_bytes = opts.host_limit_bytes.value_or(0);
    return c_opts;
}
}  // namespace detail

[[nodiscard]] inline FeatureSet load_features_csv(
    const std::string& path, const FeatureLoadOpts& opts = {}
) {
    auto c_opts = detail::feature_options(opts);
    TgFeatureSet* out = nullptr;
    check_status(tg_load_features_csv(path.c_str(), &c_opts, &out));
    return FeatureSet(out);
}

[[nodiscard]] inline FeatureSet load_features_parquet(
    const std::string& path, const FeatureLoadOpts& opts = {}
) {
    auto c_opts = detail::feature_options(opts);
    TgFeatureSet* out = nullptr;
    check_status(tg_load_features_parquet(path.c_str(), &c_opts, &out));
    return FeatureSet(out);
}

[[nodiscard]] inline FeatureSet encode_features_csr(
    size_t num_nodes,
    std::span<const int64_t> indptr,
    std::span<const uint32_t> indices,
    bool weighted_idf = true
) {
    TgFeatureSet* out = nullptr;
    check_status(tg_encode_features_csr(
        num_nodes, indptr.data(), indptr.size(), indices.data(), indices.size(), weighted_idf, &out
    ));
    return FeatureSet(out);
}

[[nodiscard]] inline VectorSet load_vectors(std::span<const float> flat_data, size_t dim) {
    TgVectorSet* out = nullptr;
    check_status(tg_load_vectors(flat_data.data(), flat_data.size(), dim, &out));
    return VectorSet(out);
}

[[nodiscard]] inline Graph import_pg(
    const std::string& dsn,
    const std::string& query,
    bool directed = true
) {
    TgGraph* out = nullptr;
    check_status(tg_import_pg(dsn.c_str(), query.c_str(), directed, &out));
    return Graph(out);
}

namespace detail {
inline TgPgEdgeOptions pg_options(const PgEdgeOpts& opts) {
    TgPgEdgeOptions out = TG_PG_EDGE_OPTIONS_INIT;
    out.directed = opts.directed;
    out.direct_node_ids = opts.direct_node_ids;
    out.num_nodes_hint = opts.num_nodes_hint;
    out.nodes_query = opts.nodes_query.empty() ? nullptr : opts.nodes_query.c_str();
    out.chunk_nodes = opts.chunk_nodes;
    out.cache_dir = opts.cache_dir.empty() ? nullptr : opts.cache_dir.c_str();
    out.mode = opts.mode.c_str();
    if (opts.host_limit_bytes.has_value()) out.flags |= TG_IMPORT_HOST_LIMIT;
    out.host_limit_bytes = opts.host_limit_bytes.value_or(0);
    if (opts.scratch_limit_bytes.has_value()) out.flags |= TG_IMPORT_SCRATCH_LIMIT;
    out.scratch_limit_bytes = opts.scratch_limit_bytes.value_or(0);
    return out;
}
} // namespace detail

[[nodiscard]] inline Graph import_pg(
    const std::string& dsn, const std::string& query, const PgEdgeOpts& opts
) {
    const auto options = detail::pg_options(opts);
    TgGraph* out = nullptr;
    check_status(tg_import_pg_ex(dsn.c_str(), query.c_str(), &options, &out));
    return Graph(out);
}

[[nodiscard]] inline std::string preflight_pg_json(
    const std::string& dsn, const std::string& query, const PgEdgeOpts& opts = {},
    uint32_t explain_timeout_ms = 0
) {
    const auto options = detail::pg_options(opts);
    char* out = nullptr;
    check_status(tg_preflight_pg_json(dsn.c_str(), query.c_str(), &options, explain_timeout_ms, &out));
    const std::unique_ptr<char, decltype(&tg_string_free)> owner(out, &tg_string_free);
    return out ? std::string{out} : std::string{};
}

[[nodiscard]] inline VectorSet load_vectors_pg(
    const std::string& dsn,
    const std::string& query
) {
    TgVectorSet* out = nullptr;
    check_status(tg_load_vectors_pg(dsn.c_str(), query.c_str(), &out, nullptr, nullptr));
    return VectorSet(out);
}

[[nodiscard]] inline bool has_postgres_backend() noexcept {
    return tg_has_postgres_backend();
}

[[nodiscard]] inline bool has_redb_backend() noexcept {
    return tg_has_redb_backend();
}

[[nodiscard]] inline bool has_object_store_backend() noexcept {
    return tg_has_object_store_backend();
}

[[nodiscard]] inline Graph import_graphar_uri(const std::string& uri) {
    TgGraph* out = nullptr;
    check_status(tg_import_graphar_uri(uri.c_str(), &out));
    return Graph(out);
}

[[nodiscard]] inline Graph import_typed_edges(
    std::span<const uint32_t> src_ids,
    std::span<const uint32_t> dst_ids,
    std::span<const float> weights = {},
    std::span<const uint16_t> edge_types = {},
    std::span<const int64_t> edge_seq_ids = {},
    std::span<const uint16_t> node_types = {},
    bool directed = false,
    size_t num_nodes_hint = 0
) {
    if (src_ids.size() != dst_ids.size()
        || (!weights.empty() && weights.size() != src_ids.size())
        || (!edge_types.empty() && edge_types.size() != src_ids.size())
        || (!edge_seq_ids.empty() && edge_seq_ids.size() != src_ids.size())) {
        throw Error(TG_STATUS_INVALID_ARGUMENT, "import_typed_edges span lengths must match");
    }
    TgGraph* out = nullptr;
    check_status(tg_import_typed_edges(
        num_nodes_hint,
        src_ids.empty() ? nullptr : src_ids.data(),
        dst_ids.empty() ? nullptr : dst_ids.data(),
        weights.empty() ? nullptr : weights.data(),
        edge_types.empty() ? nullptr : edge_types.data(),
        edge_seq_ids.empty() ? nullptr : edge_seq_ids.data(),
        src_ids.size(),
        node_types.empty() ? nullptr : node_types.data(),
        node_types.size(),
        directed,
        &out
    ));
    return Graph(out);
}

[[nodiscard]] inline std::vector<uint8_t> encode_roaring(std::span<const uint32_t> nodes) {
    TgByteBuffer buf{};
    check_status(tg_encode_roaring(nodes.empty() ? nullptr : nodes.data(), nodes.size(), &buf));
    std::vector<uint8_t> out(buf.data, buf.data + buf.len);
    tg_byte_buffer_free(buf);
    return out;
}

[[nodiscard]] inline std::vector<uint32_t> decode_roaring(std::span<const uint8_t> roaring_bytes) {
    detail::NumericColumn<uint32_t> buf{};
    check_status(tg_decode_roaring(
        roaring_bytes.empty() ? nullptr : roaring_bytes.data(), roaring_bytes.size(), &buf.array, &buf.schema
    ));
    auto out = buf.copy();
    return out;
}

class MetaStore {
public:
    explicit MetaStore(TgMetaStore* raw) noexcept : ptr_(raw) {}
    ~MetaStore() { tg_meta_store_free(ptr_); }

    MetaStore(const MetaStore&) = delete;
    MetaStore& operator=(const MetaStore&) = delete;
    MetaStore(MetaStore&& other) noexcept : ptr_(std::exchange(other.ptr_, nullptr)) {}
    MetaStore& operator=(MetaStore&& other) noexcept {
        if (this != &other) {
            tg_meta_store_free(ptr_);
            ptr_ = std::exchange(other.ptr_, nullptr);
        }
        return *this;
    }

    [[nodiscard]] static MetaStore open(const std::string& db_path) {
        TgMetaStore* out = nullptr;
        check_status(tg_meta_store_open(db_path.c_str(), &out));
        return MetaStore(out);
    }

    [[nodiscard]] std::vector<uint32_t> intern_nodes(std::span<const std::string> keys) const {
        std::vector<const char*> ptrs;
        ptrs.reserve(keys.size());
        for (const auto& k : keys) {
            ptrs.push_back(k.c_str());
        }
        detail::NumericColumn<uint32_t> buf{};
        check_status(tg_meta_intern_nodes(
            ptr_, ptrs.empty() ? nullptr : ptrs.data(), ptrs.size(), &buf.array, &buf.schema
        ));
        auto out = buf.copy();
        return out;
    }

    [[nodiscard]] std::optional<uint32_t> lookup_id(const std::string& key) const {
        bool found = false;
        uint32_t id = 0;
        check_status(tg_meta_lookup_id(ptr_, key.c_str(), &found, &id));
        if (!found) return std::nullopt;
        return id;
    }

    [[nodiscard]] std::optional<std::string> lookup_key(uint32_t node_id) const {
        bool found = false;
        char* raw_k = nullptr;
        check_status(tg_meta_lookup_key(ptr_, node_id, &found, &raw_k));
        if (!found || raw_k == nullptr) return std::nullopt;
        std::string out(raw_k);
        tg_string_free(raw_k);
        return out;
    }

    [[nodiscard]] uint32_t num_nodes() const {
        uint32_t count = 0;
        check_status(tg_meta_num_nodes(ptr_, &count));
        return count;
    }

    void set_watermark(
        const std::string& graph_name,
        int64_t last_seq_id,
        const std::string& snapshot_path = ""
    ) const {
        const char* snap_c = snapshot_path.empty() ? nullptr : snapshot_path.c_str();
        check_status(tg_meta_set_watermark(ptr_, graph_name.c_str(), last_seq_id, snap_c));
    }

    [[nodiscard]] std::optional<std::string> get_watermark_json(const std::string& graph_name) const {
        char* raw_j = nullptr;
        check_status(tg_meta_get_watermark_json(ptr_, graph_name.c_str(), &raw_j));
        if (raw_j == nullptr) return std::nullopt;
        std::string out(raw_j);
        tg_string_free(raw_j);
        return out;
    }

    [[nodiscard]] std::vector<uint32_t> intern_space_nodes(
        const std::string& space_id,
        std::span<const std::string> keys
    ) const {
        std::vector<const char*> ptrs;
        ptrs.reserve(keys.size());
        for (const auto& k : keys) {
            ptrs.push_back(k.c_str());
        }
        detail::NumericColumn<uint32_t> buf{};
        check_status(tg_meta_intern_space_nodes(
            ptr_, space_id.c_str(), ptrs.empty() ? nullptr : ptrs.data(), ptrs.size(), &buf.array, &buf.schema
        ));
        auto out = buf.copy();
        return out;
    }

    [[nodiscard]] std::vector<std::string> resolve_space_nodes(
        const std::string& space_id,
        std::span<const uint32_t> ids
    ) const {
        char** raw_keys = nullptr;
        size_t count = 0;
        check_status(tg_meta_resolve_space_nodes(
            ptr_, space_id.c_str(), ids.empty() ? nullptr : ids.data(), ids.size(), &raw_keys, &count
        ));
        std::vector<std::string> out;
        try {
            out.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                out.emplace_back(raw_keys[i] != nullptr ? raw_keys[i] : "");
            }
        } catch (...) {
            tg_node_names_free(raw_keys, count);
            throw;
        }
        tg_node_names_free(raw_keys, count);
        return out;
    }

    [[nodiscard]] const TgMetaStore* raw() const noexcept { return ptr_; }

private:
    TgMetaStore* ptr_{nullptr};
};

inline size_t export_pg(const Graph& graph, const std::string& dsn, const std::string& table) {
    return graph.export_pg(dsn, table);
}

inline size_t export_node_scores_pg(
    const Graph& graph,
    const std::string& dsn,
    const std::string& table,
    std::span<const float> scores
) {
    return graph.export_node_scores_pg(dsn, table, scores);
}

inline size_t export_node_labels_pg(
    const Graph& graph,
    const std::string& dsn,
    const std::string& table,
    std::span<const uint32_t> labels
) {
    return graph.export_node_labels_pg(dsn, table, labels);
}

inline void compact_to_ipc(const Graph& graph, const std::string& ipc_path) {
    graph.compact_to_ipc(ipc_path);
}

inline void export_csv(const Graph& graph, const std::string& csv_path, size_t max_edges = 1000) {
    graph.export_csv(csv_path, max_edges);
}

inline void export_graphar(const Graph& graph, const std::string& root_dir, size_t chunk_nodes = 250000) {
    graph.export_graphar(root_dir, chunk_nodes);
}

inline void export_ipc(const Graph& graph, const std::string& ipc_path) {
    graph.export_ipc(ipc_path);
}

inline void export_html(
    const Graph& graph,
    const std::string& html_path,
    size_t max_nodes = 100000,
    size_t max_edges = 500000,
    std::span<const uint32_t> communities = {},
    std::span<const float> node_scores = {},
    std::span<const float> coords_x = {},
    std::span<const float> coords_y = {}
) {
    graph.export_html(html_path, max_nodes, max_edges, communities, node_scores, coords_x, coords_y);
}

class ImplicitGraph {
public:
    explicit ImplicitGraph(TgImplicitGraph* raw) noexcept : ptr_(raw) {}
    ~ImplicitGraph() { tg_implicit_graph_free(ptr_); }

    ImplicitGraph(const ImplicitGraph&) = delete;
    ImplicitGraph& operator=(const ImplicitGraph&) = delete;
    ImplicitGraph(ImplicitGraph&& other) noexcept : ptr_(std::exchange(other.ptr_, nullptr)) {}
    ImplicitGraph& operator=(ImplicitGraph&& other) noexcept {
        if (this != &other) {
            tg_implicit_graph_free(ptr_);
            ptr_ = std::exchange(other.ptr_, nullptr);
        }
        return *this;
    }

    [[nodiscard]] static ImplicitGraph create(
        size_t num_nodes,
        size_t dim,
        std::span<const float> query_factors,
        std::span<const float> key_factors = {},
        const std::string& feature_map_json = ""
    ) {
        TgImplicitGraph* out = nullptr;
        const float* k_ptr = key_factors.empty() ? nullptr : key_factors.data();
        const char* fm_c = feature_map_json.empty() ? nullptr : feature_map_json.c_str();
        check_status(tg_implicit_graph_create(
            num_nodes,
            dim,
            query_factors.data(),
            query_factors.size(),
            k_ptr,
            key_factors.size(),
            fm_c,
            &out
        ));
        return ImplicitGraph(out);
    }

    [[nodiscard]] std::vector<float> pagerank(
        float alpha = 0.85f,
        uint32_t max_iters = 50,
        float tol_l1 = 1e-6f
    ) const {
        detail::NumericColumn<float> scores;
        check_status(tg_implicit_graph_pagerank(ptr_, nullptr, 0, alpha, max_iters, tol_l1, &scores.array, &scores.schema));
        return scores.copy();
    }

    [[nodiscard]] std::vector<float> ppr(
        std::span<const uint32_t> seeds,
        float alpha = 0.85f,
        uint32_t max_iters = 50,
        float tol_l1 = 1e-6f
    ) const {
        detail::NumericColumn<float> scores;
        check_status(tg_implicit_graph_pagerank(
            ptr_, seeds.data(), seeds.size(), alpha, max_iters, tol_l1, &scores.array, &scores.schema
        ));
        return scores.copy();
    }

    [[nodiscard]] std::pair<std::vector<float>, std::vector<float>> hits(
        uint32_t max_iters = 50,
        float tol = 1e-6f
    ) const {
        detail::NumericColumn<float> h, a;
        check_status(tg_implicit_graph_hits(ptr_, max_iters, tol, &h.array, &h.schema, &a.array, &a.schema));
        return {h.copy(), a.copy()};
    }

    [[nodiscard]] Graph materialize_topk(size_t top_k = 16, float threshold_tau = 0.0f) const {
        TgGraph* out = nullptr;
        check_status(tg_implicit_graph_materialize_topk(ptr_, top_k, threshold_tau, &out));
        return Graph(out);
    }

private:
    TgImplicitGraph* ptr_{nullptr};
};

[[nodiscard]] inline Graph build_from_kernel_json(
    const std::string& nodes_json,
    const std::string& spec_json,
    TgEngine engine = TG_ENGINE_DEFAULT,
    const std::string& out_dir = {},
    const std::string& work_dir = {}
) {
    TgGraph* out = nullptr;
    for (const auto* value : {&nodes_json, &spec_json, &out_dir, &work_dir}) {
        if (value->find('\0') != std::string::npos) {
            throw std::invalid_argument("embedded NUL in rule input or path");
        }
    }
    check_status(tg_build_edges_json(nodes_json.c_str(), spec_json.c_str(), engine,
                                     out_dir.c_str(), work_dir.c_str(), &out));
    return Graph(out);
}

} // namespace tidegraph

#endif // TIDEGRAPH_HPP
