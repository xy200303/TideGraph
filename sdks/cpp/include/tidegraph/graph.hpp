// RAII `tidegraph::Graph` handle and topology import/export operations.
#ifndef TIDEGRAPH_GRAPH_HPP
#define TIDEGRAPH_GRAPH_HPP

#include <cstdint>
#include <memory>
#include <optional>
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
#include <tidegraph/batches.hpp>
#include <tidegraph/sbm.hpp>

namespace tidegraph {

struct ArrowCsr;
struct TriangleStats;
struct AStarResult;
struct BellmanFordResult;
struct ShortestPath;
struct MaxFlowResult;
struct TrussEdge;
struct KTrussResult;
struct ColoringResult;
struct MatchingResult;
struct PropagateResult;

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
    ) const;

    [[nodiscard]] std::vector<float> eigenvector_centrality(
        uint32_t max_iters = 100,
        float tol = 1e-6f,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    [[nodiscard]] std::vector<float> katz_centrality(
        float alpha = 0.1f,
        float beta = 1.0f,
        uint32_t max_iters = 100,
        float tol = 1e-6f,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    [[nodiscard]] std::vector<float> pagerank(
        float alpha = 0.85f,
        uint32_t max_iters = 50,
        float tol_l1 = 1e-6f,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    [[nodiscard]] std::vector<float> ppr(
        std::span<const uint32_t> seeds,
        float alpha = 0.85f,
        uint32_t max_iters = 50,
        float tol_l1 = 1e-6f,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    [[nodiscard]] std::pair<std::vector<float>, std::vector<float>> hits(
        uint32_t max_iters = 100,
        float tol = 1e-6f,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    [[nodiscard]] std::vector<float> betweenness_centrality(
        size_t k_samples = 0,
        bool normalized = true,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    [[nodiscard]] std::vector<float> closeness_centrality(
        size_t k_samples = 0,
        bool harmonic = false,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    [[nodiscard]] std::string explain_bfs_batches_json(
        uint32_t source, const BatchOptions& options = {}
    ) const;

    /// The span is valid only inside visit. Throw to stop delivery.
    template<class Visit>
    [[nodiscard]] std::string bfs_batches(
        uint32_t source, Visit&& visit, const BatchOptions& options = {}
    ) const;

    [[nodiscard]] std::string explain_wcc_batches_json(
        const BatchOptions& options = {}
    ) const;

    /// The span is valid only inside visit. Throw to stop delivery.
    template<class Visit>
    [[nodiscard]] std::string wcc_batches(
        Visit&& visit, const BatchOptions& options = {}
    ) const;

    [[nodiscard]] std::string explain_pagerank_batches_json(
        const PageRankParams& params = {}, const BatchOptions& options = {}
    ) const;

    /// Scores are valid only inside visit. Inspect work.converged in the returned report.
    template<class Visit>
    [[nodiscard]] std::string pagerank_batches(
        Visit&& visit, const PageRankParams& params = {}, const BatchOptions& options = {}
    ) const;

    [[nodiscard]] std::vector<uint32_t> bfs(
        uint32_t source,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    [[nodiscard]] std::vector<float> sssp(
        uint32_t source,
        float delta = 0.5f,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    [[nodiscard]] std::vector<uint32_t> wcc(TgEngine engine = TG_ENGINE_DEFAULT) const;

    [[nodiscard]] std::vector<uint32_t> scc(TgEngine engine = TG_ENGINE_DEFAULT) const;

    [[nodiscard]] std::vector<uint32_t> toposort(TgEngine engine = TG_ENGINE_DEFAULT) const;

    [[nodiscard]] std::pair<std::vector<uint32_t>, double> leiden(
        float resolution = 1.0f,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    [[nodiscard]] std::vector<uint32_t> lpa(
        uint32_t max_iters = 30,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    [[nodiscard]] std::vector<uint32_t> k_core(TgEngine engine = TG_ENGINE_DEFAULT) const;

    [[nodiscard]] TriangleStats triangles(TgEngine engine = TG_ENGINE_DEFAULT) const;

    [[nodiscard]] std::pair<std::vector<uint32_t>, double> louvain(
        float resolution = 1.0f,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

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
    ) const;

    [[nodiscard]] std::vector<float> pagerank_roaring(
        std::span<const uint8_t> roaring_bytes,
        float alpha = 0.85f,
        uint32_t max_iters = 50,
        float tol_l1 = 1e-6f
    ) const;

    [[nodiscard]] std::vector<float> ppr_roaring(
        std::span<const uint32_t> seeds,
        std::span<const uint8_t> roaring_bytes,
        float alpha = 0.85f,
        uint32_t max_iters = 50,
        float tol_l1 = 1e-6f
    ) const;

    [[nodiscard]] std::pair<std::vector<uint32_t>, double> leiden_roaring(
        std::span<const uint8_t> roaring_bytes,
        float resolution = 1.0f
    ) const;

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
    ) const;

    [[nodiscard]] std::vector<std::tuple<uint32_t, uint32_t, float>> mst(
        TgEngine engine = TG_ENGINE_DEFAULT, const char* algorithm = nullptr,
        std::string* execution_json = nullptr
    ) const;

    [[nodiscard]] AStarResult astar(
        uint32_t source,
        uint32_t target,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    [[nodiscard]] std::vector<uint32_t> articulation_points(
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    [[nodiscard]] std::vector<std::pair<uint32_t, uint32_t>> bridges(
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    [[nodiscard]] std::vector<float> harmonic_centrality(
        size_t k_samples = 0,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    [[nodiscard]] std::vector<float> clustering_coefficient(
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    [[nodiscard]] BellmanFordResult bellman_ford(
        uint32_t source,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    [[nodiscard]] std::vector<ShortestPath> k_shortest_paths(
        uint32_t source,
        uint32_t target,
        size_t k = 5,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    [[nodiscard]] std::optional<std::vector<uint32_t>> find_cycle(
        std::optional<uint32_t> source = std::nullopt,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    [[nodiscard]] MaxFlowResult max_flow(
        uint32_t source,
        uint32_t sink,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    [[nodiscard]] KTrussResult k_truss(
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    /// Welsh-Powell greedy proper vertex coloring (heuristic upper bound `num_colors >= chi(G)`;
    /// minimum chromatic number is NP-hard).
    [[nodiscard]] ColoringResult greedy_coloring(
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    [[nodiscard]] std::vector<float> link_prediction(
        std::span<const uint32_t> src_ids,
        std::span<const uint32_t> dst_ids,
        TgLinkPredictionMetric metric = TG_LINK_PRED_ADAMIC_ADAR,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    [[nodiscard]] MatchingResult max_weight_matching(
        bool max_cardinality = false,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    /// Kou-Markowsky-Berman `2(1 - 1/|L|)`-approximation Steiner Tree over `terminals`
    /// (general graph Steiner Tree is NP-hard; returns a bounded-ratio approximate tree).
    [[nodiscard]] std::vector<std::tuple<uint32_t, uint32_t, float>> steiner_tree(
        std::span<const uint32_t> terminals,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    /// Arrow C Data Interface export of the CSR arrays. Buffers stay owned by the graph, so the
    /// exported arrays remain valid until this handle is destroyed.
    [[nodiscard]] ArrowCsr export_arrow_csr() const;

    [[nodiscard]] Graph map_edges_kernel_json(
        const std::string& spec_json,
        const std::string& nodes_json = ""
    ) const;

    [[nodiscard]] PropagateResult propagate_json(
        const std::string& spec_json,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    /// One group per internal node ID. Missing probability denotes no dyads.
    [[nodiscard]] SbmFitResult sbm_fit(std::span<const uint32_t> labels, uint32_t group_count,
                                       const std::string& method, TgEngine engine = TG_ENGINE_DEFAULT) const;

    /// Fit an Exponential Random Graph Model (`ERGM`) from JSON `ErgmFitOpts` (`exact_mple`,
    /// Raftery `sampled_mple`, or multi-chain `mcmc_mle`), returning JSON `ErgmFitResult`.
    [[nodiscard]] std::string ergm_fit_json(
        const std::string& opts_json,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    /// Simulate a binary simple `Graph` from an Exponential Random Graph Model via Tie-No-Tie MCMC.
    [[nodiscard]] Graph ergm_simulate_json(
        const std::string& opts_json,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

    /// Evaluate ERGM Goodness-of-Fit diagnostics (`ergm_gof`) from JSON `ErgmGofOpts`, returning JSON `ErgmGofResult`.
    [[nodiscard]] std::string ergm_gof_json(
        const std::string& opts_json,
        TgEngine engine = TG_ENGINE_DEFAULT
    ) const;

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

} // namespace tidegraph

#include <tidegraph/arrow.hpp>
#include <tidegraph/io.hpp>
#include <tidegraph/operators.hpp>

#endif // TIDEGRAPH_GRAPH_HPP
