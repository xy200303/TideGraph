// Analytical, traversal, community, combinatorial, programmable, and statistical `Graph` operators.
#ifndef TIDEGRAPH_OPERATORS_HPP
#define TIDEGRAPH_OPERATORS_HPP

#include <tidegraph/batches.hpp>
#include <tidegraph/graph.hpp>
#include <tidegraph/sbm.hpp>

namespace tidegraph {

struct TriangleStats {
    uint64_t total_triangles{0};
    std::vector<uint64_t> per_node_triangles;
    std::vector<float> local_clustering;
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
struct PropagateResult {
    std::vector<float> states;
    size_t channels{1};
    uint32_t iterations{0};
    float residual_l1{0.0f};
};

inline std::vector<float> Graph::degree_centrality(bool weighted, TgEngine engine) const {
        detail::NumericColumn<float> buf{};
        check_status(tg_graph_degree_centrality(ptr_, weighted, engine, &buf.array, &buf.schema));
        return buf.copy();
}

inline std::vector<float> Graph::eigenvector_centrality(uint32_t max_iters, float tol, TgEngine engine) const {
        detail::NumericColumn<float> scores;
        check_status(tg_graph_eigenvector_centrality(ptr_, max_iters, tol, engine, &scores.array, &scores.schema));
        return scores.copy();
}

inline std::vector<float> Graph::katz_centrality(float alpha, float beta, uint32_t max_iters, float tol, TgEngine engine) const {
        detail::NumericColumn<float> scores;
        check_status(tg_graph_katz_centrality(ptr_, alpha, beta, max_iters, tol, engine, &scores.array, &scores.schema));
        return scores.copy();
}

inline std::vector<float> Graph::pagerank(float alpha, uint32_t max_iters, float tol_l1, TgEngine engine) const {
        detail::NumericColumn<float> scores;
        check_status(tg_graph_pagerank(ptr_, alpha, max_iters, tol_l1, engine, &scores.array, &scores.schema));
        return scores.copy();
}

inline std::vector<float> Graph::ppr(std::span<const uint32_t> seeds, float alpha, uint32_t max_iters, float tol_l1, TgEngine engine) const {
        detail::NumericColumn<float> scores;
        check_status(tg_graph_ppr(ptr_, seeds.data(), seeds.size(), alpha, max_iters, tol_l1, engine, &scores.array, &scores.schema));
        return scores.copy();
}

inline std::pair<std::vector<float>, std::vector<float>> Graph::hits(uint32_t max_iters, float tol, TgEngine engine) const {
        detail::NumericColumn<float> h, a;
        check_status(tg_graph_hits(ptr_, max_iters, tol, engine, &h.array, &h.schema, &a.array, &a.schema));
        return {h.copy(), a.copy()};
}

inline std::vector<float> Graph::betweenness_centrality(size_t k_samples, bool normalized, TgEngine engine) const {
        detail::NumericColumn<float> buf{};
        check_status(tg_graph_betweenness_centrality(ptr_, k_samples, normalized, engine, &buf.array, &buf.schema));
        return buf.copy();
}

inline std::vector<float> Graph::closeness_centrality(size_t k_samples, bool harmonic, TgEngine engine) const {
        detail::NumericColumn<float> buf{};
        check_status(tg_graph_closeness_centrality(ptr_, k_samples, harmonic, engine, &buf.array, &buf.schema));
        return buf.copy();
}

inline std::string Graph::explain_bfs_batches_json(uint32_t source, const BatchOptions& options) const {
        return detail::explain_bfs_batches_json(ptr_, source, options);
}

template<class Visit> inline std::string Graph::bfs_batches(uint32_t source, Visit&& visit, const BatchOptions& options) const {
        return detail::deliver<uint32_t>(std::forward<Visit>(visit), options,
            [&](const TgBatchOptions* opts, TgBatchCursor** out) {
                return tg_graph_bfs_open(ptr_, source, options.engine, opts, out);
            });
}

inline std::string Graph::explain_wcc_batches_json(const BatchOptions& options) const {
        return detail::explain_wcc_batches_json(ptr_, options);
}

template<class Visit> inline std::string Graph::wcc_batches(Visit&& visit, const BatchOptions& options) const {
        return detail::deliver<uint32_t>(std::forward<Visit>(visit), options,
            [&](const TgBatchOptions* opts, TgBatchCursor** out) {
                return tg_graph_wcc_open(ptr_, options.engine, opts, out);
            });
}

inline std::string Graph::explain_pagerank_batches_json(const PageRankParams& params, const BatchOptions& options) const {
        return detail::explain_pagerank_batches_json(ptr_, params, options);
}

template<class Visit> inline std::string Graph::pagerank_batches(Visit&& visit, const PageRankParams& params, const BatchOptions& options) const {
        return detail::deliver<float>(std::forward<Visit>(visit), options,
            [&](const TgBatchOptions* opts, TgBatchCursor** out) {
                return tg_graph_pagerank_open(ptr_, params.alpha, params.max_iters, params.tol_l1,
                                              options.engine, opts, out);
            });
}

inline std::vector<uint32_t> Graph::bfs(uint32_t source, TgEngine engine) const {
        detail::NumericColumn<uint32_t> buf{};
        check_status(tg_graph_bfs(ptr_, source, engine, &buf.array, &buf.schema));
        return buf.copy();
}

inline std::vector<float> Graph::sssp(uint32_t source, float delta, TgEngine engine) const {
        detail::NumericColumn<float> buf{};
        check_status(tg_graph_sssp(ptr_, source, delta, engine, &buf.array, &buf.schema));
        return buf.copy();
}

inline std::vector<uint32_t> Graph::wcc(TgEngine engine) const {
        detail::NumericColumn<uint32_t> buf{};
        check_status(tg_graph_wcc(ptr_, engine, &buf.array, &buf.schema));
        return buf.copy();
}

inline std::vector<uint32_t> Graph::scc(TgEngine engine) const {
        detail::NumericColumn<uint32_t> buf{};
        check_status(tg_graph_scc(ptr_, engine, &buf.array, &buf.schema));
        return buf.copy();
}

inline std::vector<uint32_t> Graph::toposort(TgEngine engine) const {
        detail::NumericColumn<uint32_t> buf{};
        check_status(tg_graph_toposort(ptr_, engine, &buf.array, &buf.schema));
        return buf.copy();
}

inline std::pair<std::vector<uint32_t>, double> Graph::leiden(float resolution, TgEngine engine) const {
        detail::NumericColumn<uint32_t> buf{};
        size_t num_comm = 0;
        double q = 0.0;
        check_status(tg_graph_leiden(ptr_, resolution, engine, &buf.array, &buf.schema, &num_comm, &q));
        return {buf.copy(), q};
}

inline std::vector<uint32_t> Graph::lpa(uint32_t max_iters, TgEngine engine) const {
        detail::NumericColumn<uint32_t> buf{};
        size_t num_comm = 0;
        check_status(tg_graph_lpa(ptr_, max_iters, engine, &buf.array, &buf.schema, &num_comm));
        return buf.copy();
}

inline std::vector<uint32_t> Graph::k_core(TgEngine engine) const {
        detail::NumericColumn<uint32_t> buf{};
        check_status(tg_graph_k_core(ptr_, engine, &buf.array, &buf.schema));
        return buf.copy();
}

inline TriangleStats Graph::triangles(TgEngine engine) const {
        uint64_t total = 0;
        detail::NumericColumn<uint64_t> u64_buf{};
        detail::NumericColumn<float> f32_buf{};
        check_status(tg_graph_triangles(ptr_, engine, &total, &u64_buf.array, &u64_buf.schema, &f32_buf.array, &f32_buf.schema));
        auto per_node = u64_buf.copy();
        return TriangleStats{total, std::move(per_node), f32_buf.copy()};
}

inline std::pair<std::vector<uint32_t>, double> Graph::louvain(float resolution, TgEngine engine) const {
        detail::NumericColumn<uint32_t> labels{};
        size_t num_communities = 0;
        double modularity = 0.0;
        check_status(
            tg_graph_louvain(ptr_, resolution, engine, &labels.array, &labels.schema, &num_communities, &modularity));
        return {labels.copy(), modularity};
}

inline std::vector<uint32_t> Graph::bfs_roaring(uint32_t source, std::span<const uint8_t> roaring_bytes) const {
        detail::NumericColumn<uint32_t> buf{};
        check_status(tg_graph_bfs_roaring(
            ptr_, source, roaring_bytes.data(), roaring_bytes.size(), &buf.array, &buf.schema
        ));
        return buf.copy();
}

inline std::vector<float> Graph::pagerank_roaring(std::span<const uint8_t> roaring_bytes, float alpha, uint32_t max_iters, float tol_l1) const {
        detail::NumericColumn<float> scores;
        check_status(tg_graph_pagerank_roaring(
            ptr_, alpha, max_iters, tol_l1, roaring_bytes.data(), roaring_bytes.size(), &scores.array, &scores.schema
        ));
        return scores.copy();
}

inline std::vector<float> Graph::ppr_roaring(std::span<const uint32_t> seeds, std::span<const uint8_t> roaring_bytes, float alpha, uint32_t max_iters, float tol_l1) const {
        detail::NumericColumn<float> scores;
        check_status(tg_graph_ppr_roaring(
            ptr_, seeds.data(), seeds.size(), alpha, max_iters, tol_l1,
            roaring_bytes.data(), roaring_bytes.size(), &scores.array, &scores.schema
        ));
        return scores.copy();
}

inline std::pair<std::vector<uint32_t>, double> Graph::leiden_roaring(std::span<const uint8_t> roaring_bytes, float resolution) const {
        detail::NumericColumn<uint32_t> buf{};
        size_t num_comm = 0;
        double q = 0.0;
        check_status(tg_graph_leiden_roaring(
            ptr_, resolution, roaring_bytes.data(), roaring_bytes.size(), &buf.array, &buf.schema, &num_comm, &q
        ));
        return {buf.copy(), q};
}

inline std::string Graph::explain_mst_json(TgEngine engine, const char* algorithm) const {
        char* raw = nullptr;
        check_status(tg_graph_explain_mst_json(ptr_, engine, algorithm, &raw));
        const std::unique_ptr<char, decltype(&tg_string_free)> owner(raw, &tg_string_free);
        return std::string(raw);
}

inline std::vector<std::tuple<uint32_t, uint32_t, float>> Graph::mst(TgEngine engine, const char* algorithm, std::string* execution_json) const {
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

inline AStarResult Graph::astar(uint32_t source, uint32_t target, TgEngine engine) const {
        AStarResult result;
        detail::NumericColumn<uint32_t> path{};
        check_status(
            tg_graph_astar(ptr_, source, target, engine, &result.found, &result.distance, &path.array, &path.schema));
        result.path = path.copy();
        return result;
}

inline std::vector<uint32_t> Graph::articulation_points(TgEngine engine) const {
        detail::NumericColumn<uint32_t> buf{};
        check_status(tg_graph_articulation_points(ptr_, engine, &buf.array, &buf.schema));
        return buf.copy();
}

inline std::vector<std::pair<uint32_t, uint32_t>> Graph::bridges(TgEngine engine) const {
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

inline std::vector<float> Graph::harmonic_centrality(size_t k_samples, TgEngine engine) const {
        detail::NumericColumn<float> buf{};
        check_status(tg_graph_harmonic_centrality(ptr_, k_samples, engine, &buf.array, &buf.schema));
        return buf.copy();
}

inline std::vector<float> Graph::clustering_coefficient(TgEngine engine) const {
        detail::NumericColumn<float> buf{};
        check_status(tg_graph_clustering_coefficient(ptr_, engine, &buf.array, &buf.schema));
        return buf.copy();
}

inline BellmanFordResult Graph::bellman_ford(uint32_t source, TgEngine engine) const {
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

inline std::vector<ShortestPath> Graph::k_shortest_paths(uint32_t source, uint32_t target, size_t k, TgEngine engine) const {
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

inline std::optional<std::vector<uint32_t>> Graph::find_cycle(std::optional<uint32_t> source, TgEngine engine) const {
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

inline MaxFlowResult Graph::max_flow(uint32_t source, uint32_t sink, TgEngine engine) const {
        MaxFlowResult res;
        detail::NumericColumn<uint8_t> part{};
        check_status(tg_graph_max_flow(ptr_, source, sink, engine, &res.max_flow, &part.array, &part.schema));
        res.source_partition = part.copy();
        return res;
}

inline KTrussResult Graph::k_truss(TgEngine engine) const {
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

inline ColoringResult Graph::greedy_coloring(TgEngine engine) const {
        ColoringResult res;
        detail::NumericColumn<uint32_t> cols{};
        check_status(tg_graph_greedy_coloring(ptr_, engine, &res.num_colors, &cols.array, &cols.schema));
        res.colors = cols.copy();
        return res;
}

inline std::vector<float> Graph::link_prediction(std::span<const uint32_t> src_ids, std::span<const uint32_t> dst_ids, TgLinkPredictionMetric metric, TgEngine engine) const {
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

inline MatchingResult Graph::max_weight_matching(bool max_cardinality, TgEngine engine) const {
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

inline std::vector<std::tuple<uint32_t, uint32_t, float>> Graph::steiner_tree(std::span<const uint32_t> terminals, TgEngine engine) const {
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

inline Graph Graph::map_edges_kernel_json(const std::string& spec_json, const std::string& nodes_json) const {
        TgGraph* out = nullptr;
        const char* nj = nodes_json.empty() ? nullptr : nodes_json.c_str();
        check_status(tg_graph_map_edges_kernel_json(ptr_, nj, spec_json.c_str(), &out));
        return Graph(out);
}

inline PropagateResult Graph::propagate_json(const std::string& spec_json, TgEngine engine) const {
        detail::NumericColumn<float> states{};
        size_t channels = 1;
        uint32_t iters = 0;
        float res = 0.0f;
        check_status(tg_graph_propagate_json(
            ptr_, spec_json.c_str(), engine, &states.array, &states.schema, &channels, &iters, &res
        ));
        return PropagateResult{states.copy(), channels, iters, res};
}

inline SbmFitResult Graph::sbm_fit(std::span<const uint32_t> labels, uint32_t group_count, const std::string& method, TgEngine engine) const {
        return detail::sbm_fit(ptr_, labels, group_count, method, engine);
}

inline std::string Graph::ergm_fit_json(const std::string& opts_json, TgEngine engine) const {
        char* raw_json = nullptr;
        check_status(tg_graph_ergm_fit_json(ptr_, opts_json.c_str(), engine, &raw_json));
        if (raw_json == nullptr) return "{}";
        std::string out(raw_json);
        tg_string_free(raw_json);
        return out;
}

inline Graph Graph::ergm_simulate_json(const std::string& opts_json, TgEngine engine) const {
        TgGraph* out = nullptr;
        check_status(tg_graph_ergm_simulate_json(ptr_, opts_json.c_str(), engine, &out));
        return Graph(out);
}

inline std::string Graph::ergm_gof_json(const std::string& opts_json, TgEngine engine) const {
        char* raw_json = nullptr;
        check_status(tg_graph_ergm_gof_json(ptr_, opts_json.c_str(), engine, &raw_json));
        if (raw_json == nullptr) return "{}";
        std::string out(raw_json);
        tg_string_free(raw_json);
        return out;
}

} // namespace tidegraph

#endif // TIDEGRAPH_OPERATORS_HPP
