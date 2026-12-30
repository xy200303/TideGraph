// Free-standing topology importers, preflight helpers, and exporters (`tidegraph::import_*`, `tidegraph::export_*`).
#ifndef TIDEGRAPH_IO_HPP
#define TIDEGRAPH_IO_HPP

#include <tidegraph/graph.hpp>

namespace tidegraph {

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
    const std::string& csv_path, const CsvEdgeOpts& opts = {},
    const std::string& target_op = {}, const std::string& algorithm = {}
) {
    if (target_op.find('\0') != std::string::npos || algorithm.find('\0') != std::string::npos)
        throw std::invalid_argument("embedded NUL in preflight target");
    const auto c_opts = detail::csv_options(opts);
    char* raw = nullptr;
    check_status(tg_preflight_csv_for_json(csv_path.c_str(), &c_opts, target_op.c_str(), algorithm.c_str(), &raw));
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
    const std::string& path, const std::string& format, const CatalogOpts& opts = {},
    const std::string& target_op = {}, const std::string& algorithm = {}
) {
    if (target_op.find('\0') != std::string::npos || algorithm.find('\0') != std::string::npos)
        throw std::invalid_argument("embedded NUL in preflight target");
    const auto options = detail::catalog_options(opts);
    char* raw = nullptr;
    check_status(tg_preflight_catalog_for_json(path.c_str(), format.c_str(), &options, target_op.c_str(), algorithm.c_str(), &raw));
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
    uint32_t explain_timeout_ms = 0,
    const std::string& target_op = {}, const std::string& algorithm = {}
) {
    if (target_op.find('\0') != std::string::npos || algorithm.find('\0') != std::string::npos)
        throw std::invalid_argument("embedded NUL in preflight target");
    const auto options = detail::pg_options(opts);
    char* out = nullptr;
    check_status(tg_preflight_pg_for_json(dsn.c_str(), query.c_str(), &options, explain_timeout_ms, target_op.c_str(), algorithm.c_str(), &out));
    const std::unique_ptr<char, decltype(&tg_string_free)> owner(out, &tg_string_free);
    return out ? std::string{out} : std::string{};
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

} // namespace tidegraph

#endif // TIDEGRAPH_IO_HPP
