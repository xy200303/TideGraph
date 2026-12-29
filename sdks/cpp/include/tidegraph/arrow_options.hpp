#ifndef TIDEGRAPH_ARROW_OPTIONS_HPP
#define TIDEGRAPH_ARROW_OPTIONS_HPP

#include <tidegraph.h>
#include <tidegraph/error.hpp>
#include <optional>
#include <string>

namespace tidegraph {

struct ArrowEdgeOpts {
    bool directed = true;
    bool retain_extra_properties = true;
    std::string src_col = "src", dst_col = "dst", weight_col, timestamp_col;
    std::string edge_type_col, edge_seq_id_col;
    size_t num_nodes_hint = 0, chunk_nodes = 0;
    std::string cache_dir, mode = "auto";
    std::optional<size_t> host_limit_bytes, scratch_limit_bytes;
};

namespace detail {
inline const char* checked_string(const std::string& value) {
    if (value.find('\0') != std::string::npos)
        throw Error(TG_STATUS_INVALID_ARGUMENT, "embedded NUL in TG argument");
    return value.c_str();
}

inline TgArrowEdgeOptions arrow_options(const ArrowEdgeOpts& opts) {
    TgArrowEdgeOptions out = TG_ARROW_EDGE_OPTIONS_INIT;
    out.directed = opts.directed;
    out.retain_extra_properties = opts.retain_extra_properties;
    out.src_col = checked_string(opts.src_col);
    out.dst_col = checked_string(opts.dst_col);
    out.weight_col = checked_string(opts.weight_col);
    out.timestamp_col = checked_string(opts.timestamp_col);
    out.edge_type_col = checked_string(opts.edge_type_col);
    out.edge_seq_id_col = checked_string(opts.edge_seq_id_col);
    out.chunk_nodes = opts.chunk_nodes;
    out.num_nodes_hint = opts.num_nodes_hint;
    out.cache_dir = checked_string(opts.cache_dir);
    out.mode = checked_string(opts.mode);
    if (opts.host_limit_bytes) out.flags |= TG_IMPORT_HOST_LIMIT;
    if (opts.scratch_limit_bytes) out.flags |= TG_IMPORT_SCRATCH_LIMIT;
    out.host_limit_bytes = opts.host_limit_bytes.value_or(0);
    out.scratch_limit_bytes = opts.scratch_limit_bytes.value_or(0);
    return out;
}
} // namespace detail

} // namespace tidegraph
#endif
