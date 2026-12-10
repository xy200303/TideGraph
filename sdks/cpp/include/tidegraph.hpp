// C++20 single-header RAII wrapper around `tidegraph.h`.
// Strictly a thin resource-lifecycle and span-view wrapper; zero compute logic duplicated.

#ifndef TIDEGRAPH_HPP
#define TIDEGRAPH_HPP

#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../../include/tidegraph.h"

namespace tidegraph {

class TideGraphError : public std::runtime_error {
public:
    explicit TideGraphError(TgStatus status, const char* msg)
        : std::runtime_error(msg ? msg : "unknown TideGraph FFI error"), status_(status) {}

    [[nodiscard]] TgStatus status() const noexcept { return status_; }

private:
    TgStatus status_;
};

inline void check_status(TgStatus st) {
    if (st != TG_STATUS_OK) {
        throw TideGraphError(st, tg_last_error_message());
    }
}

class SimGraph {
public:
    explicit SimGraph(TgSimGraph* raw) noexcept : ptr_(raw) { refresh_views(); }
    ~SimGraph() { tg_sim_graph_free(ptr_); }

    SimGraph(const SimGraph&) = delete;
    SimGraph& operator=(const SimGraph&) = delete;

    SimGraph(SimGraph&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          num_nodes_(other.num_nodes_),
          num_edges_(other.num_edges_),
          indptr_(other.indptr_),
          indices_(other.indices_),
          weights_(other.weights_) {}

    SimGraph& operator=(SimGraph&& other) noexcept {
        if (this != &other) {
            tg_sim_graph_free(ptr_);
            ptr_ = std::exchange(other.ptr_, nullptr);
            num_nodes_ = other.num_nodes_;
            num_edges_ = other.num_edges_;
            indptr_ = other.indptr_;
            indices_ = other.indices_;
            weights_ = other.weights_;
        }
        return *this;
    }

    [[nodiscard]] size_t num_nodes() const noexcept { return num_nodes_; }
    [[nodiscard]] size_t num_edges() const noexcept { return num_edges_; }
    [[nodiscard]] std::span<const int64_t> as_indptr() const noexcept { return indptr_; }
    [[nodiscard]] std::span<const uint32_t> as_indices() const noexcept { return indices_; }
    [[nodiscard]] std::span<const float> as_weights() const noexcept { return weights_; }
    [[nodiscard]] const TgSimGraph* raw() const noexcept { return ptr_; }

    void save_graphar(const std::string& root_dir, size_t chunk_nodes) const {
        check_status(tg_save_graphar(ptr_, root_dir.c_str(), chunk_nodes));
    }

    void to_csv(const std::string& csv_path, size_t max_edges) const {
        check_status(tg_sim_graph_to_csv(ptr_, csv_path.c_str(), max_edges));
    }

private:
    void refresh_views() {
        if (!ptr_) return;
        const int64_t* ip = nullptr;
        const uint32_t* id = nullptr;
        const float* wt = nullptr;
        check_status(tg_sim_graph_as_raw_csr(ptr_, &num_nodes_, &num_edges_, &ip, &id, &wt));
        indptr_ = std::span<const int64_t>(ip, num_nodes_ + 1);
        indices_ = std::span<const uint32_t>(id, num_edges_);
        weights_ = std::span<const float>(wt, num_edges_);
    }

    TgSimGraph* ptr_{nullptr};
    size_t num_nodes_{0};
    size_t num_edges_{0};
    std::span<const int64_t> indptr_{};
    std::span<const uint32_t> indices_{};
    std::span<const float> weights_{};
};

class BipartiteSet {
public:
    explicit BipartiteSet(TgBipartite* raw) noexcept : ptr_(raw) {}
    ~BipartiteSet() { tg_bipartite_free(ptr_); }

    BipartiteSet(const BipartiteSet&) = delete;
    BipartiteSet& operator=(const BipartiteSet&) = delete;
    BipartiteSet(BipartiteSet&& other) noexcept : ptr_(std::exchange(other.ptr_, nullptr)) {}
    BipartiteSet& operator=(BipartiteSet&& other) noexcept {
        if (this != &other) {
            tg_bipartite_free(ptr_);
            ptr_ = std::exchange(other.ptr_, nullptr);
        }
        return *this;
    }

    [[nodiscard]] std::pair<size_t, size_t> dimensions() const {
        size_t n = 0, m = 0;
        check_status(tg_bipartite_dimensions(ptr_, &n, &m));
        return {n, m};
    }

    [[nodiscard]] const TgBipartite* raw() const noexcept { return ptr_; }

private:
    TgBipartite* ptr_{nullptr};
};

class Context {
public:
    explicit Context(
        TgDevice device = TG_DEVICE_AUTO,
        size_t tile_nodes = 250000,
        uint64_t max_net_bw_bps = 150ULL * 1024ULL * 1024ULL,
        const std::string& work_dir = ""
    ) {
        const char* wd = work_dir.empty() ? nullptr : work_dir.c_str();
        check_status(tg_context_new(device, tile_nodes, max_net_bw_bps, wd, &ptr_));
    }

    ~Context() { tg_context_free(ptr_); }

    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    Context(Context&& other) noexcept : ptr_(std::exchange(other.ptr_, nullptr)) {}
    Context& operator=(Context&& other) noexcept {
        if (this != &other) {
            tg_context_free(ptr_);
            ptr_ = std::exchange(other.ptr_, nullptr);
        }
        return *this;
    }

    [[nodiscard]] BipartiteSet encode_bipartite_csr(
        size_t num_nodes,
        std::span<const int64_t> indptr,
        std::span<const uint32_t> indices,
        bool weighted_idf = true
    ) const {
        TgBipartite* out = nullptr;
        check_status(tg_encode_bipartite_csr(
            ptr_, num_nodes, indptr.data(), indptr.size(),
            indices.data(), indices.size(), weighted_idf, &out
        ));
        return BipartiteSet(out);
    }

    [[nodiscard]] SimGraph build_jaccard_graph(
        const BipartiteSet& bi,
        size_t top_k = 50,
        float threshold_tau = 0.3f,
        TgSimilarityMode mode = TG_SIMILARITY_MODE_EXACT,
        const std::string& save_graphar_dir = ""
    ) const {
        TgSimGraph* out = nullptr;
        const char* save_c = save_graphar_dir.empty() ? nullptr : save_graphar_dir.c_str();
        check_status(tg_build_jaccard_graph(
            ptr_, bi.raw(), top_k, threshold_tau, mode, save_c, &out
        ));
        return SimGraph(out);
    }

    [[nodiscard]] SimGraph load_edges_csv(
        const std::string& csv_path,
        bool has_header = true,
        char delimiter = ',',
        bool directed = false
    ) const {
        TgSimGraph* out = nullptr;
        check_status(tg_load_edges_csv(
            csv_path.c_str(), has_header, static_cast<uint8_t>(delimiter), directed, &out
        ));
        return SimGraph(out);
    }

    [[nodiscard]] BipartiteSet load_entity_sets_csv(
        const std::string& csv_path,
        bool has_header = true,
        char delimiter = ',',
        char item_sep = '|',
        bool weighted_idf = true
    ) const {
        TgBipartite* out = nullptr;
        check_status(tg_load_entity_sets_csv(
            csv_path.c_str(), has_header, static_cast<uint8_t>(delimiter),
            static_cast<uint8_t>(item_sep), weighted_idf, &out
        ));
        return BipartiteSet(out);
    }

    [[nodiscard]] std::vector<uint32_t> compute_leiden(
        const SimGraph& graph,
        float resolution = 1.0f
    ) const {
        TgU32Buffer buf{};
        size_t num_comm = 0;
        double q = 0.0;
        check_status(tg_compute_leiden(ptr_, graph.raw(), resolution, &buf, &num_comm, &q));
        std::vector<uint32_t> out(buf.data, buf.data + buf.len);
        tg_u32_buffer_free(buf);
        return out;
    }

private:
    TgContext* ptr_{nullptr};
};

} // namespace tidegraph

#endif // TIDEGRAPH_HPP
