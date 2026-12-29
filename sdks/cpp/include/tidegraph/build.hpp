// Top-K similarity builders (`BuildOpts`), `ImplicitGraph`, and programmable `build_from_kernel_json`.
#ifndef TIDEGRAPH_BUILD_HPP
#define TIDEGRAPH_BUILD_HPP

#include <tidegraph/features.hpp>
#include <tidegraph/graph.hpp>

namespace tidegraph {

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

inline Graph FeatureSet::build_jaccard(const BuildOpts& opts) const {
    TgGraph* out = nullptr;
    const auto raw = opts.as_c(0.30f);
    check_status(tg_build_jaccard(ptr_, &raw, opts.engine, &out));
    return Graph(out);
}

inline Graph FeatureSet::build_jaccard() const { return build_jaccard(BuildOpts{}); }

inline Graph FeatureSet::build_minhash(const BuildOpts& opts) const {
    TgGraph* out = nullptr;
    const auto raw = opts.as_c(0.30f);
    check_status(tg_build_minhash(ptr_, &raw, opts.engine, &out));
    return Graph(out);
}

inline Graph FeatureSet::build_minhash() const { return build_minhash(BuildOpts{}); }

inline Graph VectorSet::build_cosine_knn(const BuildOpts& opts) const {
    TgGraph* out = nullptr;
    const auto raw = opts.as_c(0.45f);
    check_status(tg_build_cosine_knn(ptr_, &raw, opts.engine, &out));
    return Graph(out);
}

inline Graph VectorSet::build_cosine_knn() const { return build_cosine_knn(BuildOpts{}); }

inline Graph VectorSet::build_cosine_knn_f16(const BuildOpts& opts) const {
    TgGraph* out = nullptr;
    const auto raw = opts.as_c(0.45f);
    check_status(tg_build_cosine_knn_f16(ptr_, &raw, opts.engine, &out));
    return Graph(out);
}

inline Graph VectorSet::build_cosine_knn_f16() const { return build_cosine_knn_f16(BuildOpts{}); }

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

#endif // TIDEGRAPH_BUILD_HPP
