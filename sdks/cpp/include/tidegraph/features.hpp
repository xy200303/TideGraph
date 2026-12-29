// Sparse `FeatureSet`, dense `VectorSet`, and feature/vector loaders.
#ifndef TIDEGRAPH_FEATURES_HPP
#define TIDEGRAPH_FEATURES_HPP

#include <tidegraph/graph.hpp>

namespace tidegraph {

struct BuildOpts;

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

    [[nodiscard]] Graph build_jaccard() const;
    [[nodiscard]] Graph build_jaccard(const BuildOpts& opts) const;
    [[nodiscard]] Graph build_minhash() const;
    [[nodiscard]] Graph build_minhash(const BuildOpts& opts) const;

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
        return {ns.copy(), fs.copy()};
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

    [[nodiscard]] Graph build_cosine_knn() const;
    [[nodiscard]] Graph build_cosine_knn(const BuildOpts& opts) const;
    [[nodiscard]] Graph build_cosine_knn_f16() const;
    [[nodiscard]] Graph build_cosine_knn_f16(const BuildOpts& opts) const;

    [[nodiscard]] const TgVectorSet* raw() const noexcept { return ptr_; }

private:
    TgVectorSet* ptr_{nullptr};
};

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

[[nodiscard]] inline VectorSet load_vectors_pg(
    const std::string& dsn,
    const std::string& query
) {
    TgVectorSet* out = nullptr;
    check_status(tg_load_vectors_pg(dsn.c_str(), query.c_str(), &out, nullptr, nullptr));
    return VectorSet(out);
}

} // namespace tidegraph

#include <tidegraph/build.hpp>

#endif // TIDEGRAPH_FEATURES_HPP
