#ifndef TIDEGRAPH_SBM_HPP
#define TIDEGRAPH_SBM_HPP

#include <tidegraph/arrow_batch.hpp>
#include <tidegraph/error.hpp>
#include <memory>
#include <optional>
#include <string>

namespace tidegraph {

struct SbmPair {
    uint32_t left, right;
    uint64_t possible_dyads, observed_edges;
    std::optional<double> probability; // empty only when no dyads are observable
};

struct SbmFitResult {
    std::vector<uint64_t> group_sizes;
    std::vector<SbmPair> pairs;
    uint64_t possible_dyads{}, observed_edges{};
    std::string execution_json;
};

namespace detail {
template<typename T>
inline std::span<const T> sbm_child(const ArrowBatch& table, size_t index,
                                    std::string_view name, const uint8_t** validity = nullptr) {
    const auto* column = table.array.children[index];
    const auto* field = table.schema.children[index];
    if (!column || !field || column->length != table.array.length || !field->name ||
        name != field->name) {
        throw std::runtime_error("invalid SBM pair column");
    }
    return numeric_values<T>(*column, *field, validity);
}

inline SbmFitResult sbm_fit(const TgGraph* graph, std::span<const uint32_t> labels,
                            uint32_t groups, const std::string& method, TgEngine engine) {
    if (labels.size() > INT64_MAX || method.find('\0') != std::string::npos ||
        engine < TG_ENGINE_DEFAULT || engine > TG_ENGINE_GPU_WGPU) {
        throw std::invalid_argument("invalid SBM options");
    }
    // Rust consumes the descriptor before returning. The caller owns the
    // underlying labels, including when the native fit reports an error.
    ArrowBatch input, pairs;
    const void* buffers[] = {nullptr, labels.data()};
    input.schema.format = "I";
    input.schema.release = [](ArrowSchema* s) { s->release = nullptr; };
    input.array.buffers = buffers;
    input.array.length = static_cast<int64_t>(labels.size());
    input.array.n_buffers = 2;
    input.array.release = [](ArrowArray* a) { a->release = nullptr; };
    NumericColumn<uint64_t> sizes;
    SbmFitResult result;
    char* raw = nullptr;
    check_status(tg_graph_sbm_fit(graph, &input.array, &input.schema, groups, method.c_str(),
        engine, &sizes.array, &sizes.schema, &pairs.array, &pairs.schema,
        &result.possible_dyads, &result.observed_edges, &raw));
    std::unique_ptr<char, decltype(&tg_string_free)> execution(raw, tg_string_free);
    const auto& a = pairs.array;
    const auto& s = pairs.schema;
    if (!raw || !a.release || !s.release || !s.format || std::string_view(s.format) != "+s" ||
        a.n_children != 5 || s.n_children != 5 || !a.children || !s.children || a.offset ||
        a.null_count || a.length < 0 || sizes.array.length != groups) {
        throw std::runtime_error("invalid SBM fit result");
    }
    auto left = sbm_child<uint32_t>(pairs, 0, "left");
    auto right = sbm_child<uint32_t>(pairs, 1, "right");
    auto possible = sbm_child<uint64_t>(pairs, 2, "possible_dyads");
    auto observed = sbm_child<uint64_t>(pairs, 3, "observed_edges");
    const uint8_t* valid = nullptr;
    auto values = sbm_child<double>(pairs, 4, "probability", &valid);
    result.group_sizes = sizes.copy();
    result.execution_json = raw;
    result.pairs.reserve(left.size());
    for (size_t i = 0; i < left.size(); ++i) {
        std::optional<double> p;
        if (!valid || (valid[i / 8] & (1u << (i % 8)))) p = values[i];
        result.pairs.push_back({left[i], right[i], possible[i], observed[i], p});
    }
    return result;
}
} // namespace detail
} // namespace tidegraph
#endif
