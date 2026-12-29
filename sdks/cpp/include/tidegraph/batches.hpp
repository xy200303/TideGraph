#ifndef TIDEGRAPH_BATCHES_HPP
#define TIDEGRAPH_BATCHES_HPP

#include <tidegraph/arrow_batch.hpp>
#include <tidegraph/error.hpp>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <type_traits>

namespace tidegraph {

struct PageRankParams {
    float alpha{0.85F};
    uint32_t max_iters{50};
    float tol_l1{1e-6F};
};

struct BatchOptions {
    TgEngine engine{TG_ENGINE_DEFAULT};
    std::optional<size_t> host_limit_bytes;
    std::optional<size_t> scratch_limit_bytes;
    std::optional<size_t> chunk_cache_limit_bytes;
    std::string scratch_dir;
    std::stop_token cancellation;
};

namespace detail {

inline TgBatchOptions batch_options(const BatchOptions& opts) {
    TgBatchOptions native = TG_BATCH_OPTIONS_INIT;
    if (opts.host_limit_bytes) {
        native.flags |= TG_BATCH_HOST_LIMIT;
        native.host_limit_bytes = *opts.host_limit_bytes;
    }
    if (opts.scratch_limit_bytes) {
        native.flags |= TG_BATCH_SCRATCH_LIMIT;
        native.scratch_limit_bytes = *opts.scratch_limit_bytes;
    }
    if (opts.chunk_cache_limit_bytes) {
        native.flags |= TG_BATCH_CACHE_LIMIT;
        native.chunk_cache_limit_bytes = *opts.chunk_cache_limit_bytes;
    }
    if (opts.scratch_dir.find('\0') != std::string::npos) {
        throw Error(TG_STATUS_INVALID_ARGUMENT, "embedded NUL in scratch_dir");
    }
    native.scratch_dir = opts.scratch_dir.empty() ? nullptr : opts.scratch_dir.c_str();
    return native;
}

inline std::string explain_bfs_batches_json(
    const TgGraph* graph, uint32_t source, const BatchOptions& opts
) {
    const auto native = batch_options(opts);
    char* raw = nullptr;
    check_status(tg_graph_explain_bfs_batches_json(graph, source, opts.engine, &native, &raw));
    const std::unique_ptr<char, decltype(&tg_string_free)> owner(raw, &tg_string_free);
    return std::string(raw);
}

inline std::string explain_wcc_batches_json(
    const TgGraph* graph, const BatchOptions& opts
) {
    const auto native = batch_options(opts);
    char* raw = nullptr;
    check_status(tg_graph_explain_wcc_batches_json(graph, opts.engine, &native, &raw));
    const std::unique_ptr<char, decltype(&tg_string_free)> owner(raw, &tg_string_free);
    return std::string(raw);
}

inline std::string explain_pagerank_batches_json(
    const TgGraph* graph, const PageRankParams& params, const BatchOptions& opts
) {
    const auto native = batch_options(opts);
    char* raw = nullptr;
    check_status(tg_graph_explain_pagerank_batches_json(
        graph, params.alpha, params.max_iters, params.tol_l1, opts.engine, &native, &raw));
    const std::unique_ptr<char, decltype(&tg_string_free)> owner(raw, &tg_string_free);
    return std::string(raw);
}

template<class T, class Visit, class Open>
std::string deliver(Visit&& visit, const BatchOptions& opts, Open open) {
    static_assert(std::is_void_v<std::invoke_result_t<Visit&, size_t, std::span<const T>>>,
                  "The visitor must return void. Throw to stop delivery.");
    static_assert(std::is_same_v<T, uint32_t> || std::is_same_v<T, float>);
    constexpr auto format = std::is_same_v<T, uint32_t> ? "I" : "f";
    auto native = batch_options(opts);
    TgCancellation* token = nullptr;
    if (opts.cancellation.stop_possible()) check_status(tg_cancellation_new(&token));
    // Destruction unregisters the callback before freeing its native token.
    const std::unique_ptr<TgCancellation, decltype(&tg_cancellation_free)> signal(token, &tg_cancellation_free);
    const std::stop_callback on_stop(opts.cancellation, [token]() noexcept { (void)tg_cancel(token); });
    native.cancellation = token;
    TgBatchCursor* raw = nullptr;
    check_status(open(&native, &raw));
    const std::unique_ptr<TgBatchCursor, decltype(&tg_batch_free)> cursor(raw, &tg_batch_free);
    for (;;) {
        ArrowBatch batch;
        size_t first = 0;
        check_status(tg_batch_next(raw, &first, &batch.array, &batch.schema));
        const auto& a = batch.array;
        if (!a.release) break;
        if (!batch.schema.format || std::string_view(batch.schema.format) != format ||
            a.length <= 0 || a.offset != 0 || a.null_count != 0 || a.n_buffers != 2 ||
            !a.buffers || !a.buffers[1]) {
            throw Error(TG_STATUS_RUNTIME_ERROR, "invalid numeric Arrow batch");
        }
        const auto* values = static_cast<const T*>(a.buffers[1]);
        std::invoke(visit, first, std::span<const T>(values, static_cast<size_t>(a.length)));
    }
    char* json = nullptr;
    check_status(tg_batch_report_json(raw, &json));
    const std::unique_ptr<char, decltype(&tg_string_free)> owner(json, &tg_string_free);
    return std::string(json);
}

} // namespace detail
} // namespace tidegraph
#endif
