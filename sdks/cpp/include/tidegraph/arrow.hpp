// Zero-copy Arrow C Data Interface CSR export (`ArrowCsr`) and Arrow batch/stream imports.
#ifndef TIDEGRAPH_ARROW_HPP
#define TIDEGRAPH_ARROW_HPP

#include <tidegraph/arrow_batch.hpp>
#include <tidegraph/arrow_options.hpp>
#include <tidegraph/graph.hpp>

namespace tidegraph {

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

inline ArrowCsr Graph::export_arrow_csr() const {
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

[[nodiscard]] inline std::string preflight_arrow_json(
    ArrowArray* batch, const ArrowSchema* schema, const ArrowEdgeOpts& opts = {},
    const std::string& target_op = {}, const std::string& algorithm = {}
) {
    if (target_op.find('\0') != std::string::npos || algorithm.find('\0') != std::string::npos)
        throw std::invalid_argument("embedded NUL in preflight target");
    auto options = detail::arrow_options(opts);
    char* raw = nullptr;
    check_status(tg_preflight_arrow_for_json(batch, schema, &options, target_op.c_str(), algorithm.c_str(), &raw));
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

} // namespace tidegraph

#endif // TIDEGRAPH_ARROW_HPP
