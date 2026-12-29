#ifndef TIDEGRAPH_ARROW_BATCH_HPP
#define TIDEGRAPH_ARROW_BATCH_HPP

#include <tidegraph.h>
#include <cstdint>
#include <span>
#include <type_traits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace tidegraph::detail {

// A schema and array have independent release callbacks. Never copy their slots.
struct ArrowBatch {
    ArrowArray array{};
    ArrowSchema schema{};

    ArrowBatch() = default;
    ArrowBatch(const ArrowBatch&) = delete;
    ArrowBatch& operator=(const ArrowBatch&) = delete;

    ~ArrowBatch() noexcept {
        if (array.release) array.release(&array);
        if (schema.release) schema.release(&schema);
    }
};

template <typename T>
inline std::span<const T> numeric_values(const ArrowArray& a, const ArrowSchema& s,
                                         const uint8_t** validity = nullptr) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, uint32_t> ||
                  std::is_same_v<T, uint64_t> || std::is_same_v<T, uint8_t>);
    constexpr auto format = std::is_same_v<T, double> ? "g" :
                            std::is_same_v<T, float> ? "f" : std::is_same_v<T, uint32_t> ? "I"
                            : std::is_same_v<T, uint64_t> ? "L" : "C";
    if (!a.release || !s.release || !s.format || std::string_view(s.format) != format ||
        a.length < 0 || static_cast<uint64_t>(a.length) > SIZE_MAX / sizeof(T) ||
        a.offset || a.null_count < 0 || a.null_count > a.length ||
        a.n_buffers != 2 || !a.buffers || (a.null_count && (!validity || !a.buffers[0])) || a.n_children ||
        s.n_children || a.dictionary || s.dictionary || (a.length && !a.buffers[1])) {
        throw std::runtime_error("invalid TideGraph numeric Arrow column");
    }
    if (validity) *validity = static_cast<const uint8_t*>(a.buffers[0]);
    if (!a.length) return {};
    return {static_cast<const T*>(a.buffers[1]), static_cast<size_t>(a.length)};
}

template <typename T>
inline std::span<const T> numeric_values(const ArrowBatch& batch) {
    return numeric_values<T>(batch.array, batch.schema);
}

template <typename T>
struct NumericColumn : ArrowBatch {
    std::span<const T> values() const { return numeric_values<T>(*this); }
    std::vector<T> copy() const {
        auto view = values();
        if (view.empty()) return {};
        return {view.begin(), view.end()};
    }
};

} // namespace tidegraph::detail
#endif
