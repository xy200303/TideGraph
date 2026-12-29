// Engine selection, cluster attachment, version queries, and portable RoaringBitmap codecs.
#ifndef TIDEGRAPH_HANDLE_HPP
#define TIDEGRAPH_HANDLE_HPP

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <tidegraph.h>
#include <tidegraph/error.hpp>
#include <tidegraph/arrow_batch.hpp>

namespace tidegraph {

inline void set_engine(TgEngine engine) {
    check_status(tg_set_engine(engine));
}

inline void set_engine_name(const std::string& engine_name) {
    check_status(tg_set_engine_name(engine_name.c_str()));
}

[[nodiscard]] inline std::string current_engine_name() {
    char* raw = nullptr;
    check_status(tg_current_engine_name(&raw));
    std::string out = raw != nullptr ? std::string{raw} : std::string{};
    tg_string_free(raw);
    return out;
}

[[nodiscard]] inline std::string list_backends_json() {
    char* raw = nullptr;
    check_status(tg_list_backends_json(&raw));
    std::string out = raw != nullptr ? std::string{raw} : std::string{};
    tg_string_free(raw);
    return out;
}

inline void connect_cluster(
    const std::vector<std::string>& peers,
    const std::string& cluster_name = "distributed"
) {
    std::vector<const char*> ptrs;
    ptrs.reserve(peers.size());
    for (const auto& p : peers) {
        ptrs.push_back(p.c_str());
    }
    check_status(tg_connect_cluster(
        ptrs.empty() ? nullptr : ptrs.data(),
        ptrs.size(),
        cluster_name.empty() ? nullptr : cluster_name.c_str()
    ));
}

inline void reset_engine() noexcept {
    tg_reset_engine();
}

/// Version of the linked native library, as reported by the C ABI.
[[nodiscard]] inline std::string_view version() noexcept {
    const char* raw = tg_version_string();
    return raw != nullptr ? std::string_view{raw} : std::string_view{};
}

[[nodiscard]] inline bool has_postgres_backend() noexcept {
    return tg_has_postgres_backend();
}

[[nodiscard]] inline bool has_redb_backend() noexcept {
    return tg_has_redb_backend();
}

[[nodiscard]] inline bool has_object_store_backend() noexcept {
    return tg_has_object_store_backend();
}

[[nodiscard]] inline std::vector<uint8_t> encode_roaring(std::span<const uint32_t> nodes) {
    TgByteBuffer buf{};
    check_status(tg_encode_roaring(nodes.empty() ? nullptr : nodes.data(), nodes.size(), &buf));
    std::vector<uint8_t> out(buf.data, buf.data + buf.len);
    tg_byte_buffer_free(buf);
    return out;
}

[[nodiscard]] inline std::vector<uint32_t> decode_roaring(std::span<const uint8_t> roaring_bytes) {
    detail::NumericColumn<uint32_t> buf{};
    check_status(tg_decode_roaring(
        roaring_bytes.empty() ? nullptr : roaring_bytes.data(), roaring_bytes.size(), &buf.array, &buf.schema
    ));
    auto out = buf.copy();
    return out;
}

} // namespace tidegraph

#endif // TIDEGRAPH_HANDLE_HPP
