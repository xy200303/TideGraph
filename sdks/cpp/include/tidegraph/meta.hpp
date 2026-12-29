// Embedded `redb` ACID node dictionary and watermark store (`tidegraph::MetaStore`).
#ifndef TIDEGRAPH_META_HPP
#define TIDEGRAPH_META_HPP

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

class MetaStore {
public:
    explicit MetaStore(TgMetaStore* raw) noexcept : ptr_(raw) {}
    ~MetaStore() { tg_meta_store_free(ptr_); }

    MetaStore(const MetaStore&) = delete;
    MetaStore& operator=(const MetaStore&) = delete;
    MetaStore(MetaStore&& other) noexcept : ptr_(std::exchange(other.ptr_, nullptr)) {}
    MetaStore& operator=(MetaStore&& other) noexcept {
        if (this != &other) {
            tg_meta_store_free(ptr_);
            ptr_ = std::exchange(other.ptr_, nullptr);
        }
        return *this;
    }

    [[nodiscard]] static MetaStore open(const std::string& db_path) {
        TgMetaStore* out = nullptr;
        check_status(tg_meta_store_open(db_path.c_str(), &out));
        return MetaStore(out);
    }

    [[nodiscard]] std::vector<uint32_t> intern_nodes(std::span<const std::string> keys) const {
        std::vector<const char*> ptrs;
        ptrs.reserve(keys.size());
        for (const auto& k : keys) {
            ptrs.push_back(k.c_str());
        }
        detail::NumericColumn<uint32_t> buf{};
        check_status(tg_meta_intern_nodes(
            ptr_, ptrs.empty() ? nullptr : ptrs.data(), ptrs.size(), &buf.array, &buf.schema
        ));
        auto out = buf.copy();
        return out;
    }

    [[nodiscard]] std::optional<uint32_t> lookup_id(const std::string& key) const {
        bool found = false;
        uint32_t id = 0;
        check_status(tg_meta_lookup_id(ptr_, key.c_str(), &found, &id));
        if (!found) return std::nullopt;
        return id;
    }

    [[nodiscard]] std::optional<std::string> lookup_key(uint32_t node_id) const {
        bool found = false;
        char* raw_k = nullptr;
        check_status(tg_meta_lookup_key(ptr_, node_id, &found, &raw_k));
        if (!found || raw_k == nullptr) return std::nullopt;
        std::string out(raw_k);
        tg_string_free(raw_k);
        return out;
    }

    [[nodiscard]] uint32_t num_nodes() const {
        uint32_t count = 0;
        check_status(tg_meta_num_nodes(ptr_, &count));
        return count;
    }

    void set_watermark(
        const std::string& graph_name,
        int64_t last_seq_id,
        const std::string& snapshot_path = ""
    ) const {
        const char* snap_c = snapshot_path.empty() ? nullptr : snapshot_path.c_str();
        check_status(tg_meta_set_watermark(ptr_, graph_name.c_str(), last_seq_id, snap_c));
    }

    [[nodiscard]] std::optional<std::string> get_watermark_json(const std::string& graph_name) const {
        char* raw_j = nullptr;
        check_status(tg_meta_get_watermark_json(ptr_, graph_name.c_str(), &raw_j));
        if (raw_j == nullptr) return std::nullopt;
        std::string out(raw_j);
        tg_string_free(raw_j);
        return out;
    }

    [[nodiscard]] std::vector<uint32_t> intern_space_nodes(
        const std::string& space_id,
        std::span<const std::string> keys
    ) const {
        std::vector<const char*> ptrs;
        ptrs.reserve(keys.size());
        for (const auto& k : keys) {
            ptrs.push_back(k.c_str());
        }
        detail::NumericColumn<uint32_t> buf{};
        check_status(tg_meta_intern_space_nodes(
            ptr_, space_id.c_str(), ptrs.empty() ? nullptr : ptrs.data(), ptrs.size(), &buf.array, &buf.schema
        ));
        auto out = buf.copy();
        return out;
    }

    [[nodiscard]] std::vector<std::string> resolve_space_nodes(
        const std::string& space_id,
        std::span<const uint32_t> ids
    ) const {
        char** raw_keys = nullptr;
        size_t count = 0;
        check_status(tg_meta_resolve_space_nodes(
            ptr_, space_id.c_str(), ids.empty() ? nullptr : ids.data(), ids.size(), &raw_keys, &count
        ));
        std::vector<std::string> out;
        try {
            out.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                out.emplace_back(raw_keys[i] != nullptr ? raw_keys[i] : "");
            }
        } catch (...) {
            tg_node_names_free(raw_keys, count);
            throw;
        }
        tg_node_names_free(raw_keys, count);
        return out;
    }

    [[nodiscard]] const TgMetaStore* raw() const noexcept { return ptr_; }

private:
    TgMetaStore* ptr_{nullptr};
};

} // namespace tidegraph

#endif // TIDEGRAPH_META_HPP
