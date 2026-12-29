#ifndef TIDEGRAPH_REMOTE_HPP
#define TIDEGRAPH_REMOTE_HPP

#include <tidegraph/arrow_options.hpp>
#include <cstdint>
#include <memory>
#include <utility>

namespace tidegraph {

class EditSnapshot {
    friend class SpaceClient;
    std::unique_ptr<TgEditSnapshot, decltype(&tg_edit_snapshot_free)> handle_;
    TgEditInfo info_;

    EditSnapshot(TgEditSnapshot* ptr, TgEditInfo info) noexcept
        : handle_(ptr, tg_edit_snapshot_free), info_(info) {}

public:
    [[nodiscard]] std::int64_t applied_seq() const noexcept { return info_.applied_seq; }
    [[nodiscard]] size_t num_nodes() const noexcept { return info_.num_nodes; }
    [[nodiscard]] bool directed() const noexcept { return info_.directed; }
};

// One synchronous business connection, independent of the engine registry.
// An Arrow stream or array moves after validation. Release the input only
// when its release callback remains non-null, including on exceptions.
class SpaceClient {
    std::unique_ptr<TgSpaceClient, decltype(&tg_space_client_free)> handle_;

public:
    explicit SpaceClient(const std::string& address,
                         const std::optional<std::string>& token = std::nullopt,
                         std::uint64_t timeout_ms = 60000)
        : handle_(nullptr, tg_space_client_free) {
        TgSpaceClient* raw = nullptr;
        check_status(tg_space_client_connect(
            detail::checked_string(address), token ? detail::checked_string(*token) : nullptr,
            timeout_ms, &raw));
        handle_.reset(raw);
    }

    [[nodiscard]] EditSnapshot edit_snapshot(const std::string& name) const {
        TgEditInfo info{};
        TgEditSnapshot* raw = nullptr;
        check_status(tg_space_edit_snapshot(handle_.get(), detail::checked_string(name), &raw, &info));
        return EditSnapshot(raw, info);
    }

    [[nodiscard]] TgSpaceReceipt import_arrow_batch(
        const std::string& name, ArrowArray* batch, const ArrowSchema* schema,
        std::int64_t seq_id, const ArrowEdgeOpts& opts = {}
    ) const {
        const auto options = detail::arrow_options(opts);
        TgSpaceReceipt receipt{};
        check_status(tg_space_import_arrow_batch(
            handle_.get(), detail::checked_string(name), batch, schema, seq_id, &options, &receipt));
        return receipt;
    }

    [[nodiscard]] TgSpaceReceipt import_arrow_stream(
        const std::string& name, ArrowArrayStream* stream, size_t expected_rows,
        std::int64_t seq_id, const ArrowEdgeOpts& opts = {}
    ) const {
        const auto options = detail::arrow_options(opts);
        TgSpaceReceipt receipt{};
        check_status(tg_space_import_arrow_stream(handle_.get(), detail::checked_string(name),
            stream, expected_rows, seq_id, &options, &receipt));
        return receipt;
    }

    [[nodiscard]] TgSpaceReceipt remove_edges_by_id(
        const EditSnapshot& parent, ArrowArray* batch, const ArrowSchema* schema,
        std::int64_t seq_id, std::optional<size_t> host_limit_bytes = std::nullopt
    ) const {
        TgSpaceReceipt receipt{};
        check_status(tg_space_remove_edges_by_id(handle_.get(), parent.handle_.get(),
            batch, schema, seq_id, host_limit_bytes ? &*host_limit_bytes : nullptr, &receipt));
        return receipt;
    }

    [[nodiscard]] TgSpaceReceipt remove_edges_by_id_stream(
        const EditSnapshot& parent, ArrowArrayStream* stream, size_t expected_rows,
        std::int64_t seq_id, std::optional<size_t> host_limit_bytes = std::nullopt
    ) const {
        TgSpaceReceipt receipt{};
        check_status(tg_space_remove_edges_by_id_stream(handle_.get(), parent.handle_.get(),
            stream, expected_rows, seq_id, host_limit_bytes ? &*host_limit_bytes : nullptr, &receipt));
        return receipt;
    }
};

} // namespace tidegraph
#endif
