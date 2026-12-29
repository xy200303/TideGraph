#ifndef TIDEGRAPH_ERROR_HPP
#define TIDEGRAPH_ERROR_HPP

#include <tidegraph.h>
#include <stdexcept>

namespace tidegraph {

class Error : public std::runtime_error {
public:
    explicit Error(TgStatus status, const char* msg)
        : std::runtime_error(msg ? msg : "unknown TideGraph FFI error"), status_(status) {}

    [[nodiscard]] TgStatus status() const noexcept { return status_; }

private:
    TgStatus status_;
};

inline void check_status(TgStatus st) {
    if (st != TG_STATUS_OK) {
        throw Error(st, tg_last_error_message());
    }
}

} // namespace tidegraph
#endif
