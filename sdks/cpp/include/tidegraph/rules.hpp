// Symbolic edge construction. Only the Rust kernel evaluates candidates.
#ifndef TIDEGRAPH_RULES_HPP
#define TIDEGRAPH_RULES_HPP
#include <tidegraph/build.hpp>
#include <limits>
#include <locale>
#include <sstream>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tidegraph {
class RuleNode;
class RuleExpr {
    std::string json_;
    explicit RuleExpr(std::string json) : json_(std::move(json)) {}
    friend class RuleNode;
    friend struct RuleEdge;
    RuleExpr binary(std::string_view op, const RuleExpr& rhs) const {
        return RuleExpr(R"({"op":"binary","func":")" + std::string(op) +
                        R"(","lhs":)" + json_ + R"(,"rhs":)" + rhs.json_ + "}");
    }
public:
    explicit RuleExpr(float value) {
        if (!std::isfinite(value)) throw std::invalid_argument("non-finite rule value");
        std::ostringstream text;
        text.imbue(std::locale::classic());
        text.precision(std::numeric_limits<float>::max_digits10);
        text << value;
        json_ = R"({"op":"const","val":)" + text.str() + "}";
    }
    const std::string& json() const & { return json_; }
    RuleExpr operator+(const RuleExpr& rhs) const { return binary("add", rhs); }
    RuleExpr operator-(const RuleExpr& rhs) const { return binary("sub", rhs); }
    RuleExpr operator*(const RuleExpr& rhs) const { return binary("mul", rhs); }
    RuleExpr operator/(const RuleExpr& rhs) const { return binary("div", rhs); }
    RuleExpr operator>(const RuleExpr& rhs) const { return binary("gt", rhs); }
    RuleExpr max(const RuleExpr& rhs) const { return binary("max", rhs); }
    RuleExpr equal(const RuleExpr& rhs) const { return binary("eq", rhs); }
    RuleExpr and_with(const RuleExpr& rhs) const { return binary("and", rhs); }
};

class RuleNode {
    bool target_;
public:
    explicit RuleNode(bool target) : target_(target) {}
    RuleExpr state() const {
        return RuleExpr(target_ ? R"({"op":"current_state","side":"v"})" : R"({"op":"current_state","side":"u"})");
    }
    RuleExpr attr(std::string_view name) const {
        if (name.empty()) throw std::invalid_argument("empty rule column");
        std::string escaped;
        constexpr char hex[] = "0123456789abcdef";
        for (unsigned char c : name) {
            if (c < 32) {
                escaped += "\\u00";
                escaped += hex[c >> 4];
                escaped += hex[c & 15];
            } else {
                if (c == '"' || c == '\\') escaped += '\\';
                escaped += static_cast<char>(c);
            }
        }
        return RuleExpr(std::string(R"({"op":"node_attr","side":")") +
                        (target_ ? "v" : "u") + R"(","col":")" + escaped + R"("})");
    }
};

struct EdgeRule {
    RuleExpr weight;
    std::optional<RuleExpr> where{};
    size_t top_k{0};
};

template<class Build>
[[nodiscard]] std::string edge_rule_json(Build&& build) {
    const EdgeRule rule = std::forward<Build>(build)(RuleNode(false), RuleNode(true));
    auto spec = R"({"ir_version":1,"weight_expr":)" + rule.weight.json();
    if (rule.where) spec += R"(,"where_expr":)" + rule.where->json();
    return spec + R"(,"top_k":)" + std::to_string(rule.top_k) + "}";
}

template<class Build>
[[nodiscard]] Graph build_from_rule(const std::string& nodes, Build&& build,
                                    TgEngine engine = TG_ENGINE_DEFAULT,
                                    const std::string& out_dir = {}, const std::string& work_dir = {}) {
    return build_from_kernel_json(nodes, edge_rule_json(std::forward<Build>(build)), engine, out_dir, work_dir);
}
struct RuleEdge {
    RuleExpr weight() const { return RuleExpr(R"({"op":"edge_weight"})"); }
    static RuleExpr aggregate() { return RuleExpr(R"({"op":"agg"})"); }
};

// Scalar, outgoing-to-incoming messages. Both builders run once.
template<class Message, class Update>
[[nodiscard]] std::string propagation_rule_json(Message&& message, Update&& update,
        const std::vector<float>& initial, std::string_view reduce, uint32_t max_iters) {
    const RuleExpr send = std::forward<Message>(message)(RuleNode(false), RuleNode(true), RuleEdge{});
    const RuleExpr apply = std::forward<Update>(update)(RuleNode(true), RuleEdge::aggregate());
    if (reduce.empty() || reduce.find_first_not_of("abcdefghijklmnopqrstuvwxyz_") != std::string_view::npos)
        throw std::invalid_argument("invalid reducer name");
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text.precision(std::numeric_limits<float>::max_digits10);
    text << R"({"ir_version":1,"message_expr":)" << send.json()
         << R"(,"update_expr":)" << apply.json() << R"(,"reduce_op":")" << reduce
         << R"(","max_iters":)" << max_iters << R"(,"init_state":[)";
    for (size_t i = 0; i < initial.size(); ++i) {
        if (!std::isfinite(initial[i])) throw std::invalid_argument("non-finite initial state");
        if (i) text << ',';
        text << initial[i];
    }
    text << "]}";
    return text.str();
}
} // namespace tidegraph
#endif
