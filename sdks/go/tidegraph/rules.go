package tidegraph

import (
	"context"
	"encoding/json"
	"errors"
	"unicode/utf8"
)

// RuleNode is a symbolic endpoint. Its columns are resolved by TG at bind time.
type RuleNode struct{ side string }

// RuleExpr describes an IR expression. Go never evaluates it for individual edges.
type RuleExpr struct{ node any }

func (n RuleNode) Attr(name string) RuleExpr {
	if n.side == "" || name == "" || !utf8.ValidString(name) {
		return RuleExpr{}
	}
	return RuleExpr{map[string]any{"op": "node_attr", "side": n.side, "col": name}}
}
func RuleValue(value float32) RuleExpr { return RuleExpr{map[string]any{"op": "const", "val": value}} }
func (x RuleExpr) binary(op string, y RuleExpr) RuleExpr {
	if x.node == nil || y.node == nil {
		return RuleExpr{}
	}
	return RuleExpr{map[string]any{"op": "binary", "func": op, "lhs": x.node, "rhs": y.node}}
}
func (x RuleExpr) Add(y RuleExpr) RuleExpr { return x.binary("add", y) }
func (x RuleExpr) Sub(y RuleExpr) RuleExpr { return x.binary("sub", y) }
func (x RuleExpr) Mul(y RuleExpr) RuleExpr { return x.binary("mul", y) }
func (x RuleExpr) Div(y RuleExpr) RuleExpr { return x.binary("div", y) }
func (x RuleExpr) Gt(y RuleExpr) RuleExpr  { return x.binary("gt", y) }
func (x RuleExpr) Eq(y RuleExpr) RuleExpr  { return x.binary("eq", y) }
func (x RuleExpr) And(y RuleExpr) RuleExpr { return x.binary("and", y) }

func (x RuleExpr) MarshalJSON() ([]byte, error) {
	if x.node == nil {
		return nil, errors.New("empty rule expression")
	}
	return json.Marshal(x.node)
}

// EdgeRule selects candidates and assigns weights. Omit Where to consider every pair.
type EdgeRule struct {
	Weight RuleExpr
	Where  *RuleExpr
	TopK   uint32
}

// EdgeRuleJSON invokes build exactly once. The resulting IR can be reused across jobs.
func EdgeRuleJSON(build func(u, v RuleNode) EdgeRule) (string, error) {
	if build == nil {
		return "", errors.New("missing edge rule")
	}
	rule := build(RuleNode{"u"}, RuleNode{"v"})
	spec := map[string]any{"ir_version": 1, "weight_expr": rule.Weight, "top_k": rule.TopK}
	if rule.Where != nil {
		spec["where_expr"] = *rule.Where
	}
	raw, err := json.Marshal(spec)
	return string(raw), err
}

func BuildFromRule(ctx context.Context, nodesJSON string, build func(u, v RuleNode) EdgeRule, opts RuleBuildOptions) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	spec, err := EdgeRuleJSON(build)
	if err != nil {
		return nil, err
	}
	return BuildFromKernelJSON(ctx, nodesJSON, spec, opts)
}

// RuleEdge is the symbolic edge visible to the message expression.
type RuleEdge struct{}

func (RuleEdge) Weight() RuleExpr { return RuleExpr{map[string]any{"op": "edge_weight"}} }
func (n RuleNode) State() RuleExpr {
	if n.side == "" {
		return RuleExpr{}
	}
	return RuleExpr{map[string]any{"op": "current_state", "side": n.side}}
}
func (x RuleExpr) Max(y RuleExpr) RuleExpr { return x.binary("max", y) }

// PropagationRule constructs scalar message and update expressions once.
// The Rust compiler validates the reducer, column references and state shape.
type PropagationRule struct {
	Message       func(u, v RuleNode, e RuleEdge) RuleExpr
	Update        func(v RuleNode, aggregate RuleExpr) RuleExpr
	Reduce        string
	Initial       []float32
	MaxIterations uint32
}

func (p PropagationRule) JSON() (string, error) {
	if p.Message == nil || p.Update == nil {
		return "", errors.New("missing message or update rule")
	}
	v := RuleNode{"v"}
	spec := map[string]any{"ir_version": 1, "message_expr": p.Message(RuleNode{"u"}, v, RuleEdge{}),
		"update_expr": p.Update(v, RuleExpr{map[string]any{"op": "agg"}}),
		"reduce_op":   p.Reduce, "max_iters": p.MaxIterations}
	if p.Initial != nil {
		spec["init_state"] = p.Initial
	}
	data, err := json.Marshal(spec)
	return string(data), err
}

func (g *Graph) PropagateRule(ctx context.Context, p PropagationRule, engine Engine) (*PropagateResult, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	spec, err := p.JSON()
	if err != nil {
		return nil, err
	}
	return g.PropagateJSON(ctx, spec, engine)
}
