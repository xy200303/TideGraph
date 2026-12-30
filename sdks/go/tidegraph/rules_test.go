package tidegraph

import (
	"encoding/json"
	"math"
	"testing"
)

func TestRuleJSON(t *testing.T) {
	raw, err := EdgeRuleJSON(func(u, v RuleNode) EdgeRule {
		return EdgeRule{Weight: u.Attr("x\"\ny").Add(v.Attr("tick")), TopK: 1}
	})
	if err != nil || !json.Valid([]byte(raw)) {
		t.Fatalf("%v %s", err, raw)
	}
	for _, bad := range []RuleExpr{{}, RuleValue(float32(math.NaN())), RuleValue(1).Div(RuleExpr{})} {
		if _, err := EdgeRuleJSON(func(u, v RuleNode) EdgeRule { return EdgeRule{Weight: bad} }); err == nil {
			t.Fatal("invalid rule accepted")
		}
	}
}
