package tidegraph

import (
	"context"
	"math"
	"testing"
)

func checkRemoteERGM(t *testing.T, ctx context.Context, client *Client, fit ERGMFitResult, gof ERGMGofResult) {
	t.Helper()
	if fit.Observation == nil || len(fit.Observation.ObservationID) != 64 {
		t.Fatal("missing ERGM observation identity")
	}
	want := ERGMObservation{ObservationID: fit.Observation.ObservationID, AppliedSeq: 21, GraphNumNodes: 4, Masked: true}
	if gof.Observation == nil || *fit.Observation != want || *gof.Observation != want {
		t.Fatalf("unexpected ERGM population: fit=%+v gof=%+v", fit.Observation, gof.Observation)
	}
	if len(fit.Covariance) != 9 {
		t.Fatalf("expected 3 by 3 covariance, got %v", fit.Covariance)
	}
	for i, estimate := range fit.Estimates {
		v := fit.Covariance[i*3+i]
		if !(v > 0 && math.Abs(v-estimate.StdError*estimate.StdError) < 1e-10) {
			t.Fatalf("misaligned variance at %d: %g (SE %g)", i, v, estimate.StdError)
		}
	}

	// IDs 0,1,3 induce 0 -> 1 -> 3. The value 40 must not survive projection.
	const space = "tenant_go_space"
	mask, err := EncodeRoaring([]uint32{3, 0, 1})
	if err != nil {
		t.Fatal(err)
	}
	values := []float64{1, 2, 40, 8}
	terms := []any{"edges",
		map[string]any{"term": "nodeincov", "values": values},
		map[string]any{"term": "nodeoutcov", "values": values},
		map[string]any{"term": "nodematch", "values": []int{1, 1, 1, 2}},
		map[string]any{"term": "absdiff", "values": values},
		map[string]any{"term": "nodecov", "values": values},
	}
	expected := []float64{2, 10, 3, 1, 7, 13}
	f, err := client.ERGMFit(ctx, space, ERGMFitOptions{Terms: terms, Method: "mple", L2Penalty: 0.1}, mask, "cpu")
	if err != nil {
		t.Fatal(err)
	}
	g, err := client.ERGMGof(ctx, space, ERGMGofOptions{Terms: terms, Theta: make([]float64, len(terms)), NSim: 8, BurnIn: 20, Interval: 2, MCMCChains: 1, Seed: 42}, mask, "cpu")
	if err != nil {
		t.Fatal(err)
	}
	if len(f.Estimates) != len(terms) || len(g.Bins) < len(terms) {
		t.Fatal("incomplete ERGM results")
	}
	for i, v := range expected {
		bin := g.Bins[i]
		if f.Estimates[i].ObservedStat != v || bin.Category != "model" || bin.Observed != v || bin.Label != f.Estimates[i].Name {
			t.Fatalf("term %d, want %g: fit=%+v gof=%+v", i, v, f.Estimates[i], bin)
		}
	}
	full, err := client.ERGMFit(ctx, space, ERGMFitOptions{Terms: []any{"edges"}, Method: "mple"}, nil, "cpu")
	if err != nil || full.Observation == nil || full.Observation.Masked || full.NumNodes != 4 || full.NumEdges != 3 {
		t.Fatalf("unmasked result %+v, %v", full, err)
	}
	if _, err = client.ERGMFit(ctx, space, ERGMFitOptions{Terms: terms, Method: "mple"}, []byte{}, "cpu"); err == nil {
		t.Fatal("empty mask selected a full graph")
	}
}

func TestERGMMetadataRejectsInvalidDiagnostics(t *testing.T) {
	for _, bad := range []string{"", "NaN", "Inf", "1f", "missing"} {
		m := ergmMeta{values: map[string]string{"aic": bad}}
		m.number("aic")
		if m.err == nil {
			t.Fatalf("accepted invalid aic %q", bad)
		}
	}
	for _, bad := range []string{"observation_id", "statistics_version", "op", "applied_seq", "masked", "covariate_order", "graph_num_nodes", "result_rows", "num_nodes"} {
		m := ergmMeta{values: map[string]string{"observation_id": "0000000000000000000000000000000000000000000000000000000000000000", "statistics_version": "1", "op": "ergm_fit", "applied_seq": "12", "masked": "true", "covariate_order": "graph_node_id", "graph_num_nodes": "5", "result_rows": "3", "num_nodes": "4"}}
		delete(m.values, bad)
		m.observation("ergm_fit", true)
		if m.err == nil {
			t.Fatalf("accepted absent %q", bad)
		}
	}
}
