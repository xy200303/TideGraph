package tidegraph

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/apache/arrow-go/v18/arrow"
)

func verifyRemoteSBM(t *testing.T, ctx context.Context, client, badClient *Client) {
	t.Helper()
	snapshot, err := client.SBMSnapshot(ctx, "hub_kg", 0)
	if err != nil || snapshot.NumNodes != 6 {
		t.Fatalf("SBMSnapshot: %+v, %v", snapshot, err)
	}
	labels := []uint32{0, 0, 0, 1, 1, 1}
	fit := func(c *Client, s SBMSnapshot, groups uint32) (SBMFitResult, error) {
		return c.SBMFit(ctx, s, labels, groups, "analytic_mle", "cpu")
	}
	if _, err := badClient.SBMSnapshot(ctx, "hub_kg", 0); err == nil {
		t.Fatal("unauthenticated snapshot succeeded")
	}
	if _, err := fit(badClient, snapshot, 4); err == nil {
		t.Fatal("unauthenticated fit succeeded")
	}
	stale := snapshot
	stale.SnapshotID = strings.Repeat("0", 64)
	if _, err := fit(client, stale, 4); err == nil {
		t.Fatal("unexpected acceptance of stale snapshot")
	}
	if _, err := fit(client, snapshot, 1); err == nil {
		t.Fatal("out of range group accepted")
	}
	// 183 groups cross the server's 16,384-row projection boundary.
	result, err := fit(client, snapshot, 183)
	if err != nil {
		t.Fatalf("SBMFit: %v", err)
	}
	if len(result.GroupSizes) != 183 || result.GroupSizes[0] != 3 || result.GroupSizes[1] != 3 || result.GroupSizes[182] != 0 ||
		result.PossibleDyads != 15 || result.ObservedEdges != 7 || len(result.Pairs) != 16836 {
		t.Fatalf("unexpected totals: sizes %v, pairs %d, possible %d, observed %d", result.GroupSizes, len(result.Pairs), result.PossibleDyads, result.ObservedEdges)
	}
	var rows, pages int
	var first arrow.Record
	summary, err := client.SBMFitBatches(ctx, snapshot, labels, 183, "analytic_mle", "cpu", func(page arrow.Record) error {
		if first == nil {
			page.Retain()
			first = page
		}
		rows += int(page.NumRows())
		pages++
		return nil
	})
	if first != nil {
		defer first.Release()
	}
	if err != nil || pages < 2 || rows != len(result.Pairs) || first.NumRows() < 1 || summary.Pairs != nil || len(summary.GroupSizes) != 183 || summary.ObservedEdges != 7 {
		t.Fatalf("invalid page delivery: %d pages %d rows err=%v", pages, rows, err)
	}
	stop := errors.New("visitor stopped")
	_, err = client.SBMFitBatches(ctx, snapshot, labels, 183, "analytic_mle", "cpu", func(arrow.Record) error { return stop })
	if !errors.Is(err, stop) {
		t.Fatalf("missing visitor error: %v", err)
	}
	if _, err = client.SBMSnapshot(ctx, "hub_kg", 0); err != nil {
		t.Fatalf("after cancellation: %v", err)
	}
	cross := result.Pairs[1]
	if cross.Left != 0 || cross.Right != 1 || !cross.HasProbability || cross.Probability != 1.0/9 || result.Pairs[16835].HasProbability {
		t.Fatalf("unexpected probabilities: %+v %+v", cross, result.Pairs[16835])
	}
}
