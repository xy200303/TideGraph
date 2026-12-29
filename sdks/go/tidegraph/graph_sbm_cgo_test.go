//go:build tidegraph_cgo && cgo

package tidegraph

import (
	"context"
	"errors"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestSBMFit(t *testing.T) {
	ctx := context.Background()
	graph, err := ImportEdges(ctx, []Edge{{Src: 0, Dst: 1, Weight: 1}, {Src: 1, Dst: 2, Weight: 1}}, false, 4)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = graph.Close() })
	labels := []uint32{0, 0, 1, 2}
	fit, err := graph.SBMFit(ctx, labels, 4, "analytic_mle", EngineCPU)
	if err != nil {
		t.Fatal(err)
	}
	prefix := filepath.Join(t.TempDir(), "groups")
	if err := graph.ExportIPC(ctx, prefix); err != nil {
		t.Fatal(err)
	}
	disk, err := ImportIPC(ctx, prefix, CatalogOptions{Mode: "lazy", ChunkNodes: 1})
	if err != nil {
		t.Fatal(err)
	}
	lazy, err := disk.SBMFit(ctx, labels, 4, "analytic_mle", EngineCPU)
	if closeErr := disk.Close(); closeErr != nil {
		t.Fatal(closeErr)
	}
	if err != nil || !strings.Contains(lazy.ExecutionJSON, "sbm_analytic_ooc_stream") ||
		!slices.Equal(lazy.GroupSizes, fit.GroupSizes) || !slices.Equal(lazy.Pairs, fit.Pairs) ||
		lazy.PossibleDyads != fit.PossibleDyads || lazy.ObservedEdges != fit.ObservedEdges {
		t.Fatalf("disk result: %+v, %v", lazy, err)
	}
	var failure *StatusError
	for _, bad := range [][]uint32{nil, labels[:3], {0, 0, 1, 4}} {
		_, err := graph.SBMFit(ctx, bad, 4, "analytic_mle", EngineCPU)
		if !errors.As(err, &failure) || failure.Status != StatusInvalidArgument {
			t.Fatalf("invalid labels %v: %v", bad, err)
		}
	}
	if _, err := graph.SBMFit(ctx, labels, 4, "unknown", EngineCPU); !errors.As(err, &failure) || failure.Status != StatusInvalidArgument {
		t.Fatalf("unknown method: %v", err)
	}
	if _, err := graph.SBMFit(ctx, labels, 4, "analytic_mle", EngineGPU); !errors.As(err, &failure) ||
		(failure.Status != StatusBackendUnavailable && failure.Status != StatusBackendUnsupported) {
		t.Fatalf("explicit GPU: %v", err)
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := graph.SBMFit(cancelled, labels, 4, "analytic_mle", EngineCPU); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled: %v", err)
	}
	if err := graph.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := graph.SBMFit(ctx, labels, 4, "analytic_mle", EngineCPU); !errors.Is(err, ErrClosedHandle) {
		t.Fatalf("closed: %v", err)
	}
	if len(fit.GroupSizes) != 4 || fit.GroupSizes[0] != 2 || fit.GroupSizes[3] != 0 ||
		len(fit.Pairs) != 10 || fit.PossibleDyads != 6 || fit.ObservedEdges != 2 ||
		!strings.Contains(fit.ExecutionJSON, "sbm_analytic_cpu") {
		t.Fatalf("bad fit: %+v", fit)
	}
	if fit.Pairs[1] != (SBMPair{Left: 0, Right: 1, PossibleDyads: 2, ObservedEdges: 1, Probability: 0.5, HasProbability: true}) ||
		fit.Pairs[2].HasProbability || !fit.Pairs[3].HasProbability || fit.Pairs[3].Probability != 0 ||
		fit.Pairs[9].HasProbability {
		t.Fatalf("wrong pairs: %+v", fit.Pairs)
	}
}
