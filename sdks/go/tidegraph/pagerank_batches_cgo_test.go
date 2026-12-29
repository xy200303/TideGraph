//go:build tidegraph_cgo && cgo

package tidegraph

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestPageRankSplitRow(t *testing.T) {
	ctx := context.Background()
	edges := make([]Edge, 1024)
	for i := range edges {
		edges[i] = Edge{Src: 0, Dst: 1, Weight: 1}
	}
	edges[1023] = Edge{Src: 0, Dst: 2, Weight: 1023}
	g, err := ImportEdges(ctx, edges, true, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	prefix := filepath.Join(t.TempDir(), "weighted")
	if err := g.ExportIPC(ctx, prefix); err != nil {
		t.Fatal(err)
	}
	disk, err := ImportIPC(ctx, prefix, CatalogOptions{Mode: "lazy", ChunkNodes: 4})
	if err != nil {
		t.Fatal(err)
	}
	defer disk.Close()
	host, zero := uint64(800), uint64(0)
	opts := BatchOptions{HostLimitBytes: &host, ScratchLimitBytes: &zero}
	p := PageRankParams{Alpha: 0.5, MaxIters: 1, TolL1: 0}
	report, err := disk.PageRankBatches(ctx, p, EngineCPU, opts, func(first int, scores []float32) error {
		if first != 0 || !slices.Equal(scores, []float32{0.21875, 0.28125, 0.28125, 0.21875}) {
			t.Fatalf("wrong rank %d %v", first, scores)
		}
		return nil
	})
	plan, work := report.Plan, report.Work
	if err != nil || plan.ContractVersion != 2 || plan.EdgePageEntries == nil || *plan.EdgePageEntries != 32 ||
		work.EdgePagesRead != 32 || work.WeightsReadAhead != 992 || work.EdgesScanned != 1024 || report.OutputBatches != 1 {
		t.Fatalf("unexpected rank report %+v %v", report, err)
	}
}

func TestPageRankBatches(t *testing.T) {
	ctx := context.Background()
	mem, err := ImportEdges(ctx, []Edge{{Src: 0, Dst: 2048, Weight: 1}, {Src: 2048, Dst: 8192, Weight: 2}, {Src: 8192, Dst: 2048, Weight: 3}, {Src: 0, Dst: 0, Weight: 1}}, true, 8193)
	if err != nil {
		t.Fatal(err)
	}
	defer mem.Close()
	prefix := filepath.Join(t.TempDir(), "snapshot")
	if err := mem.ExportIPC(ctx, prefix); err != nil {
		t.Fatal(err)
	}
	disk, err := ImportIPC(ctx, prefix, CatalogOptions{Mode: "lazy", ChunkNodes: 128})
	if err != nil {
		t.Fatal(err)
	}
	defer disk.Close()
	host, zero := uint64(50000), uint64(0)
	opts := BatchOptions{HostLimitBytes: &host, ScratchDir: t.TempDir()}
	p := PageRankParams{Alpha: 0.85, MaxIters: 4, TolL1: 0}
	reference, err := disk.PageRank(ctx, p.Alpha, p.MaxIters, p.TolL1, EngineCPU)
	if err != nil {
		t.Fatal(err)
	}
	plan, err := disk.ExplainPageRankBatches(ctx, p, EngineCPU, opts)
	if err != nil || plan.Storage != "paged" || plan.Params != p || plan.AccumulatorFrames != 1 || plan.ScoreFrames != 1 || plan.PeakHostBytes > 40000 {
		t.Fatalf("bad plan %+v %v", plan, err)
	}
	disabled := opts
	disabled.ScratchLimitBytes = &zero
	unexpected := func(int, []float32) error { t.Fatal("unexpected delivery"); return nil }
	var budgetError *StatusError
	if _, err := disk.PageRankBatches(ctx, p, EngineCPU, disabled, unexpected); !errors.As(err, &budgetError) || budgetError.Status != StatusBudgetExceeded || budgetError.Status.String() != "budget_exceeded" {
		t.Fatalf("unexpected zero scratch limit status: %v", err)
	}
	if _, err := mem.PageRankBatches(ctx, p, EngineCPU, opts, unexpected); err == nil {
		t.Fatal("resident spilled")
	}
	cancelled, cancel := context.WithCancel(ctx)
	defer cancel()
	if _, err := disk.PageRankBatches(cancelled, p, EngineCPU, opts, func(_ int, _ []float32) error { cancel(); return nil }); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	stop := errors.New("consumer stopped")
	if _, err := disk.PageRankBatches(ctx, p, EngineCPU, opts, func(_ int, _ []float32) error { return stop }); !errors.Is(err, stop) {
		t.Fatal(err)
	}
	delivered := 0
	report, err := disk.PageRankBatches(ctx, p, EngineCPU, opts, func(first int, batch []float32) error {
		if first != delivered || len(batch) == 0 || len(batch) > 1024 {
			t.Fatalf("bad batch %d %d", first, len(batch))
		}
		if first == 0 {
			if err := disk.Close(); err != nil {
				return err
			}
		}
		for _, x := range batch {
			if x != reference[delivered] {
				t.Fatalf("node %d got %v want %v", delivered, x, reference[delivered])
			}
			delivered++
		}
		return nil
	})
	if err != nil || delivered != 8193 || report.OutputBatches != 9 || report.Work.Iterations != 4 || report.Work.Converged || report.Work.AccumulatorIO.Writes == 0 || report.IO.Reads == 0 {
		t.Fatalf("bad report %+v %v", report, err)
	}
	if files, err := os.ReadDir(opts.ScratchDir); err != nil || len(files) > 0 {
		t.Fatalf("scratch leaked %v %v", files, err)
	}
}

func TestPPRSeedMultiplicity(t *testing.T) {
	ctx := context.Background()
	edges := []Edge{
		{Src: 0, Dst: 1, Weight: math.MaxFloat32},
		{Src: 0, Dst: 2, Weight: math.MaxFloat32},
		{Src: 1, Dst: 0, Weight: 1},
		{Src: 3, Dst: 2, Weight: 0},
	}
	mem, err := ImportEdges(ctx, edges, true, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer mem.Close()
	prefix := filepath.Join(t.TempDir(), "seeded")
	if err := mem.ExportIPC(ctx, prefix); err != nil {
		t.Fatal(err)
	}
	disk, err := ImportIPC(ctx, prefix, CatalogOptions{Mode: "lazy", ChunkNodes: 1})
	if err != nil {
		t.Fatal(err)
	}
	defer disk.Close()
	for _, g := range []*Graph{mem, disk} {
		got, err := g.PPR(ctx, []uint32{0, 3, 1, 0}, 0.5, 1, 0, EngineCPU)
		if err != nil || !slices.Equal(got, []float32{0.4375, 0.28125, 0.125, 0.15625}) {
			t.Fatalf("unexpected PPR scores %v, error %v", got, err)
		}
		if _, err := g.PPR(ctx, []uint32{4}, 0.5, 1, 0, EngineCPU); err == nil {
			t.Fatal("accepted out-of-range seed")
		}
	}
}
