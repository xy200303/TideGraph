//go:build tidegraph_cgo && cgo

package tidegraph

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestBFSBatchesOwnershipAndCancellation(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	prefix := filepath.Join(dir, "graph")
	mem, err := ImportEdges(ctx, []Edge{{Src: 0, Dst: 2048, Weight: 1}, {Src: 2048, Dst: 8192, Weight: 1}}, true, 8193)
	if err != nil {
		t.Fatal(err)
	}
	defer mem.Close()
	if err = mem.ExportIPC(ctx, prefix); err != nil {
		t.Fatal(err)
	}
	disk, err := ImportIPC(ctx, prefix, CatalogOptions{Mode: "lazy", ChunkNodes: 128})
	if err != nil {
		t.Fatal(err)
	}
	defer disk.Close()
	host, zero := uint64(20000), uint64(0)
	opts := BatchOptions{HostLimitBytes: &host, ChunkCacheLimitBytes: &zero, ScratchDir: t.TempDir()}
	clean := func() {
		t.Helper()
		files, err := os.ReadDir(opts.ScratchDir)
		if err != nil || len(files) != 0 {
			t.Fatalf("leaked BFS temporary pages %v, %v", files, err)
		}
	}
	plan, err := disk.ExplainBFSBatches(ctx, 0, EngineCPU, opts)
	if err != nil || plan.Storage != "paged" || plan.MaxFrames != 1 || plan.PeakHostBytes > 16000 || plan.ChunkCacheLimitBytes != 0 || plan.BatchNodes != 1024 {
		t.Fatalf("unexpected plan %+v, %v", plan, err)
	}
	if _, err := mem.ExplainBFSBatches(ctx, 0, EngineCPU, opts); err == nil {
		t.Fatal("resident array unexpectedly spilled")
	}
	disabled := opts
	disabled.ScratchLimitBytes = &zero
	unexpected := func(_ int, _ []uint32) error { t.Fatal("unexpected batch"); return nil }
	var budgetError *StatusError
	if _, err := disk.BFSBatches(ctx, 0, EngineCPU, disabled, unexpected); !errors.As(err, &budgetError) || budgetError.Status != StatusBudgetExceeded || budgetError.Status.String() != "budget_exceeded" {
		t.Fatalf("unexpected zero scratch limit status: %v", err)
	}
	if _, err := disk.BFSBatches(ctx, 0, EngineCPU, opts, nil); !errors.Is(err, ErrInvalidConfig) {
		t.Fatal(err)
	}
	if _, err := disk.ExplainBFSBatches(ctx, 0, Engine(77), opts); !errors.Is(err, ErrInvalidConfig) {
		t.Fatal(err)
	}
	if _, err := disk.ExplainBFSBatches(ctx, 0, EngineCPU, BatchOptions{ScratchDir: "bad\x00path"}); !errors.Is(err, ErrInvalidConfig) {
		t.Fatal(err)
	}
	clean()
	stop := errors.New("stop")
	if _, err := disk.BFSBatches(ctx, 0, EngineCPU, opts, func(_ int, _ []uint32) error { return stop }); !errors.Is(err, stop) {
		t.Fatal(err)
	}
	clean()
	cancelled, cancel := context.WithCancel(ctx)
	defer cancel()
	calls := 0
	if _, err := disk.BFSBatches(cancelled, 0, EngineCPU, opts, func(_ int, _ []uint32) error { calls++; cancel(); return nil }); !errors.Is(err, context.Canceled) || calls != 1 {
		t.Fatalf("cancellation calls=%d err=%v", calls, err)
	}
	if _, err := disk.BFSBatches(cancelled, 0, EngineCPU, opts, unexpected); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	clean()
	func() {
		defer func() {
			if recover() != stop {
				t.Fatal("lost callback panic")
			}
		}()
		_, _ = disk.BFSBatches(ctx, 0, EngineCPU, opts, func(_ int, _ []uint32) error { panic(stop) })
	}()
	clean()
	delivered := 0
	report, err := disk.BFSBatches(ctx, 0, EngineCPU, opts, func(first int, values []uint32) error {
		if first == 0 {
			// No graph read lock may survive into a user callback.
			if err := disk.Close(); err != nil {
				return err
			}
		}
		if first != delivered || len(values) == 0 || len(values) > 1024 {
			t.Fatalf("range %d/%d", first, len(values))
		}
		for _, hop := range values {
			want := uint32(math.MaxUint32)
			switch delivered {
			case 0:
				want = 0
			case 2048:
				want = 1
			case 8192:
				want = 2
			}
			if hop != want {
				t.Fatalf("node %d distance %d want %d", delivered, hop, want)
			}
			delivered++
		}
		return nil
	})
	if err != nil || delivered != 8193 || report.OutputBatches != 9 || report.IO.Writes == 0 || report.IO.Reads == 0 || report.Work.VisitedNodes != 3 {
		t.Fatalf("BFS report %+v nodes=%d err=%v", report, delivered, err)
	}
	clean()
	if _, err := disk.BFSBatches(ctx, 0, EngineCPU, opts, unexpected); !errors.Is(err, ErrClosedHandle) {
		t.Fatal(err)
	}
}

func TestBFSBatchesSplitHub(t *testing.T) {
	ctx := context.Background()
	const nodes = 16391
	edges := make([]Edge, nodes-1)
	for i := range edges {
		edges[i] = Edge{Src: 0, Dst: uint32(i + 1), Weight: 1}
	}
	mem, err := ImportEdges(ctx, edges, true, nodes)
	if err != nil {
		t.Fatal(err)
	}
	defer mem.Close()
	prefix := filepath.Join(t.TempDir(), "star")
	if err := mem.ExportIPC(ctx, prefix); err != nil {
		t.Fatal(err)
	}
	graph, err := ImportIPC(ctx, prefix, CatalogOptions{Mode: "lazy", ChunkNodes: nodes})
	if err != nil {
		t.Fatal(err)
	}
	defer graph.Close()
	limit := uint64(120000)
	checked := 0
	report, err := graph.BFSBatches(ctx, 0, EngineCPU, BatchOptions{HostLimitBytes: &limit}, func(first int, values []uint32) error {
		if first != checked {
			t.Fatalf("expected batch at %d, got %d", checked, first)
		}
		for _, d := range values {
			if (checked == 0 && d != 0) || (checked != 0 && d != 1) {
				t.Fatalf("unexpected hop count at %d: %d", checked, d)
			}
			checked++
		}
		return nil
	})
	plan := report.Plan
	work := report.Work
	if err != nil || checked != nodes || plan.EdgePageEntries == nil || *plan.EdgePageEntries != 1024 ||
		work.PagesRead != 17 || work.ChunksRead != 1 || work.EdgesScanned != nodes-1 || plan.Storage != "resident" {
		t.Fatalf("split hub: %+v, %v", report, err)
	}
}

func TestBFSBatchesCache(t *testing.T) {
	ctx := context.Background()
	mem, err := ImportEdges(ctx, []Edge{{Src: 0, Dst: 256, Weight: 1}, {Src: 256, Dst: 1, Weight: 1}, {Src: 1, Dst: 257, Weight: 1}, {Src: 257, Dst: 2, Weight: 1}}, true, 519)
	if err != nil {
		t.Fatal(err)
	}
	defer mem.Close()
	prefix := filepath.Join(t.TempDir(), "snapshot")
	if err := mem.ExportIPC(ctx, prefix); err != nil {
		t.Fatal(err)
	}
	graph, err := ImportIPC(ctx, prefix, CatalogOptions{Mode: "lazy", ChunkNodes: 256})
	if err != nil {
		t.Fatal(err)
	}
	defer graph.Close()
	zero, on := uint64(0), uint64(65536)
	for _, tc := range []struct {
		limit *uint64
		reads uint64
	}{{&zero, 5}, {nil, 4}, {&on, 2}} {
		result, err := graph.BFSBatches(ctx, 0, EngineCPU, BatchOptions{ChunkCacheLimitBytes: tc.limit}, func(_ int, v []uint32) error {
			if v[2] != 4 || v[257] != 3 || v[518] != math.MaxUint32 {
				t.Fatal("bad BFS distances")
			}
			return nil
		})
		if err != nil || result.Work.ChunksRead != tc.reads || result.Work.ChunkCacheHits != 5-tc.reads ||
			result.Plan.ContractVersion != 3 || result.Plan.EdgePageEntries != nil || result.Work.PagesRead != tc.reads || result.Work.EdgesScanned != 4 {
			t.Fatalf("cache got %+v, %v", result, err)
		}
	}
}

func TestBFSBatchesCancelDuringTraversal(t *testing.T) {
	// Alternate between far-away distance pages to force a write on every
	// step. The first private scratch file proves native traversal has begun.
	const half = 8192
	edges := make([]Edge, 0, 2*half)
	for i := uint32(0); i < half; i++ {
		edges = append(edges, Edge{Src: i, Dst: half + i, Weight: 1})
		if i+1 < half {
			edges = append(edges, Edge{Src: half + i, Dst: i + 1, Weight: 1})
		}
	}
	ctx := context.Background()
	mem, err := ImportEdges(ctx, edges, true, 2*half)
	if err != nil {
		t.Fatal(err)
	}
	defer mem.Close()
	prefix := filepath.Join(t.TempDir(), "alternating")
	if err := mem.ExportIPC(ctx, prefix); err != nil {
		t.Fatal(err)
	}
	graph, err := ImportIPC(ctx, prefix, CatalogOptions{Mode: "lazy", ChunkNodes: 128})
	if err != nil {
		t.Fatal(err)
	}
	defer graph.Close()
	plan, err := graph.ExplainBFSBatches(ctx, 0, EngineCPU, BatchOptions{})
	if err != nil {
		t.Fatal(err)
	}
	host := (plan.FrontierBytes + plan.WindowBytes + 13000) * 5 / 4
	opts := BatchOptions{HostLimitBytes: &host, ScratchDir: t.TempDir()}
	ctx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	result := make(chan error, 1)
	go func() {
		reader, err := graph.openBFS(ctx, 0, EngineCPU, opts)
		if reader != nil {
			reader.Close()
		}
		result <- err
	}()
	ticker := time.NewTicker(time.Millisecond)
	defer ticker.Stop()
	for {
		select {
		case err := <-result:
			t.Fatalf("traversal stopped before cancellation: %v", err)
		case <-ticker.C:
			files, err := os.ReadDir(opts.ScratchDir)
			if err != nil {
				t.Fatal(err)
			}
			if len(files) == 0 {
				continue
			}
			cancel()
			if err := <-result; !errors.Is(err, context.Canceled) {
				t.Fatalf("native open did not observe cancellation: %v", err)
			}
			if files, err := os.ReadDir(opts.ScratchDir); err != nil || len(files) != 0 {
				t.Fatalf("scratch after cancellation %v, %v", files, err)
			}
			return
		}
	}
}
