//go:build tidegraph_cgo && cgo

package tidegraph

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestWCCBatches(t *testing.T) {
	ctx := context.Background()
	mem, err := ImportEdges(ctx, []Edge{{Src: 0, Dst: 2048, Weight: 1}, {Src: 8192, Dst: 2048, Weight: 1}}, true, 8193)
	if err != nil {
		t.Fatal(err)
	}
	defer mem.Close()
	path := filepath.Join(t.TempDir(), "graph")
	if err = mem.ExportIPC(ctx, path); err != nil {
		t.Fatal(err)
	}
	disk, err := ImportIPC(ctx, path, CatalogOptions{Mode: "lazy", ChunkNodes: 128})
	if err != nil {
		t.Fatal(err)
	}
	defer disk.Close()
	capBytes := uint64(23000)
	opts := BatchOptions{HostLimitBytes: &capBytes, ScratchDir: t.TempDir()}
	plan, err := disk.ExplainWCCBatches(ctx, EngineCPU, opts)
	if err != nil || plan.Storage != "paged" || plan.Kernel != "wcc_ooc_paged" || plan.LabelBytes != 4*8193 || plan.MaxFrames != 1 || plan.ContractVersion != 2 || plan.EdgePageEntries != nil {
		t.Fatalf("unexpected plan %+v %v", plan, err)
	}
	stop := errors.New("stop")
	if _, err = disk.WCCBatches(ctx, EngineCPU, opts, func(int, []uint32) error { return stop }); !errors.Is(err, stop) {
		t.Fatal(err)
	}
	count := 0
	stats, err := disk.WCCBatches(ctx, EngineCPU, opts, func(first int, labels []uint32) error {
		if first != count {
			t.Fatal(first)
		}
		if first == 0 {
			if err := disk.Close(); err != nil {
				return err
			}
		}
		for _, label := range labels {
			want := uint32(count)
			if count > 2048 {
				want--
			}
			if count == 2048 || count == 8192 {
				want = 0
			}
			if label != want {
				t.Fatalf("node %d got %d want %d", count, label, want)
			}
			count++
		}
		return nil
	})
	if err != nil || stats.OutputBatches != 9 || count != 8193 || stats.Work.Components != 8191 || stats.Work.PagesRead != 65 || stats.IO.Writes == 0 {
		t.Fatalf("unexpected report %+v %v", stats, err)
	}
	if files, err := os.ReadDir(opts.ScratchDir); err != nil || len(files) != 0 {
		t.Fatalf("leaked scratch files %v %v", files, err)
	}
}
