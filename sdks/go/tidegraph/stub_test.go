//go:build !tidegraph_cgo || !cgo

package tidegraph

import (
	"context"
	"errors"
	"testing"
)

func TestLocalAPIRequiresCgoBuild(t *testing.T) {
	ctx := context.Background()

	if HasPostgresBackend() {
		t.Fatal("HasPostgresBackend() = true in non-cgo build, want false")
	}
	if HasRedbBackend() {
		t.Fatal("HasRedbBackend() = true in non-cgo build, want false")
	}
	if _, err := OpenMetaStore(ctx, "test.redb"); !errors.Is(err, ErrCgoNotEnabledBuild) {
		t.Fatalf("OpenMetaStore error = %v, want ErrCgoNotEnabledBuild", err)
	}
	if _, err := ImportEdges(ctx, []Edge{{Src: 0, Dst: 1, Weight: 1}}, false, 0); !errors.Is(err, ErrCgoNotEnabledBuild) {
		t.Fatalf("ImportEdges error = %v, want ErrCgoNotEnabledBuild", err)
	}
	if _, err := ImportCSR(ctx, 2, []int64{0, 1, 1}, []uint32{1, 0}, []float32{1, 1}); !errors.Is(err, ErrCgoNotEnabledBuild) {
		t.Fatalf("ImportCSR error = %v, want ErrCgoNotEnabledBuild", err)
	}
	if _, err := LoadFeaturesCSV(ctx, "features.csv", FeatureLoadOptions{HasHeader: true}); !errors.Is(err, ErrCgoNotEnabledBuild) {
		t.Fatalf("LoadFeaturesCSV error = %v, want ErrCgoNotEnabledBuild", err)
	}
	if _, err := ImportPG(ctx, "host=127.0.0.1", "SELECT 0, 1", true); !errors.Is(err, ErrCgoNotEnabledBuild) {
		t.Fatalf("ImportPG error = %v, want ErrCgoNotEnabledBuild", err)
	}
	if _, err := ImportPGWithOptions(ctx, "host=127.0.0.1", "SELECT 0, 1", PGEdgeOptions{Directed: true}); !errors.Is(err, ErrCgoNotEnabledBuild) {
		t.Fatalf("ImportPGWithOptions error = %v, want ErrCgoNotEnabledBuild", err)
	}
	if _, err := PreflightPG(ctx, "host=127.0.0.1", "SELECT 0, 1", PGEdgeOptions{}, 0); !errors.Is(err, ErrCgoNotEnabledBuild) {
		t.Fatalf("PreflightPG error = %v, want ErrCgoNotEnabledBuild", err)
	}
	if _, err := ImportPGWithOptions(ctx, "host=127.0.0.1", "SELECT 0, 1", PGEdgeOptions{Mode: "lazy"}); !errors.Is(err, ErrCgoNotEnabledBuild) {
		t.Fatalf("ImportPGWithOptions error = %v, want ErrCgoNotEnabledBuild", err)
	}
	if _, err := LoadVectorsPG(ctx, "host=127.0.0.1", "SELECT id, emb FROM docs"); !errors.Is(err, ErrCgoNotEnabledBuild) {
		t.Fatalf("LoadVectorsPG error = %v, want ErrCgoNotEnabledBuild", err)
	}
	if _, err := ExportPG(ctx, nil, "host=127.0.0.1", "edges"); !errors.Is(err, ErrInvalidConfig) {
		t.Fatalf("ExportPG(nil) error = %v, want ErrInvalidConfig", err)
	}
	if _, err := ExportNodeScoresPG(ctx, nil, "host=127.0.0.1", "scores", nil); !errors.Is(err, ErrInvalidConfig) {
		t.Fatalf("ExportNodeScoresPG(nil) error = %v, want ErrInvalidConfig", err)
	}
	if _, err := ExportNodeLabelsPG(ctx, nil, "host=127.0.0.1", "labels", nil); !errors.Is(err, ErrInvalidConfig) {
		t.Fatalf("ExportNodeLabelsPG(nil) error = %v, want ErrInvalidConfig", err)
	}
	if err := CompactToIPC(ctx, nil, "snap"); !errors.Is(err, ErrInvalidConfig) {
		t.Fatalf("CompactToIPC(nil) error = %v, want ErrInvalidConfig", err)
	}
	if _, err := Version(); !errors.Is(err, ErrCgoNotEnabledBuild) {
		t.Fatalf("Version() error = %v, want ErrCgoNotEnabledBuild", err)
	}
}
