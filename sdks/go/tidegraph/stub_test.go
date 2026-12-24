//go:build !tidegraph_cgo

package tidegraph

import (
	"context"
	"errors"
	"testing"
)

func TestLocalAPIRequiresCgoBuild(t *testing.T) {
	ctx := context.Background()

	if _, err := ImportEdges(ctx, []Edge{{Src: 0, Dst: 1, Weight: 1}}, false, 0); !errors.Is(err, ErrCgoNotEnabledBuild) {
		t.Fatalf("ImportEdges error = %v, want ErrCgoNotEnabledBuild", err)
	}
	if _, err := ImportCSR(ctx, 2, []int64{0, 1, 1}, []uint32{1, 0}, []float32{1, 1}); !errors.Is(err, ErrCgoNotEnabledBuild) {
		t.Fatalf("ImportCSR error = %v, want ErrCgoNotEnabledBuild", err)
	}
	if _, err := LoadFeaturesCSV(ctx, "features.csv", FeatureCSVOptions{HasHeader: true}); !errors.Is(err, ErrCgoNotEnabledBuild) {
		t.Fatalf("LoadFeaturesCSV error = %v, want ErrCgoNotEnabledBuild", err)
	}
	if _, err := Version(); !errors.Is(err, ErrCgoNotEnabledBuild) {
		t.Fatalf("Version() error = %v, want ErrCgoNotEnabledBuild", err)
	}
}
