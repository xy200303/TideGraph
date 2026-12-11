//go:build !tidegraph_cgo

package tidegraph

import (
	"context"
	"errors"
	"testing"
)

// The default build has no native library, so every local entrypoint must say so instead of
// returning zero values that look like successes.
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
}

func TestStatusStringer(t *testing.T) {
	if StatusBackendUnavailable.String() != "backend_unavailable" {
		t.Fatalf("unexpected status name %q", StatusBackendUnavailable.String())
	}
	if Status(42).String() != "status(42)" {
		t.Fatalf("unexpected fallback name %q", Status(42).String())
	}
}

// Without the native library there is no version to report.
func TestVersionWithoutNativeLibrary(t *testing.T) {
	if _, err := Version(); !errors.Is(err, ErrCgoNotEnabledBuild) {
		t.Fatalf("Version() error = %v, want ErrCgoNotEnabledBuild", err)
	}
}
