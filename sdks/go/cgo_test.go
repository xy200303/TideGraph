//go:build tidegraph_cgo

package tidegraph

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"testing"
)

// Two triangles joined by one bridge edge: 0-1-2 and 3-4-5, bridge 2-3.
const twoTrianglesCSV = "src,dst\n0,1\n1,2\n0,2\n3,4\n4,5\n3,5\n2,3\n"

func writeCSV(t *testing.T, body string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "edges.csv")
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatalf("write csv: %v", err)
	}
	return path
}

func TestCgoImportAndAlgorithms(t *testing.T) {
	ctx := context.Background()
	g, err := ImportCSV(ctx, writeCSV(t, twoTrianglesCSV), true, ',', false)
	if err != nil {
		t.Fatalf("ImportCSV: %v", err)
	}
	defer g.Close()

	if g.Nodes != 6 {
		t.Fatalf("Nodes = %d, want 6", g.Nodes)
	}

	scores, err := g.PageRank(ctx, 0.85, 100, 1e-6, EngineCPU)
	if err != nil {
		t.Fatalf("PageRank: %v", err)
	}
	var sum float64
	for _, s := range scores {
		sum += float64(s)
	}
	if len(scores) != 6 || math.Abs(sum-1) > 1e-4 {
		t.Fatalf("PageRank: len=%d sum=%f, want len 6 and sum 1", len(scores), sum)
	}

	comps, err := g.WCC(ctx, EngineCPU)
	if err != nil {
		t.Fatalf("WCC: %v", err)
	}
	for i := 1; i < len(comps); i++ {
		if comps[i] != comps[0] {
			t.Fatalf("WCC labels %v, want one component", comps)
		}
	}

	labels, q, err := g.Leiden(ctx, 1.0, EngineCPU)
	if err != nil {
		t.Fatalf("Leiden: %v", err)
	}
	if labels[0] != labels[1] || labels[1] != labels[2] || labels[3] != labels[4] || labels[4] != labels[5] || labels[0] == labels[3] {
		t.Fatalf("Leiden labels %v, want the two triangles as two communities", labels)
	}
	if q <= 0 {
		t.Fatalf("modularity = %f, want > 0", q)
	}

	sub, err := g.Subgraph(ctx, []uint32{0}, 1)
	if err != nil {
		t.Fatalf("Subgraph: %v", err)
	}
	defer sub.Close()
	if sub.Nodes != 3 {
		t.Fatalf("1-hop subgraph of node 0 has %d nodes, want 3", sub.Nodes)
	}
}

func TestCgoClosedHandle(t *testing.T) {
	ctx := context.Background()
	g, err := ImportCSV(ctx, writeCSV(t, twoTrianglesCSV), true, ',', false)
	if err != nil {
		t.Fatalf("ImportCSV: %v", err)
	}
	if err := g.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := g.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if _, err := g.PageRank(ctx, 0.85, 10, 1e-6, EngineCPU); err != ErrClosedHandle {
		t.Fatalf("PageRank after Close: %v, want ErrClosedHandle", err)
	}
}

// The test library is built without the gpu feature, so an explicit GPU request must fail
// instead of silently running on the CPU.
func TestCgoExplicitGPUFailsWithoutGPUBuild(t *testing.T) {
	ctx := context.Background()
	g, err := ImportCSV(ctx, writeCSV(t, twoTrianglesCSV), true, ',', false)
	if err != nil {
		t.Fatalf("ImportCSV: %v", err)
	}
	defer g.Close()

	if _, err := g.PageRank(ctx, 0.85, 10, 1e-6, EngineGPU); err == nil {
		t.Fatal("PageRank with EngineGPU succeeded on a CPU-only build, want an error")
	}
}

// Version reports the native library version, which tracks the Cargo manifest rather than
// being duplicated in Go source.
func TestCgoVersion(t *testing.T) {
	v, err := Version()
	if err != nil {
		t.Fatalf("Version: %v", err)
	}
	if !regexp.MustCompile(`^[0-9]+\.[0-9]+\.[0-9]+`).MatchString(v) {
		t.Fatalf("Version() = %q, want a semantic version", v)
	}
}

// The extended API mirrors the C ABI: queries, structural operators and typed status errors.
func TestCgoExtendedAPI(t *testing.T) {
	ctx := context.Background()
	g, err := ImportCSV(ctx, writeCSV(t, twoTrianglesCSV), true, ',', false)
	if err != nil {
		t.Fatalf("ImportCSV: %v", err)
	}
	defer g.Close()

	if degree, err := g.Degree(ctx, 0); err != nil || degree != 2 {
		t.Fatalf("Degree = (%d, %v), want (2, nil)", degree, err)
	}
	if exists, err := g.HasEdge(ctx, 0, 1); err != nil || !exists {
		t.Fatalf("HasEdge = (%v, %v), want (true, nil)", exists, err)
	}
	ids, weights, err := g.Neighbors(ctx, 0)
	if err != nil || len(ids) != 2 || len(weights) != 2 {
		t.Fatalf("Neighbors = (%v, %v, %v), want two entries", ids, weights, err)
	}

	histogram, err := g.DegreeHistogram(ctx)
	if err != nil {
		t.Fatalf("DegreeHistogram: %v", err)
	}
	var total uint64
	for _, count := range histogram {
		total += count
	}
	if total != 6 {
		t.Fatalf("DegreeHistogram sums to %d, want 6", total)
	}

	indptr, err := g.IndPtr(ctx)
	if err != nil || len(indptr) != 7 {
		t.Fatalf("IndPtr = (%d entries, %v), want 7", len(indptr), err)
	}
	indices, err := g.Indices(ctx)
	if err != nil || len(indices) != g.Edges {
		t.Fatalf("Indices = (%d, %v), want %d", len(indices), err, g.Edges)
	}
	if _, err := g.Weights(ctx); err != nil {
		t.Fatalf("Weights: %v", err)
	}

	if cut, err := g.ArticulationPoints(ctx, EngineCPU); err != nil || len(cut) != 2 {
		t.Fatalf("ArticulationPoints = (%v, %v), want 2 cut vertices", cut, err)
	}
	if bridges, err := g.Bridges(ctx, EngineCPU); err != nil || len(bridges) != 1 {
		t.Fatalf("Bridges = (%v, %v), want 1 bridge", bridges, err)
	}
	if forest, err := g.MST(ctx, EngineCPU); err != nil || len(forest) != 5 {
		t.Fatalf("MST = (%d edges, %v), want 5", len(forest), err)
	}
	path, err := g.AStar(ctx, 0, 5, EngineCPU)
	if err != nil || !path.Found || len(path.Path) != 4 {
		t.Fatalf("AStar = (%+v, %v), want 0-2-3-5", path, err)
	}
	triangles, err := g.Triangles(ctx, EngineCPU)
	if err != nil || triangles.Total != 2 {
		t.Fatalf("Triangles = (%+v, %v), want 2", triangles, err)
	}

	if _, err := g.Transpose(ctx); err != nil {
		t.Fatalf("Transpose: %v", err)
	}
	sub, err := g.InducedSubgraph(ctx, []uint32{0, 1})
	if err != nil || sub.Edges != 2 {
		t.Fatalf("InducedSubgraph = (%v, %v), want 2 edges", sub, err)
	}
	defer sub.Close()
	filtered, err := g.FilterEdges(ctx, 1.1)
	if err != nil || filtered.Edges != 0 {
		t.Fatalf("FilterEdges = (%v, %v), want 0 edges", filtered, err)
	}
	defer filtered.Close()

	_, err = g.Degree(ctx, 999)
	var statusErr *StatusError
	if !errors.As(err, &statusErr) || statusErr.Status != StatusInvalidArgument {
		t.Fatalf("Degree(999) error = %v, want StatusInvalidArgument", err)
	}
}

// Same canonical graph and numbers as the Python and C++ parity suites.
func TestCgoCrossSDKParityFixture(t *testing.T) {
	ctx := context.Background()
	g, err := ImportCSV(ctx, writeCSV(t, twoTrianglesCSV), true, ',', false)
	if err != nil {
		t.Fatalf("ImportCSV: %v", err)
	}
	defer g.Close()

	if g.Nodes != 6 || g.Edges != 14 {
		t.Fatalf("nodes/edges = (%d, %d), want (6, 14)", g.Nodes, g.Edges)
	}
	if triangles, err := g.Triangles(ctx, EngineCPU); err != nil || triangles.Total != 2 {
		t.Fatalf("triangles = (%+v, %v), want 2", triangles, err)
	}
	if components, err := g.WCC(ctx, EngineCPU); err != nil || len(uniqueU32(components)) != 1 {
		t.Fatalf("wcc = (%v, %v), want one component", components, err)
	}
	if bridges, err := g.Bridges(ctx, EngineCPU); err != nil || len(bridges) != 1 {
		t.Fatalf("bridges = (%v, %v), want 1", bridges, err)
	}
	if cut, err := g.ArticulationPoints(ctx, EngineCPU); err != nil || len(cut) != 2 {
		t.Fatalf("articulation points = (%v, %v), want 2", cut, err)
	}
	scores, err := g.PageRank(ctx, 0.85, 100, 1e-6, EngineCPU)
	if err != nil {
		t.Fatalf("PageRank: %v", err)
	}
	var sum float64
	for _, score := range scores {
		sum += float64(score)
	}
	if math.Abs(sum-1.0) > 1e-4 {
		t.Fatalf("pagerank sums to %f, want 1", sum)
	}
	path, err := g.AStar(ctx, 0, 5, EngineCPU)
	if err != nil || !path.Found || len(path.Path) != 4 || path.Path[1] != 2 {
		t.Fatalf("astar = (%+v, %v), want 0-2-3-5", path, err)
	}
}

func uniqueU32(values []uint32) map[uint32]struct{} {
	seen := make(map[uint32]struct{}, len(values))
	for _, value := range values {
		seen[value] = struct{}{}
	}
	return seen
}

func TestCgoDynamicTemporalAndF16KNN(t *testing.T) {
	ctx := context.Background()
	g, err := ImportTemporalEdges(
		ctx,
		[]TemporalEdge{
			{Src: 0, Dst: 1, Weight: 1.0, TimestampMs: 1000},
			{Src: 1, Dst: 2, Weight: 2.0, TimestampMs: 2000},
			{Src: 2, Dst: 0, Weight: 1.5, TimestampMs: 3000},
		},
		true,
		4,
	)
	if err != nil {
		t.Fatalf("ImportTemporalEdges: %v", err)
	}
	defer g.Close()

	if err := g.AddTemporalEdges(ctx, []TemporalEdge{
		{Src: 2, Dst: 3, Weight: 0.8, TimestampMs: 4000},
	}); err != nil {
		t.Fatalf("AddTemporalEdges: %v", err)
	}
	if pending, err := g.PendingDeltaEdges(ctx); err != nil || pending == 0 {
		t.Fatalf("PendingDeltaEdges = (%d, %v), want > 0", pending, err)
	}
	if err := g.RemoveEdges(ctx, []Edge{{Src: 0, Dst: 1}}); err != nil {
		t.Fatalf("RemoveEdges: %v", err)
	}
	if has, err := g.HasEdge(ctx, 0, 1); err != nil || has {
		t.Fatalf("HasEdge(0,1) after RemoveEdges = (%v, %v), want (false, nil)", has, err)
	}
	if err := g.Compact(ctx); err != nil {
		t.Fatalf("Compact: %v", err)
	}
	if pending, err := g.PendingDeltaEdges(ctx); err != nil || pending != 0 {
		t.Fatalf("PendingDeltaEdges after Compact = (%d, %v), want (0, nil)", pending, err)
	}

	sliced, err := g.FilterTimeWindow(ctx, 1500, 3500)
	if err != nil {
		t.Fatalf("FilterTimeWindow: %v", err)
	}
	defer sliced.Close()
	if sliced.Edges != 2 {
		t.Fatalf("FilterTimeWindow Edges = %d, want 2", sliced.Edges)
	}

	xs, ys, err := g.LayoutForceAtlas2(ctx, 30, nil)
	if err != nil || len(xs) != 4 || len(ys) != 4 {
		t.Fatalf("LayoutForceAtlas2 = (len=%d/%d, %v), want 4 coords", len(xs), len(ys), err)
	}
	htmlPath := filepath.Join(t.TempDir(), "viz.html")
	if err := g.ExportHTML(ctx, htmlPath, HTMLExportOptions{MaxNodes: 100, MaxEdges: 500}); err != nil {
		t.Fatalf("ExportHTML: %v", err)
	}
	if stat, err := os.Stat(htmlPath); err != nil || stat.Size() == 0 {
		t.Fatalf("ExportHTML output invalid: (%v, %v)", stat, err)
	}

	vs, err := LoadVectors(ctx, []float32{
		1.0, 0.0, 0.0,
		0.95, 0.05, 0.0,
		0.0, 1.0, 0.0,
		0.0, 0.95, 0.05,
	}, 3)
	if err != nil {
		t.Fatalf("LoadVectors: %v", err)
	}
	defer vs.Close()

	knn, err := vs.BuildCosineKNNF16(ctx, BuildOptions{TopK: 1, Threshold: 0.5, Engine: EngineCPU})
	if err != nil {
		t.Fatalf("BuildCosineKNNF16: %v", err)
	}
	defer knn.Close()
	if has, err := knn.HasEdge(ctx, 0, 1); err != nil || !has {
		t.Fatalf("BuildCosineKNNF16 HasEdge(0,1) = (%v, %v), want (true, nil)", has, err)
	}
}
