//go:build tidegraph_cgo && cgo

package tidegraph

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strings"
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

func TestCgoVersion(t *testing.T) {
	v, err := Version()
	if err != nil {
		t.Fatalf("Version: %v", err)
	}
	if !regexp.MustCompile(`^[0-9]+\.[0-9]+\.[0-9]+`).MatchString(v) {
		t.Fatalf("Version() = %q, want a semantic version", v)
	}
}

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
	rawPlan, err := g.ExplainMSTJSON(ctx, EngineCPU, MSTDefault)
	var plan struct {
		Algorithm string
		Kernel    string
	}
	if err != nil || json.Unmarshal([]byte(rawPlan), &plan) != nil || plan.Algorithm != "boruvka" || plan.Kernel != "mst_boruvka_cpu" {
		t.Fatalf("MST plan %s %v", rawPlan, err)
	}
	if _, err := g.MST(ctx, EngineCPU, "auto"); err == nil {
		t.Fatal("accepted invalid MST algorithm")
	}
	if forest, err := g.MST(ctx, EngineCPU, MSTBoruvka); err != nil || len(forest) != 5 {
		t.Fatalf("Boruvka: %v %v", forest, err)
	}
	forest, report, err := g.MSTWithReport(ctx, EngineCPU, MSTKruskal)
	var run struct {
		Plan struct {
			Kernel string `json:"kernel"`
		} `json:"plan"`
		Work struct {
			Calls int `json:"cpu_kernel_calls"`
		} `json:"work"`
	}
	if err != nil || len(forest) != 5 || json.Unmarshal([]byte(report), &run) != nil || run.Plan.Kernel != "mst_kruskal_cpu_rayon" || run.Work.Calls != 1 {
		t.Fatalf("MST = (%d edges, %s, %v)", len(forest), report, err)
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

	bf, err := g.BellmanFord(ctx, 0, EngineCPU)
	if err != nil || bf.HasNegativeCycle || len(bf.Distances) != 6 {
		t.Fatalf("BellmanFord = (%+v, %v)", bf, err)
	}
	ksp, err := g.KShortestPaths(ctx, 0, 5, 3, EngineCPU)
	if err != nil || len(ksp) < 2 {
		t.Fatalf("KShortestPaths = (%+v, %v)", ksp, err)
	}
	cyc, hasCyc, err := g.FindCycle(ctx, nil, EngineCPU)
	if err != nil || !hasCyc || len(cyc) < 3 {
		t.Fatalf("FindCycle = (%v, %v, %v)", cyc, hasCyc, err)
	}
	mf, err := g.MaxFlow(ctx, 0, 5, EngineCPU)
	if err != nil || mf.MaxFlow <= 0 || len(mf.SourcePartition) != 6 {
		t.Fatalf("MaxFlow = (%+v, %v)", mf, err)
	}
	kt, err := g.KTruss(ctx, EngineCPU)
	if err != nil || kt.MaxTruss != 3 {
		t.Fatalf("KTruss = (%+v, %v), want MaxTruss=3", kt, err)
	}
	col, err := g.GreedyColoring(ctx, EngineCPU)
	if err != nil || col.NumColors != 3 || len(col.Colors) != 6 {
		t.Fatalf("GreedyColoring = (%+v, %v), want 3 colors", col, err)
	}
	lp, err := g.LinkPrediction(ctx, []NodePair{{Src: 0, Dst: 1}}, LinkPredCommonNeighbors, EngineCPU)
	if err != nil || len(lp) != 1 || lp[0] != 1 {
		t.Fatalf("LinkPrediction = (%v, %v), want [1]", lp, err)
	}
	mwm, err := g.MaxWeightMatching(ctx, true, EngineCPU)
	if err != nil || len(mwm.Pairs) != 3 {
		t.Fatalf("MaxWeightMatching = (%+v, %v), want 3 matched pairs", mwm, err)
	}
	st, err := g.SteinerTree(ctx, []uint32{0, 5}, EngineCPU)
	if err != nil || len(st) != 3 {
		t.Fatalf("SteinerTree = (%+v, %v), want 3 tree edges", st, err)
	}
}

func uniqueU32(values []uint32) map[uint32]struct{} {
	seen := make(map[uint32]struct{}, len(values))
	for _, value := range values {
		seen[value] = struct{}{}
	}
	return seen
}

func TestCgoSubgraphRoutingAndReplay(t *testing.T) {
	ctx := context.Background()
	graph, err := ImportTemporalEdges(ctx, []TemporalEdge{
		{Src: 0, Dst: 1, Weight: 1, TimestampMs: 10},
		{Src: 1, Dst: 2, Weight: 2, TimestampMs: 20},
	}, true, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer graph.Close()
	_, rejected, err := graph.ContextSubgraphJSON(ctx, `{"anchors":[[2,1.0]],"engine":"gpu"}`)
	var st *StatusError
	if rejected != nil || !errors.As(err, &st) || (st.Status != StatusBackendUnavailable && st.Status != StatusBackendUnsupported) {
		t.Fatalf("explicit GPU query returned %v, %v", rejected, err)
	}
	const opts = `{"seeds":[[0,null]],"engine":"cpu","order":"strictly_increasing"}`
	_, sub, err := graph.CausalSubgraphJSON(ctx, opts)
	if err != nil {
		t.Fatal(err)
	}
	defer sub.Close()
	raw, replay, err := sub.CausalSubgraphJSON(ctx, opts)
	if err != nil {
		t.Fatal(err)
	}
	defer replay.Close()
	if replay.Nodes != 3 || replay.Edges != 2 || !strings.Contains(raw, `"timestamp_ms":20`) {
		t.Fatalf("temporal replay lost an event: %s", raw)
	}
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

func TestCgoTopKOptions(t *testing.T) {
	ctx := context.Background()
	v, err := LoadVectors(ctx, []float32{1, 1, 1, 1}, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	root := t.TempDir()
	opts := BuildOptions{TopK: 1, Threshold: 0.5, TileNodes: 2, Engine: EngineCPU, WorkDir: filepath.Join(root, "commits"), ReturnDiskScanned: true}
	for name, entries := range map[string]int{"union": 6, "mutual": 2} {
		opts.Neighbors = name
		opts.OutDir = filepath.Join(root, name)
		g, err := v.BuildCosineKNN(ctx, opts)
		if err != nil {
			t.Fatal(err)
		}
		defer g.Close()
		if g.IsDirected() || !g.IsDiskScanned() || g.NumEdges() != entries {
			t.Fatalf("wrong topology for %s", name)
		}
	}
	bad := BuildOptions{Engine: EngineCPU}
	if _, err := v.BuildCosineKNNF16(ctx, bad); err == nil {
		t.Fatal("zero K changed to a default")
	}
	opts.Neighbors = "bad"
	opts.OutDir = filepath.Join(root, "bad")
	if _, err = v.BuildCosineKNN(ctx, opts); err == nil {
		t.Fatal("accepted invalid neighbor policy")
	}
}

func TestCgoEdgeCounts(t *testing.T) {
	ctx := context.Background()
	g, err := ImportEdges(ctx, []Edge{
		{Src: 0, Dst: 1, Weight: 1.0},
		{Src: 0, Dst: 1, Weight: 2.0},
		{Src: 1, Dst: 1, Weight: 3.0},
		{Src: 1, Dst: 1, Weight: 4.0},
	}, false, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	counts, err := g.EdgeCounts(ctx)
	if err != nil || counts != (EdgeCounts{Entries: 6, Logical: 4, SelfLoops: 2}) {
		t.Fatalf("unexpected counts %v (error %v)", counts, err)
	}
}

func TestCgoDeltaOverlaySubgraphAndCompactToIPC(t *testing.T) {
	ctx := context.Background()
	g, err := ImportEdges(ctx, []Edge{
		{Src: 0, Dst: 1, Weight: 1.0},
		{Src: 1, Dst: 2, Weight: 1.0},
	}, true, 4)
	if err != nil {
		t.Fatalf("ImportEdges: %v", err)
	}
	defer g.Close()

	// Buffer mutations in DeltaOverlay without calling Compact().
	if err := g.AddEdges(ctx, []Edge{{Src: 2, Dst: 3, Weight: 2.5}}); err != nil {
		t.Fatalf("AddEdges: %v", err)
	}
	if err := g.RemoveEdges(ctx, []Edge{{Src: 0, Dst: 1}}); err != nil {
		t.Fatalf("RemoveEdges: %v", err)
	}

	// Local Subgraph must see added (2->3) and skip tombstoned (0->1) without compacting base CSR.
	sub, err := g.Subgraph(ctx, []uint32{1}, 2)
	if err != nil {
		t.Fatalf("Subgraph on uncompacted delta: %v", err)
	}
	defer sub.Close()
	if sub.Nodes != 3 || sub.Edges != 2 {
		t.Fatalf("Subgraph nodes/edges = (%d, %d), want (3, 2)", sub.Nodes, sub.Edges)
	}
	if pending, err := g.PendingDeltaEdges(ctx); err != nil || pending == 0 {
		t.Fatalf("PendingDeltaEdges after Subgraph = (%d, %v), want > 0 (zero base compaction)", pending, err)
	}

	// Stream linear merge directly to Arrow IPC and memory-map it back.
	ipcPrefix := filepath.Join(t.TempDir(), "delta_snap")
	if err := CompactToIPC(ctx, g, ipcPrefix); err != nil {
		t.Fatalf("CompactToIPC: %v", err)
	}
	report, err := PreflightCatalogJSON(ctx, ipcPrefix, "ipc", CatalogOptions{})
	if err != nil || !strings.Contains(report, "peak_host_bytes") {
		t.Fatalf("IPC probe %q, %v", report, err)
	}
	var limit uint64
	if _, err := ImportIPC(ctx, ipcPrefix, CatalogOptions{Mode: "full", HostLimitBytes: &limit}); err == nil {
		t.Fatal("IPC ignored host limit")
	}
	reloaded, err := ImportIPC(ctx, ipcPrefix, CatalogOptions{Mode: "lazy", ChunkNodes: 1})
	if err != nil {
		t.Fatalf("ImportIPC: %v", err)
	}
	defer reloaded.Close()

	if has01, err := reloaded.HasEdge(ctx, 0, 1); err != nil || has01 {
		t.Fatalf("reloaded HasEdge(0,1) = (%v, %v), want (false, nil)", has01, err)
	}
	if w23, ok, err := reloaded.EdgeWeight(ctx, 2, 3); err != nil || !ok || math.Abs(float64(w23-2.5)) > 1e-5 {
		t.Fatalf("reloaded EdgeWeight(2,3) = (%v, %v, %v), want (2.5, true, nil)", w23, ok, err)
	}
}

func TestCgoDiskEditAndCompaction(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	prefix := filepath.Join(root, "base")
	next := filepath.Join(root, "next")
	graph, err := ImportEdges(ctx, []Edge{{Src: 0, Dst: 1, Weight: 2}}, true, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer graph.Close()
	if err = graph.CompactToIPC(ctx, prefix); err != nil {
		t.Fatal(err)
	}
	disk, err := ImportIPC(ctx, prefix, CatalogOptions{Mode: "lazy", ChunkNodes: 1})
	if err != nil {
		t.Fatal(err)
	}
	defer disk.Close()
	if err = disk.RemoveEdgesByID(ctx, nil, nil); err == nil {
		t.Fatal("accepted missing Arrow struct")
	}
	if err = disk.AddEdges(ctx, []Edge{{Src: 1, Dst: 2, Weight: 3}}); err != nil {
		t.Fatal(err)
	}
	stopped, stop := context.WithCancel(ctx)
	stop()
	if err = disk.CompactDisk(stopped, next); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled compaction: %v", err)
	}
	live, cancel := context.WithCancel(ctx)
	defer cancel()
	if err = disk.CompactDisk(live, next); err != nil {
		t.Fatal(err)
	}
	if n, err := disk.PendingDeltaEdges(ctx); err != nil || n != 0 || disk.Edges != 2 || !disk.DiskScanned {
		t.Fatalf("pending=%d edges=%d err=%v", n, disk.Edges, err)
	}
	for name, want := range map[string]int{prefix: 1, next: 2} {
		g, err := ImportIPC(ctx, name, CatalogOptions{Mode: "lazy", ChunkNodes: 2})
		if err != nil {
			t.Fatal(err)
		}
		defer g.Close()
		if g.Edges != want {
			t.Fatalf("%s got %d entries, want %d", name, g.Edges, want)
		}
	}
}

func TestCgoPostgresWrappersValidation(t *testing.T) {
	ctx := context.Background()
	pw, err := ImportEdges(ctx, []Edge{
		{Src: 0, Dst: 1, Weight: 0.9},
		{Src: 1, Dst: 2, Weight: 0.9},
		{Src: 2, Dst: 3, Weight: 0.9},
	}, true, 4)
	if err != nil {
		t.Fatalf("ImportEdges: %v", err)
	}
	defer pw.Close()

	// Rust validates the local SQL and target arguments before looking up the connector.
	check := func(t *testing.T, query, target string, want Status) {
		t.Helper()
		checkStatus := func(name string, err error) {
			t.Helper()
			var stErr *StatusError
			if !errors.As(err, &stErr) || stErr.Status != want {
				t.Errorf("%s error = %v, want StatusError(%v)", name, err, want)
			}
		}

		const dsn = "host=127.0.0.1"
		_, err := ImportPG(ctx, dsn, query, true)
		checkStatus("ImportPG", err)
		_, err = ImportPGWithOptions(ctx, dsn, query, PGEdgeOptions{Directed: true})
		checkStatus("ImportPGWithOptions", err)
		_, err = ImportPGWithOptions(ctx, dsn, query, PGEdgeOptions{Mode: "lazy"})
		checkStatus("ImportPGWithOptions lazy", err)
		_, err = LoadVectorsPG(ctx, dsn, query)
		checkStatus("LoadVectorsPG", err)
		_, err = ExportPG(ctx, pw, dsn, target)
		checkStatus("ExportPG", err)
		_, err = ExportNodeScoresPG(ctx, pw, dsn, target, []float32{0.1, 0.2, 0.3, 0.4})
		checkStatus("ExportNodeScoresPG", err)
		_, err = ExportNodeLabelsPG(ctx, pw, dsn, target, []uint32{0, 0, 1, 1})
		checkStatus("ExportNodeLabelsPG", err)
	}
	t.Run("invalid_arguments", func(t *testing.T) {
		check(t, " ; ", "bad;name", StatusInvalidArgument)
	})
	if !HasPostgresBackend() {
		t.Run("backend_unavailable", func(t *testing.T) {
			check(t, "SELECT 0 AS src, 1 AS dst", "edges", StatusBackendUnavailable)
		})
	}
}

func TestCgoRoaringMasksAndMetaStore(t *testing.T) {
	ctx := context.Background()
	g, err := ImportCSV(ctx, writeCSV(t, twoTrianglesCSV), true, ',', false)
	if err != nil {
		t.Fatalf("ImportCSV: %v", err)
	}
	defer g.Close()

	mask, err := EncodeRoaring([]uint32{0, 1, 2})
	if err != nil || len(mask) == 0 {
		t.Fatalf("EncodeRoaring = (len=%d, %v), want non-empty", len(mask), err)
	}
	decoded, err := DecodeRoaring(mask)
	if err != nil || len(decoded) != 3 || decoded[0] != 0 || decoded[2] != 2 {
		t.Fatalf("DecodeRoaring = (%v, %v), want [0 1 2]", decoded, err)
	}

	sub, err := g.FilterNodesRoaring(ctx, mask)
	if err != nil {
		t.Fatalf("FilterNodesRoaring: %v", err)
	}
	defer sub.Close()
	if sub.Nodes != 3 || sub.Edges != 6 {
		t.Fatalf("FilterNodesRoaring nodes/edges = (%d, %d), want (3, 6)", sub.Nodes, sub.Edges)
	}

	khop, err := g.SubgraphRoaring(ctx, []uint32{2}, 2, mask)
	if err != nil {
		t.Fatalf("SubgraphRoaring: %v", err)
	}
	defer khop.Close()
	if khop.Nodes != 3 {
		t.Fatalf("SubgraphRoaring nodes = %d, want 3 (bridge 2-3 blocked by mask)", khop.Nodes)
	}

	bfs, err := g.BFSRoaring(ctx, 0, mask)
	if err != nil || bfs[3] != math.MaxUint32 {
		t.Fatalf("BFSRoaring = (%v, %v), want bfs[3]==MaxUint32", bfs, err)
	}
	pr, err := g.PageRankRoaring(ctx, mask, 0.85, 50, 1e-6)
	if err != nil || pr[3] != 0 {
		t.Fatalf("PageRankRoaring = (%v, %v), want pr[3]==0", pr, err)
	}
	ppr, err := g.PPRRoaring(ctx, []uint32{0}, mask, 0.85, 50, 1e-6)
	if err != nil || ppr[3] != 0 || ppr[0] <= ppr[1] {
		t.Fatalf("PPRRoaring = (%v, %v), want ppr[3]==0 and ppr[0]>ppr[1]", ppr, err)
	}
	labels, _, err := g.LeidenRoaring(ctx, mask, 1.0)
	if err != nil || labels[3] != math.MaxUint32 {
		t.Fatalf("LeidenRoaring = (%v, %v), want labels[3]==MaxUint32", labels, err)
	}

	dbPath := filepath.Join(t.TempDir(), "cgo_meta.redb")
	store, err := OpenMetaStore(ctx, dbPath)
	if !HasRedbBackend() {
		var stErr *StatusError
		if !errors.As(err, &stErr) || stErr.Status != StatusBackendUnavailable {
			t.Fatalf("OpenMetaStore without redb = %v, want StatusBackendUnavailable", err)
		}
		return
	}
	if err != nil {
		t.Fatalf("OpenMetaStore: %v", err)
	}
	defer store.Close()

	ids, err := store.InternNodes(ctx, []string{"doc:1", "doc:2", "doc:1"})
	if err != nil || len(ids) != 3 || ids[0] != 0 || ids[1] != 1 || ids[2] != 0 {
		t.Fatalf("InternNodes = (%v, %v), want [0 1 0]", ids, err)
	}
	if err := store.SetWatermark(ctx, "kg", 10, "snap_10"); err != nil {
		t.Fatalf("SetWatermark: %v", err)
	}
	wm, found, err := store.GetWatermark(ctx, "kg")
	if err != nil || !found || wm.LastSeqID != 10 {
		t.Fatalf("GetWatermark = (%+v, %v, %v), want LastSeqID=10", wm, found, err)
	}
	spIDs, err := store.InternSpaceNodes(ctx, "tenant1:kg", []string{"svc:a", "svc:b", "svc:a"})
	if err != nil || len(spIDs) != 3 || spIDs[0] != 0 || spIDs[1] != 1 || spIDs[2] != 0 {
		t.Fatalf("InternSpaceNodes = (%v, %v), want [0 1 0]", spIDs, err)
	}
	spKeys, err := store.ResolveSpaceNodes(ctx, "tenant1:kg", []uint32{1, 99, 0})
	if err != nil || len(spKeys) != 3 || spKeys[0] != "svc:b" || spKeys[1] != "" || spKeys[2] != "svc:a" {
		t.Fatalf("ResolveSpaceNodes = (%v, %v), want [svc:b \"\" svc:a]", spKeys, err)
	}
}

func TestCSVImportPlan(t *testing.T) {
	ctx := context.Background()
	path := writeCSV(t, "src,dst,weight,tick\na,b,0.5,-2\na,a,1.5,8\n")
	opts := CSVEdgeOptions{HasHeader: true, TimestampCol: "tick", CacheDir: filepath.Join(t.TempDir(), "index")}
	if _, err := PreflightCSV(ctx, path, opts, PreflightTarget{Operator: "bfs_batches", Algorithm: "kruskal"}); err == nil {
		t.Fatal("invalid solver accepted")
	}
	raw, err := PreflightCSV(ctx, path, opts, PreflightTarget{Operator: "wcc_batches"})
	if err != nil {
		t.Fatal(err)
	}
	var report struct {
		Recommendation string
		Stats          struct {
			Entries  int
			Temporal bool
		} `json:"source_stats"`
	}
	var plan struct {
		Kernel string `json:"resident_cpu_kernel"`
	}
	if err = json.Unmarshal([]byte(raw), &plan); err != nil || plan.Kernel == "" {
		t.Fatalf("missing target %s", raw)
	}
	if err = json.Unmarshal([]byte(raw), &report); err != nil || report.Recommendation != "full" || report.Stats.Entries != 3 || !report.Stats.Temporal {
		t.Fatalf("unexpected report %v %s", err, raw)
	}
	if _, err = os.Stat(opts.CacheDir); !os.IsNotExist(err) {
		t.Fatal("preflight created a cache")
	}
	for _, mode := range []string{"", "auto", "full", "lazy"} {
		opts.Mode = mode
		g, err := ImportCSVWithOptions(ctx, path, opts)
		if err != nil {
			t.Fatal(err)
		}
		if g.IsDiskScanned() != (mode == "lazy") {
			t.Errorf("wrong placement for %s", mode)
		}
		if err = g.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

func TestPGPreflightLocal(t *testing.T) {
	ctx := context.Background()
	report, err := PreflightPG(ctx, "password=hidden", "SELECT 1, 2 /*hidden*/", PGEdgeOptions{}, 0)
	if err != nil || strings.Contains(report, "hidden") || !strings.Contains(report, "PostgreSQL probe disabled") {
		t.Fatalf("unexpected preflight %q %v", report, err)
	}
	for _, opts := range []PGEdgeOptions{{ChunkNodes: -1}, {Mode: "full\x00lazy"}, {Mode: "scan"}} {
		if _, err := PreflightPG(ctx, "", "SELECT 1,2", opts, 0); err == nil {
			t.Fatal("invalid option accepted")
		}
	}
}

func TestScoreColumns(t *testing.T) {
	ctx := context.Background()
	g, err := ImportCSV(ctx, writeCSV(t, twoTrianglesCSV), true, ',', false)
	if err != nil {
		t.Fatalf("ImportCSV: %v", err)
	}
	defer g.Close()

	if g.Nodes != 6 {
		t.Fatalf("Nodes = %d, want 6", g.Nodes)
	}

	hubs, auth, err := g.HITS(ctx, 1, 0, EngineCPU)
	if err != nil {
		t.Fatal(err)
	}
	ev, err := g.EigenvectorCentrality(ctx, 1, 0, EngineCPU)
	if err != nil {
		t.Fatal(err)
	}
	katz, err := g.KatzCentrality(ctx, 0.1, 1.0, 1, 0, EngineCPU)
	if err != nil {
		t.Fatal(err)
	}
	ppr, err := g.PPR(ctx, []uint32{0}, 0.5, 1, 0, EngineCPU)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name   string
		values []float32
		want   float64
	}{
		{"hubs", hubs, 7 / math.Sqrt(198)}, {"authorities", auth, 3 / math.Sqrt(34)},
		{"eigenvector", ev, 3 / math.Sqrt(34)}, {"katz", katz, 1 / math.Sqrt(6)}, {"ppr", ppr, 0.25},
	} {
		if len(tc.values) != 6 || !(math.Abs(float64(tc.values[2])-tc.want) < 1e-6) {
			t.Fatalf("%s scores %v, want node 2 = %g", tc.name, tc.values, tc.want)
		}
	}
}

func TestVersionedRulePipeline(t *testing.T) {
	ctx := context.Background()
	g, err := BuildFromKernelJSON(ctx, `{"num_nodes":3}`, `{"ir_version":1,"weight_expr":{"op":"const","val":1},"top_k":1,"tile_nodes":2}`, RuleBuildOptions{Engine: EngineCPU})
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	mapped, err := g.MapEdgesKernelJSON(ctx, "", `{"ir_version":1,"weight_expr":{"op":"binary","func":"mul","lhs":{"op":"edge_weight"},"rhs":{"op":"const","val":2}}}`)
	if err != nil {
		t.Fatal(err)
	}
	defer mapped.Close()
	result, err := mapped.PropagateJSON(ctx, `{"ir_version":1,"message_expr":{"op":"binary","func":"mul","lhs":{"op":"current_state","side":"u"},"rhs":{"op":"edge_weight"}},"init_state":[1,2,3],"max_iters":1}`, EngineCPU)
	if err != nil {
		t.Fatal(err)
	}
	if len(result.States) != 3 || result.States[0] != 10 || result.States[1] != 2 || result.States[2] != 0 {
		t.Fatalf("unexpected propagated values %v", result.States)
	}
}

func TestStreamRuleRows(t *testing.T) {
	root := t.TempDir()
	ctx := context.Background()
	nodes := `{"num_nodes":3}`
	spec := `{"ir_version":1,"weight_expr":{"op":"const","val":1},"top_k":1,"tile_nodes":2}`
	opts := RuleBuildOptions{Engine: EngineCPU, WorkDir: filepath.Join(root, "commits")}
	if _, err := BuildFromKernelJSON(ctx, nodes, spec, opts); err == nil {
		t.Fatal("expected error without output")
	}
	for _, name := range []string{"first", "second"} {
		opts.OutDir = filepath.Join(root, name)
		g, err := BuildFromKernelJSON(ctx, nodes, spec, opts)
		if err != nil {
			t.Fatal(err)
		}
		if !g.IsDiskScanned() || g.NumNodes() != 3 || g.NumEdges() != 3 {
			t.Fatal("expected three disk-backed edges")
		}
		for u, v := range []uint32{1, 0, 0} {
			w, ok, err := g.EdgeWeight(ctx, uint32(u), v)
			if err != nil || !ok || w != 1 {
				t.Fatalf("row %d, weight %g, found %t, error %v", u, w, ok, err)
			}
		}
		if err := g.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

func TestFeaturePlacement(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	path := filepath.Join(root, "labels.csv")
	if err := os.WriteFile(path, []byte("id,tags\na,x|y|x\nb,\nc,y\n"), 0600); err != nil {
		t.Fatal(err)
	}
	opts := FeatureLoadOptions{HasHeader: true, WeightedIDF: true, TileNodes: 2, CacheDir: root}
	for _, mode := range []string{"", "full", "lazy"} {
		opts.Mode = mode
		table, err := LoadFeaturesCSV(ctx, path, opts)
		if err != nil {
			t.Fatal(err)
		}
		nodes, terms, err := table.Dimensions()
		if err != nil || nodes != 3 || terms != 2 {
			t.Fatalf("shape %d x %d: %v", nodes, terms, err)
		}
		disk, err := table.IsDiskScanned()
		if err != nil || disk != (mode == "lazy") {
			t.Fatalf("mode %q disk=%v: %v", mode, disk, err)
		}
		if err := table.Close(); err != nil {
			t.Fatal(err)
		}
	}
	zero := uint64(0)
	opts.HostLimitBytes = &zero
	var budgetError *StatusError
	if _, err := LoadFeaturesCSV(ctx, path, opts); !errors.As(err, &budgetError) || budgetError.Status != StatusBudgetExceeded {
		t.Fatalf("unexpected zero host limit: %v", err)
	}
}

func TestEdgeRuleCallbackBuildsOnce(t *testing.T) {
	calls := 0
	ctx := context.Background()
	graph, err := BuildFromRule(ctx, `{"num_nodes":3,"i64_cols":[["tick",[1,2,4]]]}`, func(u, v RuleNode) EdgeRule {
		calls++
		gap := v.Attr("tick").Sub(u.Attr("tick"))
		later := gap.Gt(RuleValue(0))
		return EdgeRule{Weight: RuleValue(0.5).Div(gap), Where: &later, TopK: 1}
	}, RuleBuildOptions{Engine: EngineCPU})
	if err != nil {
		t.Fatal(err)
	}
	defer graph.Close()
	if calls != 1 || graph.NumEdges() != 2 {
		t.Fatalf("calls=%d edges=%d", calls, graph.NumEdges())
	}
	out, err := graph.PropagateRule(ctx, PropagationRule{
		Message: func(u, _ RuleNode, e RuleEdge) RuleExpr { calls++; return u.State().Mul(e.Weight()) },
		Update:  func(v RuleNode, agg RuleExpr) RuleExpr { calls++; return v.State().Max(agg) },
		Initial: []float32{1, 0, 0}, Reduce: "max", MaxIterations: 2,
	}, EngineCPU)
	if err != nil {
		t.Fatal(err)
	}
	if calls != 3 || len(out.States) != 3 || out.States[0] != 1 || out.States[1] != 0.5 || out.States[2] != 0.125 {
		t.Fatalf("calls=%d result=%v", calls, out)
	}
	for i, want := range []float32{0.5, 0.25} {
		w, ok, err := graph.EdgeWeight(ctx, uint32(i), uint32(i+1))
		if err != nil || !ok || w != want {
			t.Fatalf("row %d, %v %v %v", i, w, ok, err)
		}
	}
}
