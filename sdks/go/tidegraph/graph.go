package tidegraph

import (
	"context"
	"encoding/json"
	"runtime"
	"sync"
	"unsafe"

	"github.com/xy200303/TideGraph/sdks/go/internal/ffi"
)

// Graph wraps a native unified TideGraph handle (`InMemory` or `DiskScanned`).
type Graph struct {
	mu          sync.RWMutex
	rawPtr      unsafe.Pointer
	release     func()
	closed      bool
	Nodes       int
	Edges       int
	Directed    bool
	DiskScanned bool
	Density     float64
}

func newGraph(raw ffi.GraphRaw) *Graph {
	g := &Graph{
		rawPtr:      raw.Ptr,
		release:     raw.Release,
		Nodes:       raw.Nodes,
		Edges:       raw.Edges,
		Directed:    raw.Directed,
		DiskScanned: raw.DiskScanned,
		Density:     raw.Density,
	}
	runtime.SetFinalizer(g, func(value *Graph) { _ = value.Close() })
	return g
}

func (g *Graph) access(ctx context.Context) (unsafe.Pointer, func(), error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	g.mu.RLock()
	if g.closed {
		g.mu.RUnlock()
		return nil, nil, ErrClosedHandle
	}
	return g.rawPtr, g.mu.RUnlock, nil
}

func (g *Graph) accessMut(ctx context.Context) (unsafe.Pointer, func(), error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	g.mu.Lock()
	if g.closed {
		g.mu.Unlock()
		return nil, nil, ErrClosedHandle
	}
	return g.rawPtr, g.mu.Unlock, nil
}

func (g *Graph) refreshLocked() error {
	nodes, edges, directed, density, err := ffi.GraphRefreshStats(g.rawPtr)
	if err != nil {
		return wrapErr(err)
	}
	g.Nodes = nodes
	g.Edges = edges
	g.Directed = directed
	g.Density = density
	return nil
}

// Close frees native graph memory (and any cached VRAM buffers) idempotently.
func (g *Graph) Close() error {
	g.mu.Lock()
	defer g.mu.Unlock()
	if !g.closed {
		g.closed = true
		if g.release != nil {
			g.release()
		}
	}
	return nil
}

// EdgeCounts describes the primary graph adjacency in one snapshot.
type EdgeCounts struct {
	Entries   int
	Logical   int
	SelfLoops int
}

// EdgeCounts includes each parallel edge and each loop in the logical count.
func (g *Graph) EdgeCounts(ctx context.Context) (EdgeCounts, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return EdgeCounts{}, err
	}
	defer unlock()
	entries, logical, loops, err := ffi.GraphEdgeCounts(ptr)
	return EdgeCounts{Entries: entries, Logical: logical, SelfLoops: loops}, wrapErr(err)
}

// NumNodes returns the number of vertices in the graph in O(1).
func (g *Graph) NumNodes() int { return g.Nodes }

// NumEdges returns the number of stored CSR edges in the graph in O(1).
func (g *Graph) NumEdges() int { return g.Edges }

// IsEmpty reports whether the graph has zero vertices or zero edges in O(1).
func (g *Graph) IsEmpty() bool { return g.Nodes == 0 || g.Edges == 0 }

// IsDirected reports whether the graph topology is directed in O(1).
func (g *Graph) IsDirected() bool { return g.Directed }

// IsDiskScanned reports whether the graph streams chunks out-of-core from disk in O(1).
func (g *Graph) IsDiskScanned() bool { return g.DiskScanned }

// AverageDegree returns `float64(Edges) / float64(Nodes)` in O(1).
func (g *Graph) AverageDegree() float64 {
	if g.Nodes == 0 {
		return 0
	}
	return float64(g.Edges) / float64(g.Nodes)
}

// Degree returns the number of incident edges of `node`.
func (g *Graph) Degree(ctx context.Context, node uint32) (uint32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return 0, err
	}
	defer unlock()
	deg, err := ffi.GraphDegree(ptr, node)
	return deg, wrapErr(err)
}

// HasEdge reports whether `src -> dst` exists.
func (g *Graph) HasEdge(ctx context.Context, src, dst uint32) (bool, error) {
	_, exists, err := g.EdgeWeight(ctx, src, dst)
	return exists, err
}

// EdgeWeight returns the weight of `src -> dst` and whether the edge exists.
func (g *Graph) EdgeWeight(ctx context.Context, src, dst uint32) (float32, bool, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return 0, false, err
	}
	defer unlock()
	w, ok, err := ffi.GraphEdgeWeight(ptr, src, dst)
	return w, ok, wrapErr(err)
}

// Neighbors returns the adjacency list of `node` as parallel IDs and weights.
func (g *Graph) Neighbors(ctx context.Context, node uint32) ([]uint32, []float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, nil, err
	}
	defer unlock()
	ids, weights, err := ffi.GraphNeighbors(ptr, node)
	return ids, weights, wrapErr(err)
}

// DegreeHistogram returns the number of nodes per degree (`result[d]` counts degree `d`).
func (g *Graph) DegreeHistogram(ctx context.Context) ([]uint64, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	hist, err := ffi.GraphDegreeHistogram(ptr)
	return hist, wrapErr(err)
}

// IndPtr copies the CSR row offsets (length `num_nodes + 1`).
func (g *Graph) IndPtr(ctx context.Context) ([]int64, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	out, err := ffi.GraphIndPtr(ptr)
	return out, wrapErr(err)
}

// Indices copies the CSR column IDs (length `num_edges`).
func (g *Graph) Indices(ctx context.Context) ([]uint32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	out, err := ffi.GraphIndices(ptr)
	return out, wrapErr(err)
}

// Weights copies the CSR edge weights (length `num_edges`).
func (g *Graph) Weights(ctx context.Context) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	out, err := ffi.GraphWeights(ptr)
	return out, wrapErr(err)
}

// NodeNames returns the vertex names loaded from CSV, PostgreSQL, or GraphAr, or nil when none.
func (g *Graph) NodeNames(ctx context.Context) ([]string, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	names, err := ffi.GraphNodeNames(ptr)
	return names, wrapErr(err)
}

// Subgraph extracts the k-hop neighborhood subgraph around seeds.
func (g *Graph) Subgraph(ctx context.Context, seeds []uint32, hops int) (*Graph, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	raw, err := ffi.GraphSubgraph(ptr, seeds, hops)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// Transpose returns a copy with every edge reversed.
func (g *Graph) Transpose(ctx context.Context) (*Graph, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	raw, err := ffi.GraphTranspose(ptr)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// InducedSubgraph keeps `nodes` and the edges between them.
func (g *Graph) InducedSubgraph(ctx context.Context, nodes []uint32) (*Graph, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	raw, err := ffi.GraphInducedSubgraph(ptr, nodes)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// FilterEdges keeps edges whose weight is at least `minWeight`.
func (g *Graph) FilterEdges(ctx context.Context, minWeight float32) (*Graph, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	raw, err := ffi.GraphFilterEdges(ptr, minWeight)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// FilterTimeWindow retains only edges whose millisecond timestamp falls within `[minTsMs, maxTsMs]`.
func (g *Graph) FilterTimeWindow(ctx context.Context, minTsMs, maxTsMs int64) (*Graph, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	raw, err := ffi.GraphFilterTimeWindow(ptr, minTsMs, maxTsMs)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// AddEdges inserts or updates weighted edges in O(1) per edge via the incremental delta buffer.
func (g *Graph) AddEdges(ctx context.Context, edges []Edge) error {
	ptr, unlock, err := g.accessMut(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	if err := ffi.GraphAddEdges(ptr, edgesToFFI(edges)); err != nil {
		return wrapErr(err)
	}
	return g.refreshLocked()
}

// AddTemporalEdges inserts or updates timestamped edges in O(1) per edge via the incremental delta buffer.
func (g *Graph) AddTemporalEdges(ctx context.Context, edges []TemporalEdge) error {
	ptr, unlock, err := g.accessMut(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	if err := ffi.GraphAddTemporalEdges(ptr, temporalEdgesToFFI(edges)); err != nil {
		return wrapErr(err)
	}
	return g.refreshLocked()
}

// AddTypedEdges inserts or updates typed provenance edges `(Src, Dst, Weight, EdgeType, EdgeSeqID)`
// in O(1) per edge via the incremental delta buffer.
func (g *Graph) AddTypedEdges(ctx context.Context, edges []TypedEdge) error {
	ptr, unlock, err := g.accessMut(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	if err := ffi.GraphAddTypedEdges(ptr, typedEdgesToFFI(edges)); err != nil {
		return wrapErr(err)
	}
	return g.refreshLocked()
}

// SetNodeTypes sets or overrides compact 16-bit vertex ontology types on the graph.
func (g *Graph) SetNodeTypes(ctx context.Context, updates []NodeTypeUpdate) error {
	ptr, unlock, err := g.accessMut(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	return wrapErr(ffi.GraphSetNodeTypes(ptr, nodeTypesToFFI(updates)))
}

// ContextSubgraphJSON ranks the neighborhood of the supplied anchors.
// JSON options may specify engine. The caller must close the returned graph.
func (g *Graph) ContextSubgraphJSON(ctx context.Context, optsJSON string) (string, *Graph, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return "", nil, err
	}
	defer unlock()
	resJSON, rawSub, err := ffi.GraphContextSubgraphJSON(ptr, optsJSON)
	if err != nil {
		return "", nil, wrapErr(err)
	}
	return resJSON, newGraph(rawSub), nil
}

// CausalSubgraphJSON follows paths in the requested temporal order.
// JSON options may specify engine. The caller must close the returned graph.
func (g *Graph) CausalSubgraphJSON(ctx context.Context, optsJSON string) (string, *Graph, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return "", nil, err
	}
	defer unlock()
	resJSON, rawSub, err := ffi.GraphCausalSubgraphJSON(ptr, optsJSON)
	if err != nil {
		return "", nil, wrapErr(err)
	}
	return resJSON, newGraph(rawSub), nil
}

// RemoveEdges deletes `(Src, Dst)` edges via delta tombstones.
func (g *Graph) RemoveEdges(ctx context.Context, edges []Edge) error {
	ptr, unlock, err := g.accessMut(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	if err := ffi.GraphRemoveEdges(ptr, edgesToFFI(edges)); err != nil {
		return wrapErr(err)
	}
	return g.refreshLocked()
}

// RemoveEdgesByID takes an Arrow C struct<src:uint32,dst:uint32,edge_seq_id:int64>.
// The caller owns the schema. Release the array only if its release callback remains set.
// Use unique nonzero identities, passing each undirected occurrence once.
func (g *Graph) RemoveEdgesByID(ctx context.Context, batchArray, batchSchema unsafe.Pointer) error {
	ptr, unlock, err := g.accessMut(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	if err := ffi.GraphRemoveEdgesByID(ptr, batchArray, batchSchema); err != nil {
		return wrapErr(err)
	}
	return g.refreshLocked()
}

// CompactDisk writes a fresh IPC prefix and moves this graph to the new generation.
// Other readers retain their original view, and the caller owns the output files.
func (g *Graph) CompactDisk(ctx context.Context, ipcPath string) error {
	ptr, unlock, err := g.accessMut(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	if err := ffi.GraphCompactDisk(ctx, ptr, ipcPath); err != nil {
		return wrapErr(err)
	}
	return g.refreshLocked()
}

// Compact merges buffered delta insertions and tombstones into the base 64-byte aligned CSR.
func (g *Graph) Compact(ctx context.Context) error {
	ptr, unlock, err := g.accessMut(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	if err := ffi.GraphCompact(ptr); err != nil {
		return wrapErr(err)
	}
	return g.refreshLocked()
}

// PendingDeltaEdges returns the number of uncompacted delta entries currently buffered.
func (g *Graph) PendingDeltaEdges(ctx context.Context) (int, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return 0, err
	}
	defer unlock()
	n, err := ffi.GraphPendingDeltaEdges(ptr)
	return n, wrapErr(err)
}

// CompactToIPC streams a single-pass linear merge of the base CSR and any pending delta mutations
// directly into 64-byte aligned Arrow IPC files without duplicating the base CSR in memory.
func (g *Graph) CompactToIPC(ctx context.Context, ipcPath string) error {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	return wrapErr(ffi.GraphCompactToIPC(ptr, ipcPath))
}

// ExportCSV writes at most `maxEdges` edges to a CSV file.
func (g *Graph) ExportCSV(ctx context.Context, path string, maxEdges int) error {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	return wrapErr(ffi.GraphExportCSV(ptr, path, maxEdges))
}

// ExportGraphAr writes the graph as chunked Parquet tiles.
func (g *Graph) ExportGraphAr(ctx context.Context, dir string, chunkNodes int) error {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	return wrapErr(ffi.GraphExportGraphAr(ptr, dir, chunkNodes))
}

// ExportIPC writes the CSR arrays as Arrow IPC.
func (g *Graph) ExportIPC(ctx context.Context, path string) error {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	return wrapErr(ffi.GraphExportIPC(ptr, path))
}

// ExportArrowCSR exports the CSR arrays (`indptr`, `indices`, `weights`) zero-copy via the Arrow C Data Interface.
func (g *Graph) ExportArrowCSR(ctx context.Context, out ArrowCSRExport) error {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	return wrapErr(ffi.GraphExportArrowCSR(ptr, ffi.ArrowCSROut{
		IndptrArray:   out.IndptrArray,
		IndptrSchema:  out.IndptrSchema,
		IndicesArray:  out.IndicesArray,
		IndicesSchema: out.IndicesSchema,
		WeightsArray:  out.WeightsArray,
		WeightsSchema: out.WeightsSchema,
	}))
}

// ExportPG bulk-writes graph edges (`(src, dst[, weight])`) into PostgreSQL `table` via binary `COPY`.
func (g *Graph) ExportPG(ctx context.Context, dsn, table string) (int, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return 0, err
	}
	defer unlock()
	rows, err := ffi.ExportPG(ptr, dsn, table)
	return rows, wrapErr(err)
}

// ExportNodeScoresPG bulk-writes per-vertex `float32` scores (`(node_id, score)`) into PostgreSQL `table` via binary `COPY`.
func (g *Graph) ExportNodeScoresPG(ctx context.Context, dsn, table string, scores []float32) (int, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return 0, err
	}
	defer unlock()
	rows, err := ffi.ExportNodeScoresPG(ptr, dsn, table, scores)
	return rows, wrapErr(err)
}

// ExportNodeLabelsPG bulk-writes per-vertex `uint32` labels (`(node_id, label)`) into PostgreSQL `table` via binary `COPY`.
func (g *Graph) ExportNodeLabelsPG(ctx context.Context, dsn, table string, labels []uint32) (int, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return 0, err
	}
	defer unlock()
	rows, err := ffi.ExportNodeLabelsPG(ptr, dsn, table, labels)
	return rows, wrapErr(err)
}

// ExportHTML serializes the graph into a standalone Cosmograph WebGL GPU interactive HTML file.
func (g *Graph) ExportHTML(ctx context.Context, htmlPath string, opts HTMLExportOptions) error {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	maxNodes := opts.MaxNodes
	if maxNodes <= 0 {
		maxNodes = 100000
	}
	maxEdges := opts.MaxEdges
	if maxEdges <= 0 {
		maxEdges = 500000
	}
	return wrapErr(ffi.ExportHTML(ptr, htmlPath, g.Nodes, ffi.HTMLExportOpts{
		MaxNodes:    maxNodes,
		MaxEdges:    maxEdges,
		CoordsX:     opts.CoordsX,
		CoordsY:     opts.CoordsY,
		Communities: opts.Communities,
		NodeScores:  opts.NodeScores,
	}))
}

// LayoutForceAtlas2 explicitly computes 2D Barnes-Hut ForceAtlas2 coordinates `(x, y)` for the graph.
func (g *Graph) LayoutForceAtlas2(ctx context.Context, iterations uint32, communities []uint32) ([]float32, []float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, nil, err
	}
	defer unlock()
	xs, ys, err := ffi.GraphLayoutForceAtlas2(ptr, iterations, communities)
	return xs, ys, wrapErr(err)
}

// PageRank computes PageRank stationary scores on the graph.
func (g *Graph) PageRank(ctx context.Context, alpha float32, maxIters uint32, tolL1 float32, engine Engine) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	scores, err := ffi.GraphPageRank(ptr, alpha, maxIters, tolL1, int(engine))
	return scores, wrapErr(err)
}

// PPR computes personalized PageRank from `seeds`.
func (g *Graph) PPR(ctx context.Context, seeds []uint32, alpha float32, maxIters uint32, tol float32, engine Engine) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	scores, err := ffi.GraphPPR(ptr, seeds, alpha, maxIters, tol, int(engine))
	return scores, wrapErr(err)
}

// HITS returns hub and authority scores.
func (g *Graph) HITS(ctx context.Context, maxIters uint32, tol float32, engine Engine) ([]float32, []float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, nil, err
	}
	defer unlock()
	hubs, auths, err := ffi.GraphHITS(ptr, maxIters, tol, int(engine))
	return hubs, auths, wrapErr(err)
}

// DegreeCentrality returns `degree / (n - 1)` per node, optionally weighted.
func (g *Graph) DegreeCentrality(ctx context.Context, weighted bool, engine Engine) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	scores, err := ffi.GraphDegreeCentrality(ptr, weighted, int(engine))
	return scores, wrapErr(err)
}

// EigenvectorCentrality runs power iteration to convergence.
func (g *Graph) EigenvectorCentrality(ctx context.Context, maxIters uint32, tol float32, engine Engine) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	scores, err := ffi.GraphEigenvectorCentrality(ptr, maxIters, tol, int(engine))
	return scores, wrapErr(err)
}

// KatzCentrality computes the Katz index with attenuation `alpha` and bias `beta`.
func (g *Graph) KatzCentrality(ctx context.Context, alpha, beta float32, maxIters uint32, tol float32, engine Engine) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	scores, err := ffi.GraphKatzCentrality(ptr, alpha, beta, maxIters, tol, int(engine))
	return scores, wrapErr(err)
}

// BetweennessCentrality runs exact Brandes (`kSamples == 0`) or a K-pivot approximation.
func (g *Graph) BetweennessCentrality(ctx context.Context, kSamples int, normalized bool, engine Engine) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	scores, err := ffi.GraphBetweenness(ptr, kSamples, normalized, int(engine))
	return scores, wrapErr(err)
}

// ClosenessCentrality computes Wasserman-Faust closeness centrality (`kSamples == 0` exact; `kSamples > 0` K-pivot sampling approximation).
func (g *Graph) ClosenessCentrality(ctx context.Context, kSamples int, engine Engine) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	scores, err := ffi.GraphCloseness(ptr, kSamples, int(engine))
	return scores, wrapErr(err)
}

// HarmonicCentrality computes harmonic centrality, exactly (`kSamples == 0`) or with K pivots.
func (g *Graph) HarmonicCentrality(ctx context.Context, kSamples int, engine Engine) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	scores, err := ffi.GraphHarmonic(ptr, kSamples, int(engine))
	return scores, wrapErr(err)
}

// BFS returns hop distances from `source` (`math.MaxUint32` marks unreachable nodes).
func (g *Graph) BFS(ctx context.Context, source uint32, engine Engine) ([]uint32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	dists, err := ffi.GraphBFS(ptr, source, int(engine))
	return dists, wrapErr(err)
}

// SSSP returns weighted shortest-path distances from `source`.
func (g *Graph) SSSP(ctx context.Context, source uint32, delta float32, engine Engine) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	dists, err := ffi.GraphSSSP(ptr, source, delta, int(engine))
	return dists, wrapErr(err)
}

// AStar returns the shortest path between two nodes when one exists.
func (g *Graph) AStar(ctx context.Context, source, target uint32, engine Engine) (AStarResult, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return AStarResult{}, err
	}
	defer unlock()
	res, err := ffi.GraphAStar(ptr, source, target, int(engine))
	if err != nil {
		return AStarResult{}, wrapErr(err)
	}
	return AStarResult{Found: res.Found, Distance: res.Distance, Path: res.Path}, nil
}

// WCC computes Weakly Connected Components labels on the graph.
func (g *Graph) WCC(ctx context.Context, engine Engine) ([]uint32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	labels, err := ffi.GraphWCC(ptr, int(engine))
	return labels, wrapErr(err)
}

// SCC returns strongly connected component labels.
func (g *Graph) SCC(ctx context.Context, engine Engine) ([]uint32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	labels, err := ffi.GraphSCC(ptr, int(engine))
	return labels, wrapErr(err)
}

// Toposort returns a topological order; cycles are reported as an error.
func (g *Graph) Toposort(ctx context.Context, engine Engine) ([]uint32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	order, err := ffi.GraphToposort(ptr, int(engine))
	return order, wrapErr(err)
}

// Leiden runs heuristic multi-level Leiden community detection returning `(labels, modularity)` (NP-hard objective; guarantees connected clusters).
func (g *Graph) Leiden(ctx context.Context, resolution float32, engine Engine) ([]uint32, float64, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, 0, err
	}
	defer unlock()
	labels, mod, err := ffi.GraphLeiden(ptr, resolution, int(engine))
	return labels, mod, wrapErr(err)
}

// Louvain runs heuristic multi-level Louvain modularity clustering returning `(labels, modularity)`.
func (g *Graph) Louvain(ctx context.Context, resolution float32, engine Engine) ([]uint32, float64, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, 0, err
	}
	defer unlock()
	labels, mod, err := ffi.GraphLouvain(ptr, resolution, int(engine))
	return labels, mod, wrapErr(err)
}

// LPA runs heuristic weighted Label Propagation community clustering.
func (g *Graph) LPA(ctx context.Context, maxIters uint32, engine Engine) ([]uint32, int, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, 0, err
	}
	defer unlock()
	labels, count, err := ffi.GraphLPA(ptr, maxIters, int(engine))
	return labels, count, wrapErr(err)
}

// KCore returns the coreness of every node.
func (g *Graph) KCore(ctx context.Context, engine Engine) ([]uint32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	cores, err := ffi.GraphKCore(ptr, int(engine))
	return cores, wrapErr(err)
}

// Triangles returns triangle counts plus local clustering coefficients.
func (g *Graph) Triangles(ctx context.Context, engine Engine) (TriangleStats, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return TriangleStats{}, err
	}
	defer unlock()
	raw, err := ffi.GraphTriangles(ptr, int(engine))
	if err != nil {
		return TriangleStats{}, wrapErr(err)
	}
	return TriangleStats{
		Total:           raw.Total,
		PerNode:         raw.PerNode,
		LocalClustering: raw.LocalClustering,
	}, nil
}

// ClusteringCoefficient returns the local clustering coefficient per node.
func (g *Graph) ClusteringCoefficient(ctx context.Context, engine Engine) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	cc, err := ffi.GraphClusteringCoefficient(ptr, int(engine))
	return cc, wrapErr(err)
}

type MSTAlgorithm string

const (
	MSTDefault MSTAlgorithm = ""
	MSTBoruvka MSTAlgorithm = "boruvka"
	MSTKruskal MSTAlgorithm = "kruskal"
)

// ExplainMSTJSON returns the selected kernel and memory estimates without solving.
func (g *Graph) ExplainMSTJSON(ctx context.Context, engine Engine, algorithm MSTAlgorithm) (string, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return "", err
	}
	defer unlock()
	raw, err := ffi.GraphExplainMST(ptr, int(engine), string(algorithm))
	return raw, wrapErr(err)
}

// MST returns a minimum spanning forest as edges. MSTDefault selects Boruvka.
func (g *Graph) MST(ctx context.Context, engine Engine, algorithm MSTAlgorithm) ([]Edge, error) {
	return g.mst(ctx, engine, algorithm, nil)
}

// MSTWithReport returns the edges and the JSON execution report for the same call.
func (g *Graph) MSTWithReport(ctx context.Context, engine Engine, algorithm MSTAlgorithm) ([]Edge, string, error) {
	var report string
	edges, err := g.mst(ctx, engine, algorithm, &report)
	return edges, report, err
}

func (g *Graph) mst(ctx context.Context, engine Engine, algorithm MSTAlgorithm, report *string) ([]Edge, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	items, err := ffi.GraphMST(ptr, int(engine), string(algorithm), report)
	if err != nil {
		return nil, wrapErr(err)
	}
	return edgesFromFFI(items), nil
}

// ArticulationPoints returns the cut vertices of the graph.
func (g *Graph) ArticulationPoints(ctx context.Context, engine Engine) ([]uint32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	pts, err := ffi.GraphArticulationPoints(ptr, int(engine))
	return pts, wrapErr(err)
}

// Bridges returns the bridge edges of the graph.
func (g *Graph) Bridges(ctx context.Context, engine Engine) ([]Edge, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	items, err := ffi.GraphBridges(ptr, int(engine))
	if err != nil {
		return nil, wrapErr(err)
	}
	return edgesFromFFI(items), nil
}

// MapEdgesKernelJSON refines, filters, re-orients, and attaches Arrow edge attributes over an existing Graph.
func (g *Graph) MapEdgesKernelJSON(ctx context.Context, nodesJSON, specJSON string) (*Graph, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	raw, err := ffi.GraphMapEdgesKernelJSON(ptr, nodesJSON, specJSON)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// PropagateJSON runs synchronous programmable message passing / generalized semirings on the Graph.
func (g *Graph) PropagateJSON(ctx context.Context, specJSON string, engine Engine) (*PropagateResult, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	res, err := ffi.GraphPropagateJSON(ptr, specJSON, int(engine))
	if err != nil {
		return nil, wrapErr(err)
	}
	return &PropagateResult{
		States:     res.States,
		Channels:   res.Channels,
		Iterations: res.Iterations,
		ResidualL1: res.ResidualL1,
	}, nil
}

// FilterNodesRoaring extracts the induced subgraph over vertices present in standard portable
// 32-bit RoaringBitmap bytes, without compacting buffered DeltaOverlay edges and pruning disk chunks on `Scan*`.
func (g *Graph) FilterNodesRoaring(ctx context.Context, roaringBytes []byte) (*Graph, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	raw, err := ffi.GraphFilterNodesRoaring(ptr, roaringBytes)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// SubgraphRoaring extracts the `hops`-hop neighborhood around `seeds` restricted strictly to
// vertices inside `roaringBytes`. Disallowed vertices are never traversed.
func (g *Graph) SubgraphRoaring(ctx context.Context, seeds []uint32, hops int, roaringBytes []byte) (*Graph, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	raw, err := ffi.GraphSubgraphRoaring(ptr, seeds, hops, roaringBytes)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// BFSRoaring returns hop distances from `source` (`math.MaxUint32` if unreachable or masked out)
// restricted strictly to vertices in `roaringBytes`.
func (g *Graph) BFSRoaring(ctx context.Context, source uint32, roaringBytes []byte) ([]uint32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	hops, err := ffi.GraphBFSRoaring(ptr, source, roaringBytes)
	return hops, wrapErr(err)
}

// PageRankRoaring computes zero-copy PageRank restricted strictly to vertices in `roaringBytes`
// (`0.0` outside the bitmap).
func (g *Graph) PageRankRoaring(ctx context.Context, roaringBytes []byte, alpha float32, maxIters uint32, tolL1 float32) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	scores, err := ffi.GraphPageRankRoaring(ptr, alpha, maxIters, tolL1, roaringBytes)
	return scores, wrapErr(err)
}

// PPRRoaring computes zero-copy Personalized PageRank from `seeds` restricted strictly to vertices
// in `roaringBytes` (`0.0` outside the bitmap).
func (g *Graph) PPRRoaring(ctx context.Context, seeds []uint32, roaringBytes []byte, alpha float32, maxIters uint32, tolL1 float32) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	scores, err := ffi.GraphPPRRoaring(ptr, seeds, alpha, maxIters, tolL1, roaringBytes)
	return scores, wrapErr(err)
}

// LeidenRoaring runs Leiden community clustering restricted to vertices in `roaringBytes`,
// mapping community IDs back to `0..Nodes-1` (`math.MaxUint32` outside the bitmap).
func (g *Graph) LeidenRoaring(ctx context.Context, roaringBytes []byte, resolution float32) ([]uint32, float64, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, 0, err
	}
	defer unlock()
	labels, mod, err := ffi.GraphLeidenRoaring(ptr, resolution, roaringBytes)
	return labels, mod, wrapErr(err)
}

// LinkPredictionMetric selects the pairwise neighborhood similarity formula for [Graph.LinkPrediction] and [Client.LinkPrediction].
type LinkPredictionMetric int

const (
	LinkPredCommonNeighbors    LinkPredictionMetric = 0
	LinkPredJaccard            LinkPredictionMetric = 1
	LinkPredAdamicAdar         LinkPredictionMetric = 2
	LinkPredResourceAllocation LinkPredictionMetric = 3
)

func (m LinkPredictionMetric) String() string {
	switch m {
	case LinkPredCommonNeighbors:
		return "common_neighbors"
	case LinkPredJaccard:
		return "jaccard"
	case LinkPredAdamicAdar:
		return "adamic_adar"
	case LinkPredResourceAllocation:
		return "resource_allocation"
	default:
		return "adamic_adar"
	}
}

// NodePair represents a candidate vertex pair `(Src, Dst)` for link prediction.
type NodePair struct {
	Src uint32
	Dst uint32
}

// BellmanFordResult holds negative-weight single-source shortest path distances, predecessors, and negative-cycle detection.
type BellmanFordResult struct {
	HasNegativeCycle bool
	Distances        []float32
	Predecessors     []uint32
}

// ShortestPath holds a simple loopless `source -> target` vertex sequence and its total distance.
type ShortestPath struct {
	Distance float32
	Nodes    []uint32
}

// MaxFlowResult holds the maximum `s-t` flow value and the minimum `s-t` cut source-side vertex partition.
type MaxFlowResult struct {
	MaxFlow         float64
	SourcePartition []bool
}

// TrussEdge pairs an undirected edge `(Src < Dst)` with its maximum `k`-truss level (`>= 2`).
type TrussEdge struct {
	Src       uint32
	Dst       uint32
	Trussness uint32
}

// KTrussResult holds the maximum truss level in the graph and per-edge trussness values.
type KTrussResult struct {
	MaxTruss uint32
	Edges    []TrussEdge
}

// ColoringResult holds the total color count and per-vertex color assignment (`0..NumColors-1`).
type ColoringResult struct {
	NumColors uint32
	Colors    []uint32
}

// MatchingResult holds the total matched edge weight and matched undirected edges (`Src < Dst`).
type MatchingResult struct {
	TotalWeight float64
	Pairs       []Edge
}

// BellmanFord computes single-source shortest paths supporting negative edge weights and reachable negative-cycle detection.
func (g *Graph) BellmanFord(ctx context.Context, source uint32, engine Engine) (BellmanFordResult, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return BellmanFordResult{}, err
	}
	defer unlock()
	raw, err := ffi.GraphBellmanFord(ptr, source, int(engine))
	if err != nil {
		return BellmanFordResult{}, wrapErr(err)
	}
	return BellmanFordResult{
		HasNegativeCycle: raw.HasNegativeCycle,
		Distances:        raw.Distances,
		Predecessors:     raw.Predecessors,
	}, nil
}

// KShortestPaths computes Yen's Top-K loopless simple shortest paths from `source` to `target`.
func (g *Graph) KShortestPaths(ctx context.Context, source, target uint32, k int, engine Engine) ([]ShortestPath, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	raw, err := ffi.GraphKShortestPaths(ptr, source, target, k, int(engine))
	if err != nil {
		return nil, wrapErr(err)
	}
	out := make([]ShortestPath, len(raw))
	for i, p := range raw {
		out[i] = ShortestPath{Distance: p.Distance, Nodes: p.Nodes}
	}
	return out, nil
}

// FindCycle extracts a concrete simple cycle (`found == false` when the graph or reachable subgraph is acyclic).
func (g *Graph) FindCycle(ctx context.Context, source *uint32, engine Engine) ([]uint32, bool, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, false, err
	}
	defer unlock()
	hasSrc := source != nil
	var src uint32
	if hasSrc {
		src = *source
	}
	cyc, ok, err := ffi.GraphFindCycle(ptr, hasSrc, src, int(engine))
	return cyc, ok, wrapErr(err)
}

// MaxFlow computes Dinic maximum `s-t` flow and the companion minimum `s-t` cut source partition.
func (g *Graph) MaxFlow(ctx context.Context, source, sink uint32, engine Engine) (MaxFlowResult, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return MaxFlowResult{}, err
	}
	defer unlock()
	raw, err := ffi.GraphMaxFlow(ptr, source, sink, int(engine))
	if err != nil {
		return MaxFlowResult{}, wrapErr(err)
	}
	return MaxFlowResult{MaxFlow: raw.MaxFlow, SourcePartition: raw.SourcePartition}, nil
}

// KTruss computes Wang-Cheng triangle-support K-Truss edge decomposition.
func (g *Graph) KTruss(ctx context.Context, engine Engine) (KTrussResult, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return KTrussResult{}, err
	}
	defer unlock()
	raw, err := ffi.GraphKTruss(ptr, int(engine))
	if err != nil {
		return KTrussResult{}, wrapErr(err)
	}
	edges := make([]TrussEdge, len(raw.Edges))
	for i, e := range raw.Edges {
		edges[i] = TrussEdge{Src: e.Src, Dst: e.Dst, Trussness: e.Trussness}
	}
	return KTrussResult{MaxTruss: raw.MaxTruss, Edges: edges}, nil
}

// GreedyColoring computes Welsh-Powell degree-descending greedy proper vertex coloring
// (heuristic upper bound `NumColors >= chi(G)`; minimum chromatic number is NP-hard).
func (g *Graph) GreedyColoring(ctx context.Context, engine Engine) (ColoringResult, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return ColoringResult{}, err
	}
	defer unlock()
	raw, err := ffi.GraphGreedyColoring(ptr, int(engine))
	if err != nil {
		return ColoringResult{}, wrapErr(err)
	}
	return ColoringResult{NumColors: raw.NumColors, Colors: raw.Colors}, nil
}

// LinkPrediction computes parallel topological link prediction scores over `pairs`.
func (g *Graph) LinkPrediction(ctx context.Context, pairs []NodePair, metric LinkPredictionMetric, engine Engine) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	srcs := make([]uint32, len(pairs))
	dsts := make([]uint32, len(pairs))
	for i, p := range pairs {
		srcs[i] = p.Src
		dsts[i] = p.Dst
	}
	scores, err := ffi.GraphLinkPrediction(ptr, srcs, dsts, int(metric), int(engine))
	return scores, wrapErr(err)
}

// MaxWeightMatching computes general-graph Edmonds Blossom maximum-weight matching.
func (g *Graph) MaxWeightMatching(ctx context.Context, maxCardinality bool, engine Engine) (MatchingResult, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return MatchingResult{}, err
	}
	defer unlock()
	raw, err := ffi.GraphMaxWeightMatching(ptr, maxCardinality, int(engine))
	if err != nil {
		return MatchingResult{}, wrapErr(err)
	}
	return MatchingResult{TotalWeight: raw.TotalWeight, Pairs: edgesFromFFI(raw.Pairs)}, nil
}

// SteinerTree computes a Kou-Markowsky-Berman 2(1 - 1/|L|)-approximation Steiner Tree over `terminals`
// (general graph Steiner Tree is NP-hard; returns a bounded-ratio approximate tree).
func (g *Graph) SteinerTree(ctx context.Context, terminals []uint32, engine Engine) ([]Edge, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	items, err := ffi.GraphSteinerTree(ptr, terminals, int(engine))
	if err != nil {
		return nil, wrapErr(err)
	}
	return edgesFromFFI(items), nil
}

// ERGMFit fits an Exponential Random Graph Model (`exact_mple`, Raftery `sampled_mple`, or `mcmc_mle`).
func (g *Graph) ERGMFit(ctx context.Context, opts ERGMFitOptions, engine Engine) (ERGMFitResult, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return ERGMFitResult{}, err
	}
	defer unlock()
	rawOpts, err := json.Marshal(opts)
	if err != nil {
		return ERGMFitResult{}, err
	}
	rawOut, err := ffi.GraphERGMFitJSON(ptr, string(rawOpts), int(engine))
	if err != nil {
		return ERGMFitResult{}, wrapErr(err)
	}
	var res ERGMFitResult
	if err := json.Unmarshal([]byte(rawOut), &res); err != nil {
		return ERGMFitResult{}, err
	}
	return res, nil
}

// ERGMSimulate samples a binary simple Graph from an Exponential Random Graph Model via Tie-No-Tie MCMC.
func (g *Graph) ERGMSimulate(ctx context.Context, opts ERGMSimulateOptions, engine Engine) (*Graph, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	rawOpts, err := json.Marshal(opts)
	if err != nil {
		return nil, err
	}
	rawGraph, err := ffi.GraphERGMSimulateJSON(ptr, string(rawOpts), int(engine))
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(rawGraph), nil
}

// ERGMGof evaluates parallel Tie-No-Tie Monte Carlo Goodness-of-Fit diagnostics (`degree`, `esp`, `distance`).
func (g *Graph) ERGMGof(ctx context.Context, opts ERGMGofOptions, engine Engine) (ERGMGofResult, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return ERGMGofResult{}, err
	}
	defer unlock()
	rawOpts, err := json.Marshal(opts)
	if err != nil {
		return ERGMGofResult{}, err
	}
	rawOut, err := ffi.GraphERGMGofJSON(ptr, string(rawOpts), int(engine))
	if err != nil {
		return ERGMGofResult{}, wrapErr(err)
	}
	var res ERGMGofResult
	if err := json.Unmarshal([]byte(rawOut), &res); err != nil {
		return ERGMGofResult{}, err
	}
	return res, nil
}
