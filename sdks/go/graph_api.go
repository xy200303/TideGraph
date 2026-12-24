package tidegraph

import (
	"context"
	"fmt"
	"sync"
	"unsafe"
)

// Status mirrors `TgStatus` from the C ABI, so callers can branch on the failure class instead of
// parsing message text.
type Status int

// Status codes returned by the C ABI.
const (
	StatusOK                 Status = 0
	StatusInvalidArgument    Status = 1
	StatusIO                 Status = 2
	StatusBackendUnavailable Status = 3
	StatusRuntime            Status = 4
	StatusBackendUnsupported Status = 5
	StatusPanicCaught        Status = 99
)

// String returns the canonical name of the status.
func (s Status) String() string {
	switch s {
	case StatusOK:
		return "ok"
	case StatusInvalidArgument:
		return "invalid_argument"
	case StatusIO:
		return "io_error"
	case StatusBackendUnavailable:
		return "backend_unavailable"
	case StatusRuntime:
		return "runtime_error"
	case StatusBackendUnsupported:
		return "backend_unsupported"
	case StatusPanicCaught:
		return "panic_caught"
	default:
		return fmt.Sprintf("status(%d)", int(s))
	}
}

// StatusError is returned for every failed native call.
//
// The native library keeps one process-wide error string, so Message is best-effort under
// concurrency; Status always describes this call. Use `errors.As` to inspect it.
type StatusError struct {
	Status  Status
	Message string
}

// Error implements the error interface.
func (e *StatusError) Error() string {
	return fmt.Sprintf("tidegraph: %s: %s", e.Status, e.Message)
}

// Edge is a weighted directed edge between two 0-based node ids.
type Edge struct {
	Src    uint32
	Dst    uint32
	Weight float32
}

// TemporalEdge is a weighted edge carrying an epoch millisecond timestamp.
type TemporalEdge struct {
	Src         uint32
	Dst         uint32
	Weight      float32
	TimestampMs int64
}

// TriangleStats reports the triangle total plus per-node counts and local clustering.
type TriangleStats struct {
	Total           uint64
	PerNode         []uint64
	LocalClustering []float32
}

// AStarResult is the outcome of a point-to-point `A*` search; Path is empty when Found is false.
type AStarResult struct {
	Found    bool
	Distance float32
	Path     []uint32
}

// access borrows the native handle for one call and releases the read lock when done.
func (g *Graph) access(ctx context.Context) (handle, func(), error) {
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

// accessMut acquires an exclusive write lock on the native handle for dynamic mutations.
func (g *Graph) accessMut(ctx context.Context) (handle, func(), error) {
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

// handle is an opaque native pointer: the cgo build dereferences it, the stub build never does.
type handle = unsafe.Pointer

// Degree returns the number of incident edges of `node`.
func (g *Graph) Degree(ctx context.Context, node uint32) (uint32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return 0, err
	}
	defer unlock()
	return cgoGraphDegree(ptr, node)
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
	return cgoGraphEdgeWeight(ptr, src, dst)
}

// Neighbors returns the adjacency list of `node` as parallel ids and weights.
func (g *Graph) Neighbors(ctx context.Context, node uint32) ([]uint32, []float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, nil, err
	}
	defer unlock()
	return cgoGraphNeighbors(ptr, node)
}

// DegreeHistogram returns the number of nodes per degree (`result[d]` counts degree `d`).
func (g *Graph) DegreeHistogram(ctx context.Context) ([]uint64, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphDegreeHistogram(ptr)
}

// IndPtr copies the CSR row offsets (length `num_nodes + 1`).
func (g *Graph) IndPtr(ctx context.Context) ([]int64, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphIndPtr(ptr)
}

// Indices copies the CSR column ids (length `num_edges`).
func (g *Graph) Indices(ctx context.Context) ([]uint32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphIndices(ptr)
}

// Weights copies the CSR edge weights (length `num_edges`).
func (g *Graph) Weights(ctx context.Context) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphWeights(ptr)
}

// Transpose returns a copy with every edge reversed.
func (g *Graph) Transpose(ctx context.Context) (*Graph, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphTranspose(ptr)
}

// InducedSubgraph keeps `nodes` and the edges between them.
func (g *Graph) InducedSubgraph(ctx context.Context, nodes []uint32) (*Graph, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphInducedSubgraph(ptr, nodes)
}

// FilterEdges keeps edges whose weight is at least `minWeight`.
func (g *Graph) FilterEdges(ctx context.Context, minWeight float32) (*Graph, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphFilterEdges(ptr, minWeight)
}

// FilterTimeWindow retains only edges whose millisecond timestamp falls within `[minTsMs, maxTsMs]`.
func (g *Graph) FilterTimeWindow(ctx context.Context, minTsMs, maxTsMs int64) (*Graph, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphFilterTimeWindow(ptr, minTsMs, maxTsMs)
}

// AddEdges inserts or updates weighted edges in O(1) per edge via the incremental delta buffer.
func (g *Graph) AddEdges(ctx context.Context, edges []Edge) error {
	ptr, unlock, err := g.accessMut(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	if err := cgoGraphAddEdges(ptr, edges); err != nil {
		return err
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
	if err := cgoGraphAddTemporalEdges(ptr, edges); err != nil {
		return err
	}
	return g.refreshLocked()
}

// RemoveEdges deletes `(Src, Dst)` edges via delta tombstones.
func (g *Graph) RemoveEdges(ctx context.Context, edges []Edge) error {
	ptr, unlock, err := g.accessMut(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	if err := cgoGraphRemoveEdges(ptr, edges); err != nil {
		return err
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
	if err := cgoGraphCompact(ptr); err != nil {
		return err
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
	return cgoGraphPendingDeltaEdges(ptr)
}

// CompactToIPC streams a single-pass linear merge of the base CSR and any pending delta mutations
// directly into 64-byte aligned Arrow IPC files (`<ipcPath>.indptr.arrow`, `<ipcPath>.edges.arrow`)
// without duplicating the base CSR in memory.
func (g *Graph) CompactToIPC(ctx context.Context, ipcPath string) error {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	return cgoGraphCompactToIPC(ptr, ipcPath)
}

// ExportPG bulk-writes graph edges (`(src, dst[, weight])`) into PostgreSQL `table` via binary `COPY`.
func (g *Graph) ExportPG(ctx context.Context, dsn, table string) (int, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return 0, err
	}
	defer unlock()
	return cgoExportPG(ptr, dsn, table)
}

// ExportNodeScoresPG bulk-writes per-vertex `float32` scores (`(node_id, score)`) into PostgreSQL `table` via binary `COPY`.
func (g *Graph) ExportNodeScoresPG(ctx context.Context, dsn, table string, scores []float32) (int, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return 0, err
	}
	defer unlock()
	return cgoExportNodeScoresPG(ptr, dsn, table, scores)
}

// ExportNodeLabelsPG bulk-writes per-vertex `uint32` labels (`(node_id, label)`) into PostgreSQL `table` via binary `COPY`.
func (g *Graph) ExportNodeLabelsPG(ctx context.Context, dsn, table string, labels []uint32) (int, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return 0, err
	}
	defer unlock()
	return cgoExportNodeLabelsPG(ptr, dsn, table, labels)
}

// HTMLExportOptions configures pure zero-compute Cosmograph (@cosmograph/cosmos) HTML export.
// Only explicitly populated CoordsX/CoordsY, Communities, or NodeScores are serialized;
// nil slices never trigger hidden community detection, PageRank, or CPU layout iterations.
type HTMLExportOptions struct {
	MaxNodes    int
	MaxEdges    int
	CoordsX     []float32
	CoordsY     []float32
	Communities []uint32
	NodeScores  []float32
}

// ExportHTML serializes the graph into a standalone Cosmograph WebGL GPU interactive HTML file.
func (g *Graph) ExportHTML(ctx context.Context, htmlPath string, opts HTMLExportOptions) error {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	if opts.MaxNodes <= 0 {
		opts.MaxNodes = 100000
	}
	if opts.MaxEdges <= 0 {
		opts.MaxEdges = 500000
	}
	return cgoExportHTML(ptr, htmlPath, g.Nodes, opts)
}

// LayoutForceAtlas2 explicitly computes 2D Barnes-Hut ForceAtlas2 coordinates `(x, y)` for the graph.
// Pass `communities = nil` when unclustered.
func (g *Graph) LayoutForceAtlas2(ctx context.Context, iterations uint32, communities []uint32) ([]float32, []float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, nil, err
	}
	defer unlock()
	return cgoGraphLayoutForceAtlas2(ptr, iterations, communities)
}

func (g *Graph) refreshLocked() error {
	nodes, edges, directed, density, err := cgoGraphRefreshStats(g.rawPtr)
	if err != nil {
		return err
	}
	g.Nodes = nodes
	g.Edges = edges
	g.Directed = directed
	g.Density = density
	return nil
}

// NodeNames returns the vertex names loaded from CSV or GraphAr, or nil when the graph has none.
func (g *Graph) NodeNames(ctx context.Context) ([]string, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphNodeNames(ptr)
}

// ExportCSV writes at most `maxEdges` edges to a CSV file.
func (g *Graph) ExportCSV(ctx context.Context, path string, maxEdges int) error {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	return cgoGraphExportCSV(ptr, path, maxEdges)
}

// ExportGraphAr writes the graph as chunked Parquet tiles.
func (g *Graph) ExportGraphAr(ctx context.Context, dir string, chunkNodes int) error {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	return cgoGraphExportGraphAr(ptr, dir, chunkNodes)
}

// ExportIPC writes the CSR arrays as Arrow IPC.
func (g *Graph) ExportIPC(ctx context.Context, path string) error {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	return cgoGraphExportIPC(ptr, path)
}

// DegreeCentrality returns `degree / (n - 1)` per node, optionally weighted.
func (g *Graph) DegreeCentrality(ctx context.Context, weighted bool, engine Engine) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphDegreeCentrality(ptr, weighted, engine)
}

// EigenvectorCentrality runs power iteration to convergence.
func (g *Graph) EigenvectorCentrality(ctx context.Context, maxIters uint32, tol float32, engine Engine) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphEigenvectorCentrality(ptr, maxIters, tol, engine)
}

// KatzCentrality computes the Katz index with attenuation `alpha` and bias `beta`.
func (g *Graph) KatzCentrality(ctx context.Context, alpha, beta float32, maxIters uint32, tol float32, engine Engine) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphKatzCentrality(ptr, alpha, beta, maxIters, tol, engine)
}

// PPR computes personalized PageRank from `seeds`.
func (g *Graph) PPR(ctx context.Context, seeds []uint32, alpha float32, maxIters uint32, tol float32, engine Engine) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphPPR(ptr, seeds, alpha, maxIters, tol, engine)
}

// HITS returns hub and authority scores.
func (g *Graph) HITS(ctx context.Context, maxIters uint32, tol float32, engine Engine) ([]float32, []float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, nil, err
	}
	defer unlock()
	return cgoGraphHITS(ptr, maxIters, tol, engine)
}

// BetweennessCentrality runs exact Brandes (`kSamples == 0`) or a K-pivot approximation.
func (g *Graph) BetweennessCentrality(ctx context.Context, kSamples int, normalized bool, engine Engine) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphBetweenness(ptr, kSamples, normalized, engine)
}

// ClosenessCentrality computes closeness centrality, exactly or with K pivots.
func (g *Graph) ClosenessCentrality(ctx context.Context, kSamples int, engine Engine) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphCloseness(ptr, kSamples, engine)
}

// HarmonicCentrality computes harmonic centrality, exactly (`kSamples == 0`) or with K pivots.
func (g *Graph) HarmonicCentrality(ctx context.Context, kSamples int, engine Engine) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphHarmonic(ptr, kSamples, engine)
}

// BFS returns hop distances from `source` (`math.MaxUint32` marks unreachable nodes).
func (g *Graph) BFS(ctx context.Context, source uint32, engine Engine) ([]uint32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphBFS(ptr, source, engine)
}

// SSSP returns weighted shortest-path distances from `source`.
func (g *Graph) SSSP(ctx context.Context, source uint32, delta float32, engine Engine) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphSSSP(ptr, source, delta, engine)
}

// AStar returns the shortest path between two nodes when one exists.
func (g *Graph) AStar(ctx context.Context, source, target uint32, engine Engine) (AStarResult, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return AStarResult{}, err
	}
	defer unlock()
	return cgoGraphAStar(ptr, source, target, engine)
}

// SCC returns strongly connected component labels.
func (g *Graph) SCC(ctx context.Context, engine Engine) ([]uint32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphSCC(ptr, engine)
}

// Toposort returns a topological order; cycles are reported as an error.
func (g *Graph) Toposort(ctx context.Context, engine Engine) ([]uint32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphToposort(ptr, engine)
}

// Louvain returns community labels and modularity.
func (g *Graph) Louvain(ctx context.Context, resolution float32, engine Engine) ([]uint32, float64, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, 0, err
	}
	defer unlock()
	return cgoGraphLouvain(ptr, resolution, engine)
}

// LPA returns label-propagation communities.
func (g *Graph) LPA(ctx context.Context, maxIters uint32, engine Engine) ([]uint32, int, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, 0, err
	}
	defer unlock()
	return cgoGraphLPA(ptr, maxIters, engine)
}

// KCore returns the coreness of every node.
func (g *Graph) KCore(ctx context.Context, engine Engine) ([]uint32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphKCore(ptr, engine)
}

// Triangles returns triangle counts plus local clustering coefficients.
func (g *Graph) Triangles(ctx context.Context, engine Engine) (TriangleStats, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return TriangleStats{}, err
	}
	defer unlock()
	return cgoGraphTriangles(ptr, engine)
}

// ClusteringCoefficient returns the local clustering coefficient per node.
func (g *Graph) ClusteringCoefficient(ctx context.Context, engine Engine) ([]float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphClusteringCoefficient(ptr, engine)
}

// MST returns a minimum spanning forest as edges.
func (g *Graph) MST(ctx context.Context, engine Engine) ([]Edge, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphMST(ptr, engine)
}

// ArticulationPoints returns the cut vertices of the graph.
func (g *Graph) ArticulationPoints(ctx context.Context, engine Engine) ([]uint32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphArticulationPoints(ptr, engine)
}

// Bridges returns the bridge edges of the graph.
func (g *Graph) Bridges(ctx context.Context, engine Engine) ([]Edge, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphBridges(ptr, engine)
}

// ImportEdges builds an in-memory graph from weighted edge tuples.
func ImportEdges(ctx context.Context, edges []Edge, directed bool, numNodes int) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return cgoImportEdges(edges, directed, numNodes)
}

// ImportCSR builds a graph from CSR arrays (`indptr` has `numNodes + 1` entries).
func ImportCSR(ctx context.Context, numNodes int, indptr []int64, indices []uint32, weights []float32) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return cgoImportCSR(numNodes, indptr, indices, weights)
}

// ImportIPCMmap maps an Arrow IPC file without deserializing it.
func ImportIPCMmap(ctx context.Context, ipcPath string) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return cgoImportIPCMmap(ipcPath)
}

// ScanIPC mounts an Arrow IPC file as a `< 1 MB` out-of-core graph.
func ScanIPC(ctx context.Context, ipcPath string, chunkNodes int) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return cgoScanIPC(ipcPath, chunkNodes)
}

// LoadFeaturesCSV loads a sparse feature CSV into memory.
func LoadFeaturesCSV(ctx context.Context, csvPath string, opts FeatureCSVOptions) (*FeatureSet, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return cgoLoadFeaturesCSV(csvPath, opts)
}

// ScanFeaturesCSV mounts a sparse feature CSV as disk tiles.
func ScanFeaturesCSV(ctx context.Context, csvPath string, opts FeatureCSVOptions) (*FeatureSet, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return cgoScanFeaturesCSV(csvPath, opts)
}

// LoadFeaturesParquet loads a sparse feature set from a Parquet file.
func LoadFeaturesParquet(ctx context.Context, parquetPath, nodeCol, featuresCol string, weightedIDF bool) (*FeatureSet, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return cgoLoadFeaturesParquet(parquetPath, nodeCol, featuresCol, weightedIDF)
}

// Dimensions returns `(num_nodes, num_features)`.
func (f *FeatureSet) Dimensions() (int, int, error) {
	f.mu.RLock()
	defer f.mu.RUnlock()
	if f.closed {
		return 0, 0, ErrClosedHandle
	}
	return cgoFeaturesDimensions(f.rawPtr)
}

// IsDiskScanned reports whether the feature set is backed by disk tiles.
func (f *FeatureSet) IsDiskScanned() (bool, error) {
	f.mu.RLock()
	defer f.mu.RUnlock()
	if f.closed {
		return false, ErrClosedHandle
	}
	return cgoFeaturesIsDiskScanned(f.rawPtr)
}

// ImplicitPPR runs implicit bi-personalized PageRank over the feature set.
func (f *FeatureSet) ImplicitPPR(ctx context.Context, seeds []uint32, alpha float32, maxIters uint32, tol float32, engine Engine) ([]float32, []float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	f.mu.RLock()
	defer f.mu.RUnlock()
	if f.closed {
		return nil, nil, ErrClosedHandle
	}
	return cgoFeaturesImplicitPPR(f.rawPtr, seeds, alpha, maxIters, tol, engine)
}

// ImportTemporalEdges constructs a temporal in-memory graph from `(Src, Dst, Weight, TimestampMs)` tuples.
func ImportTemporalEdges(ctx context.Context, edges []TemporalEdge, directed bool, numNodes int) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if numNodes < 0 {
		return nil, ErrInvalidConfig
	}
	return cgoImportTemporalEdges(edges, directed, numNodes)
}

// BuildCosineKNNF16 builds a Top-K Cosine KNN graph using packed IEEE-754 f16 storage and f32 accumulation.
func (v *VectorSet) BuildCosineKNNF16(ctx context.Context, opts BuildOptions) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if opts.TopK <= 0 {
		opts.TopK = 32
	}
	v.mu.RLock()
	defer v.mu.RUnlock()
	if v.closed {
		return nil, ErrClosedHandle
	}
	return cgoBuildCosineKNNF16(v.rawPtr, opts)
}

// PropagateResult holds the converged vertex states, channel count, executed supersteps,
// and final L1 residual returned by `Graph.PropagateJSON`.
type PropagateResult struct {
	States     []float32
	Channels   int
	Iterations uint32
	ResidualL1 float32
}

// BuildFromKernelJSON constructs a Graph from JSON-encoded `NodeFeatureTable` and `EdgeKernelSpec`.
func BuildFromKernelJSON(ctx context.Context, nodesJSON, specJSON string, engine Engine) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return cgoBuildFromKernelJSON(nodesJSON, specJSON, engine)
}

// MapEdgesKernelJSON refines, filters, re-orients, and attaches Arrow edge attributes over an existing Graph.
func (g *Graph) MapEdgesKernelJSON(ctx context.Context, nodesJSON, specJSON string) (*Graph, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphMapEdgesKernelJSON(ptr, nodesJSON, specJSON)
}

// PropagateJSON runs synchronous programmable message passing / generalized semirings on the Graph.
func (g *Graph) PropagateJSON(ctx context.Context, specJSON string, engine Engine) (*PropagateResult, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	return cgoGraphPropagateJSON(ptr, specJSON, engine)
}

// ImplicitGraph wraps a zero-edge factorized virtual operator graph (`O(N * D)` RAM).
type ImplicitGraph struct {
	mu      sync.RWMutex
	rawPtr  unsafe.Pointer
	release func()
	closed  bool
	Nodes   int
	Dim     int
}

// NewImplicitGraph creates a zero-edge factorized ImplicitGraph (`keyFactors` may be nil for symmetric graphs).
func NewImplicitGraph(ctx context.Context, numNodes, dim int, queryFactors, keyFactors []float32, featureMapJSON string) (*ImplicitGraph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if numNodes < 0 || dim <= 0 {
		return nil, ErrInvalidConfig
	}
	return cgoNewImplicitGraph(numNodes, dim, queryFactors, keyFactors, featureMapJSON)
}

// PageRank computes zero-edge `O(N * D)` PageRank on the ImplicitGraph.
func (ig *ImplicitGraph) PageRank(ctx context.Context, alpha float32, maxIters uint32, tolL1 float32) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	ig.mu.RLock()
	defer ig.mu.RUnlock()
	if ig.closed {
		return nil, ErrClosedHandle
	}
	return cgoImplicitGraphPageRank(ig.rawPtr, nil, alpha, maxIters, tolL1)
}

// PPR computes zero-edge `O(N * D)` Personalized PageRank from `seeds` on the ImplicitGraph.
func (ig *ImplicitGraph) PPR(ctx context.Context, seeds []uint32, alpha float32, maxIters uint32, tolL1 float32) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	ig.mu.RLock()
	defer ig.mu.RUnlock()
	if ig.closed {
		return nil, ErrClosedHandle
	}
	return cgoImplicitGraphPageRank(ig.rawPtr, seeds, alpha, maxIters, tolL1)
}

// HITS computes zero-edge `O(N * D)` Hub and Authority scores on the ImplicitGraph.
func (ig *ImplicitGraph) HITS(ctx context.Context, maxIters uint32, tol float32) ([]float32, []float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	ig.mu.RLock()
	defer ig.mu.RUnlock()
	if ig.closed {
		return nil, nil, ErrClosedHandle
	}
	return cgoImplicitGraphHITS(ig.rawPtr, maxIters, tol)
}

// MaterializeTopK materializes the explicit Top-K Graph from the ImplicitGraph without `O(N^2)` memory allocation.
func (ig *ImplicitGraph) MaterializeTopK(ctx context.Context, topK int, thresholdTau float32) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	ig.mu.RLock()
	defer ig.mu.RUnlock()
	if ig.closed {
		return nil, ErrClosedHandle
	}
	return cgoImplicitGraphMaterializeTopK(ig.rawPtr, topK, thresholdTau)
}

// Close frees native ImplicitGraph memory idempotently.
func (ig *ImplicitGraph) Close() error {
	ig.mu.Lock()
	defer ig.mu.Unlock()
	if !ig.closed {
		ig.closed = true
		if ig.release != nil {
			ig.release()
		}
	}
	return nil
}
