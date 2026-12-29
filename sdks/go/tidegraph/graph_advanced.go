package tidegraph

import (
	"context"
	"runtime"
	"sync"
	"unsafe"

	"github.com/xy200303/TideGraph/sdks/go/internal/ffi"
)

// FeatureSet wraps a native rarity-ordered bipartite node-feature set handle.
type FeatureSet struct {
	mu       sync.RWMutex
	rawPtr   unsafe.Pointer
	release  func()
	closed   bool
	Nodes    int
	Features int
}

func newFeatureSet(raw ffi.FeatureSetRaw) *FeatureSet {
	f := &FeatureSet{
		rawPtr:   raw.Ptr,
		release:  raw.Release,
		Nodes:    raw.Nodes,
		Features: raw.Features,
	}
	runtime.SetFinalizer(f, func(value *FeatureSet) { _ = value.Close() })
	return f
}

// Dimensions returns `(num_nodes, num_features)`.
func (f *FeatureSet) Dimensions() (int, int, error) {
	f.mu.RLock()
	defer f.mu.RUnlock()
	if f.closed {
		return 0, 0, ErrClosedHandle
	}
	n, m, err := ffi.FeaturesDimensions(f.rawPtr)
	return n, m, wrapErr(err)
}

// IsDiskScanned reports whether the feature set is backed by disk tiles.
func (f *FeatureSet) IsDiskScanned() (bool, error) {
	f.mu.RLock()
	defer f.mu.RUnlock()
	if f.closed {
		return false, ErrClosedHandle
	}
	disk, err := ffi.FeaturesIsDiskScanned(f.rawPtr)
	return disk, wrapErr(err)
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
	nodes, feats, err := ffi.FeaturesImplicitPPR(f.rawPtr, seeds, alpha, maxIters, tol, int(engine))
	return nodes, feats, wrapErr(err)
}

// BuildJaccard computes an exact Top-K Jaccard similarity graph via lossless PPJoin prefix filtering.
func (f *FeatureSet) BuildJaccard(ctx context.Context, opts BuildOptions) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	f.mu.RLock()
	defer f.mu.RUnlock()
	if f.closed {
		return nil, ErrClosedHandle
	}
	raw, err := ffi.BuildJaccard(f.rawPtr, opts.toFFI())
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// BuildMinHash computes an approximate Top-K similarity graph via 64-byte DOPH MinHash signatures.
func (f *FeatureSet) BuildMinHash(ctx context.Context, opts BuildOptions) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	f.mu.RLock()
	defer f.mu.RUnlock()
	if f.closed {
		return nil, ErrClosedHandle
	}
	raw, err := ffi.BuildMinHash(f.rawPtr, opts.toFFI())
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// Close frees native feature-set memory idempotently.
func (f *FeatureSet) Close() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if !f.closed {
		f.closed = true
		if f.release != nil {
			f.release()
		}
	}
	return nil
}

// VectorSet wraps a native L2-normalized dense embedding matrix handle.
type VectorSet struct {
	mu      sync.RWMutex
	rawPtr  unsafe.Pointer
	release func()
	closed  bool
	Nodes   int
	Dim     int
}

func newVectorSet(raw ffi.VectorSetRaw) *VectorSet {
	v := &VectorSet{
		rawPtr:  raw.Ptr,
		release: raw.Release,
		Nodes:   raw.Nodes,
		Dim:     raw.Dim,
	}
	runtime.SetFinalizer(v, func(value *VectorSet) { _ = value.Close() })
	return v
}

// BuildCosineKNN computes a Top-K Cosine KNN similarity graph from dense embeddings.
func (v *VectorSet) BuildCosineKNN(ctx context.Context, opts BuildOptions) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	v.mu.RLock()
	defer v.mu.RUnlock()
	if v.closed {
		return nil, ErrClosedHandle
	}
	raw, err := ffi.BuildCosineKNN(v.rawPtr, opts.toFFI())
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// BuildCosineKNNF16 builds a Top-K Cosine KNN graph using packed IEEE-754 f16 storage and f32 accumulation.
func (v *VectorSet) BuildCosineKNNF16(ctx context.Context, opts BuildOptions) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	v.mu.RLock()
	defer v.mu.RUnlock()
	if v.closed {
		return nil, ErrClosedHandle
	}
	raw, err := ffi.BuildCosineKNNF16(v.rawPtr, opts.toFFI())
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// Close frees native vector-set memory idempotently.
func (v *VectorSet) Close() error {
	v.mu.Lock()
	defer v.mu.Unlock()
	if !v.closed {
		v.closed = true
		if v.release != nil {
			v.release()
		}
	}
	return nil
}

// RuleBuildOptions selects execution and publication. OutDir requests a new
// disk-backed GraphAr snapshot. WorkDir enables resume and requires OutDir.
// The rule JSON owns the threshold, Top-K and tile dimensions.
type RuleBuildOptions struct {
	Engine  Engine
	OutDir  string
	WorkDir string
}

// BuildFromKernelJSON constructs a Graph from JSON-encoded `NodeFeatureTable` and `EdgeKernelSpec`.
func BuildFromKernelJSON(ctx context.Context, nodesJSON, specJSON string, opts RuleBuildOptions) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.BuildFromKernelJSON(nodesJSON, specJSON, int(opts.Engine), opts.OutDir, opts.WorkDir)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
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

func newImplicitGraph(raw ffi.ImplicitGraphRaw) *ImplicitGraph {
	ig := &ImplicitGraph{
		rawPtr:  raw.Ptr,
		release: raw.Release,
		Nodes:   raw.Nodes,
		Dim:     raw.Dim,
	}
	runtime.SetFinalizer(ig, func(value *ImplicitGraph) { _ = value.Close() })
	return ig
}

// NewImplicitGraph creates a zero-edge factorized ImplicitGraph (`keyFactors` may be nil for symmetric graphs).
func NewImplicitGraph(ctx context.Context, numNodes, dim int, queryFactors, keyFactors []float32, featureMapJSON string) (*ImplicitGraph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if numNodes < 0 || dim <= 0 {
		return nil, ErrInvalidConfig
	}
	raw, err := ffi.NewImplicitGraph(numNodes, dim, queryFactors, keyFactors, featureMapJSON)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newImplicitGraph(raw), nil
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
	scores, err := ffi.ImplicitGraphPageRank(ig.rawPtr, nil, alpha, maxIters, tolL1)
	return scores, wrapErr(err)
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
	scores, err := ffi.ImplicitGraphPageRank(ig.rawPtr, seeds, alpha, maxIters, tolL1)
	return scores, wrapErr(err)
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
	hubs, auths, err := ffi.ImplicitGraphHITS(ig.rawPtr, maxIters, tol)
	return hubs, auths, wrapErr(err)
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
	raw, err := ffi.ImplicitGraphMaterializeTopK(ig.rawPtr, topK, thresholdTau)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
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
