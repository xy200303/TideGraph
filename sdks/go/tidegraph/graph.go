package tidegraph

import (
	"context"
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
