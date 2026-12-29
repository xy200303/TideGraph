package tidegraph

import (
	"context"
	"unsafe"

	"github.com/xy200303/TideGraph/sdks/go/internal/ffi"
)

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
