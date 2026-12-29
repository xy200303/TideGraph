package tidegraph

import (
	"context"
	"encoding/json"

	"github.com/xy200303/TideGraph/sdks/go/internal/ffi"
)

// BFSPlan describes one local execution selected by the Rust planner.
type BFSPlan struct {
	BatchPlan
	EdgePageEntries       *uint64 `json:"edge_page_entries"`
	Source                uint32  `json:"source"`
	ChunkCacheOnBacktrack bool    `json:"chunk_cache_on_backtrack"`
	FrontierBytes         uint64  `json:"frontier_bytes"`
	DistanceBytes         uint64  `json:"distance_bytes"`
	MaxFrames             uint64  `json:"max_frames"`
}

// BFSExecution is published only after the last batch has been released.
type BFSExecution struct {
	Plan          BFSPlan `json:"plan"`
	OutputBatches uint64  `json:"output_batches"`
	Work          struct {
		Levels                     uint64 `json:"levels"`
		VisitedNodes               uint64 `json:"visited_nodes"`
		PagesRead                  uint64 `json:"pages_read"`
		EdgesScanned               uint64 `json:"edges_scanned"`
		ChunksRead                 uint64 `json:"chunks_read"`
		ChunkCacheHits             uint64 `json:"chunk_cache_hits"`
		ChunkCachePeakBytes        uint64 `json:"chunk_cache_peak_bytes"`
		ChunkCachePressureReleases uint64 `json:"chunk_cache_pressure_releases"`
		SparseLevels               uint64 `json:"sparse_levels"`
		DenseLevels                uint64 `json:"dense_levels"`
	} `json:"work"`
	IO PageIO `json:"io"`
}

// ExplainBFSBatches plans the operation without traversing adjacency.
func (g *Graph) ExplainBFSBatches(ctx context.Context, source uint32, engine Engine, opts BatchOptions) (BFSPlan, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return BFSPlan{}, err
	}
	defer unlock()
	raw, err := ffi.ExplainBFSBatches(ptr, source, int(engine), opts)
	if err != nil {
		return BFSPlan{}, wrapErr(err)
	}
	var plan BFSPlan
	err = json.Unmarshal([]byte(raw), &plan)
	return plan, err
}

func (g *Graph) openBFS(ctx context.Context, source uint32, engine Engine, opts BatchOptions) (ffi.BatchReader[uint32], error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	// Only native traversal needs the graph. Never hold the graph lock while
	// calling a consumer that might close or mutate the original handle.
	reader, err := ffi.OpenBFS(ctx, ptr, source, int(engine), opts)
	return reader, wrapErr(err)
}

// BFSBatches completes local traversal and delivers consecutive node ranges.
// Distances are read-only and valid only inside visit. Copy retained values.
// Return an error to stop delivery. Context cancellation stops traversal at
// the next native checkpoint or delivery before the next batch.
func (g *Graph) BFSBatches(ctx context.Context, source uint32, engine Engine, opts BatchOptions, visit func(first int, distances []uint32) error) (BFSExecution, error) {
	if visit == nil {
		return BFSExecution{}, ErrInvalidConfig
	}
	reader, err := g.openBFS(ctx, source, engine, opts)
	if err != nil {
		return BFSExecution{}, err
	}
	return deliverBatches[BFSExecution](ctx, reader, visit)
}
