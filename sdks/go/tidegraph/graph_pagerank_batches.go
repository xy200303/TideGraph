package tidegraph

import (
	"context"
	"encoding/json"

	"github.com/xy200303/TideGraph/sdks/go/internal/ffi"
)

// PageRankParams selects the damping factor, iteration cap and L1 tolerance.
type PageRankParams = ffi.PageRankParams

type PageRankPlan struct {
	BatchPlan
	EdgePageEntries   *uint64        `json:"edge_page_entries"`
	Params            PageRankParams `json:"params"`
	ScoreBytes        uint64         `json:"score_bytes"`
	AccumulatorBytes  uint64         `json:"accumulator_bytes"`
	ScoreFrames       uint64         `json:"score_frames"`
	AccumulatorFrames uint64         `json:"accumulator_frames"`
}

type PageRankExecution struct {
	Plan          PageRankPlan `json:"plan"`
	OutputBatches uint64       `json:"output_batches"`
	IO            PageIO       `json:"io"`
	Work          struct {
		Iterations                 uint32  `json:"iterations"`
		ResidualL1                 float32 `json:"residual_l1"`
		Converged                  bool    `json:"converged"`
		ScoreSum                   float64 `json:"score_sum"`
		DanglingMass               float64 `json:"dangling_mass"`
		EdgesScanned               uint64  `json:"edges_scanned"`
		EdgePagesRead              uint64  `json:"edge_pages_read"`
		WeightsReadAhead           uint64  `json:"weights_read_ahead"`
		ChunksRead                 uint64  `json:"chunks_read"`
		ChunkCacheHits             uint64  `json:"chunk_cache_hits"`
		ChunkCachePeakBytes        uint64  `json:"chunk_cache_peak_bytes"`
		ChunkCachePressureReleases uint64  `json:"chunk_cache_pressure_releases"`
		AccumulatorIO              PageIO  `json:"accumulator_io"`
	} `json:"work"`
}

// ExplainPageRankBatches plans both score and accumulator storage.
func (g *Graph) ExplainPageRankBatches(ctx context.Context, params PageRankParams, engine Engine, opts BatchOptions) (PageRankPlan, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return PageRankPlan{}, err
	}
	defer unlock()
	raw, err := ffi.ExplainPageRankBatches(ptr, params, int(engine), opts)
	if err != nil {
		return PageRankPlan{}, wrapErr(err)
	}
	var plan PageRankPlan
	err = json.Unmarshal([]byte(raw), &plan)
	return plan, err
}

func (g *Graph) openPageRank(ctx context.Context, params PageRankParams, engine Engine, opts BatchOptions) (ffi.BatchReader[float32], error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	reader, err := ffi.OpenPageRank(ctx, ptr, params, int(engine), opts)
	return reader, wrapErr(err)
}

// PageRankBatches borrows read-only final scores during visit. Copy retained values.
// Check Work.Converged in the report before publishing a solution.
func (g *Graph) PageRankBatches(ctx context.Context, params PageRankParams, engine Engine, opts BatchOptions, visit func(first int, scores []float32) error) (PageRankExecution, error) {
	if visit == nil {
		return PageRankExecution{}, ErrInvalidConfig
	}
	reader, err := g.openPageRank(ctx, params, engine, opts)
	if err != nil {
		return PageRankExecution{}, err
	}
	return deliverBatches[PageRankExecution](ctx, reader, visit)
}
