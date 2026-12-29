package tidegraph

import (
	"context"
	"encoding/json"

	"github.com/xy200303/TideGraph/sdks/go/internal/ffi"
)

// WCCPlan describes one local execution selected by the Rust planner.
type WCCPlan struct {
	BatchPlan
	EdgePageEntries *uint64 `json:"edge_page_entries"`
	Entries         uint64  `json:"entries"`
	LabelBytes      uint64  `json:"label_bytes"`
	ReadAhead       bool    `json:"read_ahead"`
	MaxFrames       uint64  `json:"max_frames"`
}

type WCCExecution struct {
	Plan          WCCPlan `json:"plan"`
	OutputBatches uint64  `json:"output_batches"`
	Work          struct {
		Components      uint64  `json:"components"`
		EdgePageEntries *uint64 `json:"edge_page_entries"`
		Entries         uint64  `json:"entries"`
		ChunksRead      uint64  `json:"chunks_read"`
		PagesRead       uint64  `json:"pages_read"`
	} `json:"work"`
	IO PageIO `json:"io"`
}

// ExplainWCCBatches plans the operation without traversing adjacency.
func (g *Graph) ExplainWCCBatches(ctx context.Context, engine Engine, opts BatchOptions) (WCCPlan, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return WCCPlan{}, err
	}
	defer unlock()
	raw, err := ffi.ExplainWCCBatches(ptr, int(engine), opts)
	if err != nil {
		return WCCPlan{}, wrapErr(err)
	}
	var plan WCCPlan
	err = json.Unmarshal([]byte(raw), &plan)
	return plan, err
}

func (g *Graph) openWCC(ctx context.Context, engine Engine, opts BatchOptions) (ffi.BatchReader[uint32], error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	// Only native traversal needs the graph. Never hold the graph lock while
	// calling a consumer that might close or mutate the original handle.
	reader, err := ffi.OpenWCC(ctx, ptr, int(engine), opts)
	return reader, wrapErr(err)
}

// WCCBatches completes local traversal and delivers consecutive node ranges.
// Labels are read-only and valid only inside visit. Copy retained values.
// Return an error to stop delivery. Context cancellation stops traversal at
// the next native checkpoint or delivery before the next batch.
func (g *Graph) WCCBatches(ctx context.Context, engine Engine, opts BatchOptions, visit func(first int, labels []uint32) error) (WCCExecution, error) {
	if visit == nil {
		return WCCExecution{}, ErrInvalidConfig
	}
	reader, err := g.openWCC(ctx, engine, opts)
	if err != nil {
		return WCCExecution{}, err
	}
	return deliverBatches[WCCExecution](ctx, reader, visit)
}
