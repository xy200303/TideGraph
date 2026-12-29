package tidegraph

import (
	"context"
	"encoding/json"

	"github.com/xy200303/TideGraph/sdks/go/internal/ffi"
)

// BatchOptions controls job-local memory, scratch files and decoded block reuse.
// A nil limit selects the planner default. Zero forbids that resource.
type BatchOptions = ffi.BatchOptions

// BatchPlan identifies the selected kernel and job limits.
type BatchPlan struct {
	BackendGeneration    uint64  `json:"backend_generation"`
	ContractVersion      uint16  `json:"contract_version"`
	Nodes                uint64  `json:"nodes"`
	Engine               string  `json:"engine"`
	EngineSource         string  `json:"engine_source"`
	Backend              string  `json:"backend"`
	Kernel               string  `json:"kernel"`
	Storage              string  `json:"storage"`
	BatchNodes           uint64  `json:"batch_nodes"`
	WindowBytes          uint64  `json:"window_bytes"`
	ChunkCacheLimitBytes uint64  `json:"chunk_cache_limit_bytes"`
	MinimumHostBytes     uint64  `json:"minimum_host_bytes"`
	PeakHostBytes        uint64  `json:"peak_host_bytes"`
	ScratchBytes         uint64  `json:"scratch_bytes"`
	MemoryWatermarkPct   uint8   `json:"memory_watermark_pct"`
	AvailableHostBytes   *uint64 `json:"available_host_bytes"`
}

// PageIO records scratch I/O for one numeric column.
type PageIO struct {
	Reads            uint64 `json:"reads"`
	Writes           uint64 `json:"writes"`
	ReadBytes        uint64 `json:"read_bytes"`
	WrittenBytes     uint64 `json:"written_bytes"`
	Evictions        uint64 `json:"evictions"`
	PeakFrames       uint64 `json:"peak_frames"`
	PressureReleases uint64 `json:"pressure_releases"`
}

func deliverBatches[R any, T uint32 | float32](ctx context.Context, reader ffi.BatchReader[T], visit func(int, []T) error) (R, error) {
	var zero R
	defer reader.Close()
	for {
		if err := ctx.Err(); err != nil {
			return zero, err
		}
		more, err := reader.Next(visit)
		if err != nil {
			return zero, wrapErr(err)
		}
		if !more {
			break
		}
	}
	raw, err := reader.ReportJSON()
	if err != nil {
		return zero, wrapErr(err)
	}
	var report R
	err = json.Unmarshal([]byte(raw), &report)
	return report, err
}
