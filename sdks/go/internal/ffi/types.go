// Package ffi encapsulates the C99 ABI (`include/tidegraph.h`) cgo bindings and their pure-Go
// fallback stubs when built without `-tags tidegraph_cgo`.
package ffi

import (
	"errors"
	"fmt"
	"unsafe"
)

// ErrNotEnabled is returned by local native calls when built without `-tags tidegraph_cgo`.
var ErrNotEnabled = errors.New("tidegraph: local embedded mode requires building with `-tags tidegraph_cgo` and libtidegraph_ffi")

// ErrInvalidConfig marks invalid slice dimensions or empty peer lists detected before entering C.
var ErrInvalidConfig = errors.New("tidegraph: invalid configuration")

// StatusFailure carries a non-zero `TgStatus` code and error message across the internal FFI boundary.
type StatusFailure struct {
	Code    int
	Message string
}

func (e *StatusFailure) Error() string {
	return fmt.Sprintf("tidegraph: status(%d): %s", e.Code, e.Message)
}

type GraphRaw struct {
	Ptr         unsafe.Pointer
	Release     func()
	Nodes       int
	Edges       int
	Directed    bool
	DiskScanned bool
	Density     float64
}

type FeatureSetRaw struct {
	Ptr      unsafe.Pointer
	Release  func()
	Nodes    int
	Features int
}

type VectorSetRaw struct {
	Ptr     unsafe.Pointer
	Release func()
	Nodes   int
	Dim     int
}

type ImplicitGraphRaw struct {
	Ptr     unsafe.Pointer
	Release func()
	Nodes   int
	Dim     int
}

type MetaStoreRaw struct {
	Ptr     unsafe.Pointer
	Release func()
}

type EdgeItem struct {
	Src    uint32
	Dst    uint32
	Weight float32
}

type TemporalEdgeItem struct {
	Src         uint32
	Dst         uint32
	Weight      float32
	TimestampMs int64
}

type TypedEdgeItem struct {
	Src       uint32
	Dst       uint32
	Weight    float32
	EdgeType  uint16
	EdgeSeqID int64
}

type NodeTypeItem struct {
	NodeID   uint32
	NodeType uint16
}

type CSVEdgeOpts struct {
	Mode           string
	TimestampCol   string
	HasHeader      bool
	Delimiter      byte
	Directed       bool
	SrcCol         string
	DstCol         string
	WeightCol      string
	NodesCSVPath   string
	NodeCol        string
	NodesHasHeader bool
	ChunkNodes     int
	CacheDir       string
}

type FeatureLoadOpts struct {
	Mode           string
	HostLimitBytes *uint64
	HasHeader      bool
	Delimiter      byte
	ItemSep        byte
	WeightedIDF    bool
	NodeCol        string
	FeaturesCol    string
	TileNodes      int
	CacheDir       string
}

type PGEdgeOpts struct {
	Mode              string
	HostLimitBytes    *uint64
	ScratchLimitBytes *uint64
	Directed          bool
	DirectNodeIDs     bool
	NumNodesHint      int
	NodesQuery        string
	ChunkNodes        int
	CacheDir          string
}

type BuildOpts struct {
	TopK              uint32
	Threshold         float32
	TileNodes         uint32
	Neighbors         string // "directed" (default), "union", or "mutual"
	WorkDir           string
	ReturnDiskScanned bool
	OutDir            string
	Engine            int
}

type HTMLExportOpts struct {
	MaxNodes    int
	MaxEdges    int
	CoordsX     []float32
	CoordsY     []float32
	Communities []uint32
	NodeScores  []float32
}

type TriangleStatsRaw struct {
	Total           uint64
	PerNode         []uint64
	LocalClustering []float32
}

type AStarResultRaw struct {
	Found    bool
	Distance float32
	Path     []uint32
}

type BellmanFordResultRaw struct {
	HasNegativeCycle bool
	Distances        []float32
	Predecessors     []uint32
}

type ShortestPathRaw struct {
	Distance float32
	Nodes    []uint32
}

type MaxFlowResultRaw struct {
	MaxFlow         float64
	SourcePartition []bool
}

type TrussEdgeRaw struct {
	Src       uint32
	Dst       uint32
	Trussness uint32
}

type KTrussResultRaw struct {
	MaxTruss uint32
	Edges    []TrussEdgeRaw
}

type ColoringResultRaw struct {
	NumColors uint32
	Colors    []uint32
}

type MatchingResultRaw struct {
	TotalWeight float64
	Pairs       []EdgeItem
}

type PropagateResultRaw struct {
	States     []float32
	Channels   int
	Iterations uint32
	ResidualL1 float32
}

type ArrowEdgeOpts struct {
	Mode, CacheDir, EdgeTypeCol, EdgeSeqIDCol string
	NumNodesHint, ChunkNodes                  int
	HostLimitBytes, ScratchLimitBytes         *uint64
	RetainExtraProperties                     *bool
	SrcCol                                    string
	DstCol                                    string
	WeightCol                                 string
	TimestampCol                              string
	Directed                                  bool
}

type ArrowCSROut struct {
	IndptrArray   unsafe.Pointer
	IndptrSchema  unsafe.Pointer
	IndicesArray  unsafe.Pointer
	IndicesSchema unsafe.Pointer
	WeightsArray  unsafe.Pointer
	WeightsSchema unsafe.Pointer
}

// CatalogOptions sets local catalog admission limits. Zero ChunkNodes selects the IPC default.
type CatalogOptions struct {
	Mode           string
	ChunkNodes     int
	HostLimitBytes *uint64
}

// BatchOptions distinguishes omitted limits (nil) from explicit zero.
type BatchOptions struct {
	HostLimitBytes       *uint64
	ScratchLimitBytes    *uint64
	ChunkCacheLimitBytes *uint64
	ScratchDir           string
}

type PageRankParams struct {
	Alpha    float32 `json:"alpha"`
	MaxIters uint32  `json:"max_iters"`
	TolL1    float32 `json:"tol_l1"`
}

// BatchReader pins the current Arrow array only for the duration of visit.
type BatchReader[T uint32 | float32] interface {
	Next(visit func(int, []T) error) (bool, error)
	ReportJSON() (string, error)
	Close()
}

// PreflightTarget asks Rust for the resident CPU estimate after loading.
type PreflightTarget struct {
	Operator  string
	Algorithm string
}
