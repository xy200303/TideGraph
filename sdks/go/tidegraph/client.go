package tidegraph

import (
	"context"
	"errors"
	"fmt"
	"unsafe"

	"github.com/xy200303/TideGraph/sdks/go/internal/ffi"
)

// Engine selects the target compute hardware backend (`EngineAuto`, `EngineCPU`, `EngineGPU`, `EngineCUDA`, `EngineWGPU`).
type Engine int

const (
	EngineDefault    Engine = -1
	EngineAuto       Engine = 0
	EngineCPU        Engine = 1
	EngineCPURoaring Engine = 2
	EngineGPU        Engine = 3
	EngineCUDA       Engine = 4
	EngineWGPU       Engine = 5
)

// Status mirrors `TgStatus` from the C99 ABI so callers can branch on the failure class directly.
type Status int

const (
	StatusOK                 Status = 0
	StatusInvalidArgument    Status = 1
	StatusIO                 Status = 2
	StatusBackendUnavailable Status = 3
	StatusRuntime            Status = 4
	StatusBackendUnsupported Status = 5
	StatusPanicCaught        Status = 99
)

// String returns the canonical snake_case name of the status.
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

// StatusError is returned for every failed native call. Use `errors.As` to inspect Status.
type StatusError struct {
	Status  Status
	Message string
}

func (e *StatusError) Error() string {
	return fmt.Sprintf("tidegraph: %s: %s", e.Status, e.Message)
}

var (
	ErrClosedHandle       = errors.New("tidegraph: handle is already closed")
	ErrInvalidConfig      = ffi.ErrInvalidConfig
	ErrCgoNotEnabledBuild = ffi.ErrNotEnabled
)

func wrapErr(err error) error {
	if err == nil {
		return nil
	}
	var sf *ffi.StatusFailure
	if errors.As(err, &sf) {
		return &StatusError{Status: Status(sf.Code), Message: sf.Message}
	}
	return err
}

// BuildOptions configures streaming Top-K similarity graph construction (`BuildJaccard`, `BuildMinHash`, `BuildCosineKNN`).
type BuildOptions struct {
	TopK      uint32
	Threshold float32
	OutDir    string
	Engine    Engine
}

func (o BuildOptions) toFFI() ffi.BuildOpts {
	return ffi.BuildOpts{
		TopK:      o.TopK,
		Threshold: o.Threshold,
		OutDir:    o.OutDir,
		Engine:    int(o.Engine),
	}
}

// CSVEdgeOptions configures explicit column names, companion `nodes.csv`, and out-of-core chunking
// for [ImportCSVWithOptions] and [ScanCSV].
type CSVEdgeOptions struct {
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

func (o CSVEdgeOptions) toFFI() ffi.CSVEdgeOpts {
	return ffi.CSVEdgeOpts{
		HasHeader:      o.HasHeader,
		Delimiter:      o.Delimiter,
		Directed:       o.Directed,
		SrcCol:         o.SrcCol,
		DstCol:         o.DstCol,
		WeightCol:      o.WeightCol,
		NodesCSVPath:   o.NodesCSVPath,
		NodeCol:        o.NodeCol,
		NodesHasHeader: o.NodesHasHeader,
		ChunkNodes:     o.ChunkNodes,
		CacheDir:       o.CacheDir,
	}
}

// FeatureCSVOptions configures sparse feature CSV loading and scanning.
type FeatureCSVOptions struct {
	HasHeader   bool
	Delimiter   byte
	ItemSep     byte
	WeightedIDF bool
	NodeCol     string
	FeaturesCol string
	TileNodes   int
	CacheDir    string
}

func (o FeatureCSVOptions) toFFI() ffi.FeatureCSVOpts {
	return ffi.FeatureCSVOpts{
		HasHeader:   o.HasHeader,
		Delimiter:   o.Delimiter,
		ItemSep:     o.ItemSep,
		WeightedIDF: o.WeightedIDF,
		NodeCol:     o.NodeCol,
		FeaturesCol: o.FeaturesCol,
		TileNodes:   o.TileNodes,
		CacheDir:    o.CacheDir,
	}
}

// PGEdgeOptions configures PostgreSQL binary `COPY` edge ingestion ([ImportPGWithOptions] and [ScanPG]).
type PGEdgeOptions struct {
	Directed      bool
	DirectNodeIDs bool
	NumNodesHint  int
	NodesQuery    string
	ChunkNodes    int
	CacheDir      string
}

func (o PGEdgeOptions) toFFI() ffi.PGEdgeOpts {
	return ffi.PGEdgeOpts{
		Directed:      o.Directed,
		DirectNodeIDs: o.DirectNodeIDs,
		NumNodesHint:  o.NumNodesHint,
		NodesQuery:    o.NodesQuery,
		ChunkNodes:    o.ChunkNodes,
		CacheDir:      o.CacheDir,
	}
}

// HTMLExportOptions configures zero-compute Cosmos.gl (@cosmos.gl/graph) Nebula Atlas HTML export.
// Nil slices never trigger hidden community detection, PageRank, or CPU layout iterations.
type HTMLExportOptions struct {
	MaxNodes    int
	MaxEdges    int
	CoordsX     []float32
	CoordsY     []float32
	Communities []uint32
	NodeScores  []float32
}

// ArrowEdgeOptions configures zero-copy Arrow C Data Interface (`ArrowArray` + `ArrowSchema`)
// edge ingestion via [ImportArrowBatch].
type ArrowEdgeOptions struct {
	SrcCol       string
	DstCol       string
	WeightCol    string
	TimestampCol string
	Directed     bool
}

// ArrowCSRExport holds destination C pointers to `struct ArrowArray` and `struct ArrowSchema`
// populated via zero-copy Arrow C Data Interface transfer in [Graph.ExportArrowCSR] / [ExportArrowCSR].
type ArrowCSRExport struct {
	IndptrArray   unsafe.Pointer
	IndptrSchema  unsafe.Pointer
	IndicesArray  unsafe.Pointer
	IndicesSchema unsafe.Pointer
	WeightsArray  unsafe.Pointer
	WeightsSchema unsafe.Pointer
}

// Edge is a weighted directed edge between two 0-based node IDs.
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

// TypedEdge is a weighted edge carrying a 16-bit ontology relation type and 64-bit provenance sequence ID (`kg_edges.seq_id`).
type TypedEdge struct {
	Src       uint32
	Dst       uint32
	Weight    float32
	EdgeType  uint16
	EdgeSeqID int64
}

// NodeTypeUpdate assigns a 16-bit ontology vertex type (`0..63` bitmask-indexable, up to `65535`) to `NodeID`.
type NodeTypeUpdate struct {
	NodeID   uint32
	NodeType uint16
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

// PropagateResult holds converged vertex states, channel count, executed supersteps,
// and final L1 residual returned by [Graph.PropagateJSON].
type PropagateResult struct {
	States     []float32
	Channels   int
	Iterations uint32
	ResidualL1 float32
}

// ERGMFitOptions configures Exponential Random Graph Model (`ERGM`) parameter inference.
// Terms may be shorthand strings (e.g. `"edges"`, `"mutual"`, `"gwesp:0.5"`, `"nodematch"`)
// or structured maps (e.g. `map[string]any{"term": "nodematch", "values": []uint32{...}}`).
type ERGMFitOptions struct {
	Terms          []any   `json:"terms"`
	Method         string  `json:"method,omitempty"`
	NegSampleRatio int     `json:"neg_sample_ratio"`
	BootstrapReps  int     `json:"bootstrap_reps,omitempty"`
	MaxIters       uint32  `json:"max_iters,omitempty"`
	Tol            float64 `json:"tol,omitempty"`
	L2Penalty      float64 `json:"l2_penalty,omitempty"`
	MCMCPhases     uint32  `json:"mcmc_phases,omitempty"`
	MCMCBurnIn     int     `json:"mcmc_burn_in,omitempty"`
	MCMCSamples    int     `json:"mcmc_samples,omitempty"`
	MCMCInterval   int     `json:"mcmc_interval,omitempty"`
	MCMCChains     int     `json:"mcmc_chains,omitempty"`
	Seed           uint64  `json:"seed,omitempty"`
}

// ERGMTermEstimate holds the fitted coefficient, standard error, Wald test, and MCMC convergence
// bias for one sufficient-statistic term in an ERGM.
type ERGMTermEstimate struct {
	Name             string   `json:"name"`
	Theta            float64  `json:"theta"`
	StdError         float64  `json:"std_error"`
	ZScore           float64  `json:"z_score"`
	PValue           float64  `json:"p_value"`
	ObservedStat     float64  `json:"observed_stat"`
	MCMCTRatio       *float64 `json:"mcmc_t_ratio,omitempty"`
	MCMCLag1Autocorr *float64 `json:"mcmc_lag1_autocorr,omitempty"`
	MCMCESS          *float64 `json:"mcmc_ess,omitempty"`
}

// ERGMFitResult holds the statistical output of local or remote ERGM parameter estimation.
type ERGMFitResult struct {
	MethodUsed        string             `json:"method_used"`
	IsApproximate     bool               `json:"is_approximate"`
	PrecisionNote     string             `json:"precision_note"`
	Estimates         []ERGMTermEstimate `json:"estimates"`
	Covariance        []float64          `json:"covariance,omitempty"`
	LogLikelihood     float64            `json:"log_likelihood"`
	AIC               float64            `json:"aic"`
	BIC               float64            `json:"bic"`
	NumNodes          int                `json:"num_nodes"`
	NumEdges          int                `json:"num_edges"`
	EvaluatedDyads    uint64             `json:"evaluated_dyads"`
	Iterations        uint32             `json:"iterations"`
	Converged         bool               `json:"converged"`
	DegeneracyWarning bool               `json:"degeneracy_warning"`
}

// ERGMSimulateOptions configures Tie-No-Tie (`TNT`) Markov chain ERGM graph simulation.
type ERGMSimulateOptions struct {
	Terms             []any     `json:"terms"`
	Theta             []float64 `json:"theta"`
	BurnIn            int       `json:"burn_in,omitempty"`
	StartFromObserved bool      `json:"start_from_observed,omitempty"`
	Seed              uint64    `json:"seed,omitempty"`
}

// ERGMGofOptions configures parallel Tie-No-Tie (`TNT`) Monte Carlo Goodness-of-Fit diagnostics.
type ERGMGofOptions struct {
	Terms             []any     `json:"terms"`
	Theta             []float64 `json:"theta"`
	NSim              int       `json:"nsim,omitempty"`
	BurnIn            int       `json:"burn_in,omitempty"`
	Interval          int       `json:"interval,omitempty"`
	MCMCChains        int       `json:"mcmc_chains,omitempty"`
	MaxDegreeBin      int       `json:"max_degree_bin,omitempty"`
	MaxESPBin         int       `json:"max_esp_bin,omitempty"`
	MaxDistanceBin    int       `json:"max_distance_bin,omitempty"`
	IncludeDistance   *bool     `json:"include_distance,omitempty"`
	DistancePivots    int       `json:"distance_pivots,omitempty"`
	StartFromObserved bool      `json:"start_from_observed,omitempty"`
	Seed              uint64    `json:"seed,omitempty"`
}

// ERGMGofBin holds observed vs. simulated summary quantiles and empirical MC p-value for one GOF statistic.
type ERGMGofBin struct {
	Category  string  `json:"category"`
	Label     string  `json:"label"`
	BinIndex  uint32  `json:"bin_index"`
	Observed  float64 `json:"observed"`
	SimMean   float64 `json:"sim_mean"`
	SimSD     float64 `json:"sim_sd"`
	SimMin    float64 `json:"sim_min"`
	SimQ025   float64 `json:"sim_q025"`
	SimMedian float64 `json:"sim_median"`
	SimQ975   float64 `json:"sim_q975"`
	SimMax    float64 `json:"sim_max"`
	ZScore    float64 `json:"z_score"`
	PValue    float64 `json:"p_value"`
}

// ERGMGofResult holds the complete ERGM Goodness-of-Fit diagnostic report.
type ERGMGofResult struct {
	NSim               int          `json:"nsim"`
	BurnIn             int          `json:"burn_in"`
	Interval           int          `json:"interval"`
	NumNodes           int          `json:"num_nodes"`
	NumEdges           int          `json:"num_edges"`
	IsDirected         bool         `json:"is_directed"`
	IsApproximate      bool         `json:"is_approximate"`
	PrecisionNote      string       `json:"precision_note"`
	MaxModelAbsTRatio  float64      `json:"max_model_abs_t_ratio"`
	MinPValue          float64      `json:"min_p_value"`
	PassRate05         float64      `json:"pass_rate_05"`
	Bins               []ERGMGofBin `json:"bins"`
}

func edgesToFFI(edges []Edge) []ffi.EdgeItem {
	out := make([]ffi.EdgeItem, len(edges))
	for i, e := range edges {
		out[i] = ffi.EdgeItem{Src: e.Src, Dst: e.Dst, Weight: e.Weight}
	}
	return out
}

func edgesFromFFI(items []ffi.EdgeItem) []Edge {
	out := make([]Edge, len(items))
	for i, e := range items {
		out[i] = Edge{Src: e.Src, Dst: e.Dst, Weight: e.Weight}
	}
	return out
}

func temporalEdgesToFFI(edges []TemporalEdge) []ffi.TemporalEdgeItem {
	out := make([]ffi.TemporalEdgeItem, len(edges))
	for i, e := range edges {
		out[i] = ffi.TemporalEdgeItem{Src: e.Src, Dst: e.Dst, Weight: e.Weight, TimestampMs: e.TimestampMs}
	}
	return out
}

func typedEdgesToFFI(edges []TypedEdge) []ffi.TypedEdgeItem {
	out := make([]ffi.TypedEdgeItem, len(edges))
	for i, e := range edges {
		out[i] = ffi.TypedEdgeItem{
			Src:       e.Src,
			Dst:       e.Dst,
			Weight:    e.Weight,
			EdgeType:  e.EdgeType,
			EdgeSeqID: e.EdgeSeqID,
		}
	}
	return out
}

func nodeTypesToFFI(items []NodeTypeUpdate) []ffi.NodeTypeItem {
	out := make([]ffi.NodeTypeItem, len(items))
	for i, it := range items {
		out[i] = ffi.NodeTypeItem{NodeID: it.NodeID, NodeType: it.NodeType}
	}
	return out
}

// SetEngine sets the process-wide default execution backend (`EngineAuto`, `EngineCPU`, `EngineGPU`).
func SetEngine(engine Engine) error {
	return wrapErr(ffi.SetEngine(int(engine)))
}

// SetEngineName sets the process-wide default execution backend by registered plugin name
// (e.g. "cpu", "gpu", "cuda", "wgpu", "distributed", "graphscope").
func SetEngineName(name string) error {
	return wrapErr(ffi.SetEngineName(name))
}

// CurrentEngineName returns the active engine name on the calling thread.
func CurrentEngineName() (string, error) {
	name, err := ffi.CurrentEngineName()
	return name, wrapErr(err)
}

// ListBackendsJSON returns a JSON array describing all registered plugins, availability, and supported operators.
func ListBackendsJSON() (string, error) {
	raw, err := ffi.ListBackendsJSON()
	return raw, wrapErr(err)
}

// ConnectCluster registers a `tg-distributed` peer-to-peer worker cluster in the native BackendRegistry.
func ConnectCluster(peers []string, clusterName string) error {
	return wrapErr(ffi.ConnectCluster(peers, clusterName))
}

// ResetEngine clears any process-wide SetEngine override.
func ResetEngine() error {
	return wrapErr(ffi.ResetEngine())
}

// ImportCSV imports an existing graph into memory from a CSV/TSV edge list.
func ImportCSV(ctx context.Context, csvPath string, hasHeader bool, delimiter byte, directed bool) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.ImportCSV(csvPath, hasHeader, delimiter, directed)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// ImportCSVWithOptions imports a CSV/TSV edge list into memory using explicit header column names
// (`SrcCol`, `DstCol`, `WeightCol`) and/or a separate vertex CSV (`NodesCSVPath`, `NodeCol`).
func ImportCSVWithOptions(ctx context.Context, csvPath string, opts CSVEdgeOptions) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.ImportCSVWithOptions(csvPath, opts.toFFI())
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// ScanCSV lazily mounts a large CSV/TSV edge list via external 2-pass bucket-sorting into chunked disk files,
// returning a `< 1 MB` DiskScanned Graph supporting out-of-core streaming and on-demand subgraphs.
func ScanCSV(ctx context.Context, csvPath string, opts CSVEdgeOptions) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.ScanCSV(csvPath, opts.toFFI())
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// ImportGraphAr imports an existing persisted graph into memory from an Apache GraphAr directory.
func ImportGraphAr(ctx context.Context, rootDir string) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.ImportGraphAr(rootDir)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// ScanGraphAr lazily mounts an Apache GraphAr directory (`< 1 MB` initial RAM) for out-of-core streaming.
func ScanGraphAr(ctx context.Context, rootDir string) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.ScanGraphAr(rootDir)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// ImportEdges builds an in-memory graph from weighted edge tuples.
func ImportEdges(ctx context.Context, edges []Edge, directed bool, numNodes int) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.ImportEdges(edgesToFFI(edges), directed, numNodes)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// ImportTemporalEdges constructs a temporal in-memory graph from `(Src, Dst, Weight, TimestampMs)` tuples.
func ImportTemporalEdges(ctx context.Context, edges []TemporalEdge, directed bool, numNodes int) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if numNodes < 0 {
		return nil, ErrInvalidConfig
	}
	raw, err := ffi.ImportTemporalEdges(temporalEdgesToFFI(edges), directed, numNodes)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// ImportCSR builds a graph from CSR arrays (`indptr` has `numNodes + 1` entries).
func ImportCSR(ctx context.Context, numNodes int, indptr []int64, indices []uint32, weights []float32) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.ImportCSR(numNodes, indptr, indices, weights)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// ImportIPCMmap maps an Arrow IPC file without deserializing it.
func ImportIPCMmap(ctx context.Context, ipcPath string) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.ImportIPCMmap(ipcPath)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// ScanIPC mounts an Arrow IPC file as a `< 1 MB` out-of-core graph.
func ScanIPC(ctx context.Context, ipcPath string, chunkNodes int) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.ScanIPC(ipcPath, chunkNodes)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// ImportPG imports a graph into memory from PostgreSQL via `COPY (<query>) TO STDOUT (FORMAT BINARY)`.
func ImportPG(ctx context.Context, dsn, query string, directed bool) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.ImportPG(dsn, query, directed)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// ImportPGWithOptions imports a graph into memory from PostgreSQL with explicit PGEdgeOptions.
func ImportPGWithOptions(ctx context.Context, dsn, query string, opts PGEdgeOptions) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.ImportPGWithOptions(dsn, query, opts.toFFI())
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// ScanPG streams a larger-than-RAM PostgreSQL edge query into a `< 1 MB` DiskScanned Graph.
func ScanPG(ctx context.Context, dsn, query string, opts PGEdgeOptions) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.ScanPG(dsn, query, opts.toFFI())
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// ScanPGWithOptions is an explicit alias for [ScanPG], symmetric with [ImportPGWithOptions] and [ImportCSVWithOptions].
func ScanPGWithOptions(ctx context.Context, dsn, query string, opts PGEdgeOptions) (*Graph, error) {
	return ScanPG(ctx, dsn, query, opts)
}

// HasPostgresBackend reports whether the linked native TideGraph library was compiled with the
// `--features postgres` binary COPY connector. Always returns false in non-cgo builds.
func HasPostgresBackend() bool {
	return ffi.HasPostgresBackend()
}

// ImportGraphArURI imports an Apache GraphAr Parquet directory directly from an object store URI
// (`s3://`, `oss://`, `cos://`, `http(s)://`, `file://`, `memory://`) when built with `--features object-store`.
func ImportGraphArURI(ctx context.Context, uri string) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.ImportGraphArURI(uri)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// ImportTypedEdges constructs a typed provenance in-memory Graph from `(Src, Dst, Weight, EdgeType, EdgeSeqID)`
// tuples and optional per-vertex `nodeTypes`.
func ImportTypedEdges(ctx context.Context, edges []TypedEdge, nodeTypes []uint16, directed bool, numNodes int) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if numNodes < 0 {
		return nil, ErrInvalidConfig
	}
	raw, err := ffi.ImportTypedEdges(typedEdgesToFFI(edges), nodeTypes, directed, numNodes)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// HasObjectStoreBackend reports whether the linked native TideGraph library was compiled with `--features object-store`.
func HasObjectStoreBackend() bool {
	return ffi.HasObjectStoreBackend()
}

// HasRedbBackend reports whether the linked native TideGraph library was compiled with the
// `--features redb` embedded MVCC metadata store. Always returns false in non-cgo builds.
func HasRedbBackend() bool {
	return ffi.HasRedbBackend()
}

// EncodeRoaring serializes 0-based vertex IDs into standard portable 32-bit RoaringBitmap bytes,
// byte-for-byte compatible with PostgreSQL `pg_roaringbitmap`, Rust `roaring`, Python `pyroaring`,
// and `tidegraphd` Arrow Flight `RoaringMask` filters. Works in both `CGO_ENABLED=0` and `cgo` builds.
func EncodeRoaring(nodes []uint32) ([]byte, error) {
	out, err := ffi.EncodeRoaring(nodes)
	return out, wrapErr(err)
}

// DecodeRoaring deserializes standard portable 32-bit RoaringBitmap bytes into sorted vertex IDs.
// Works in both `CGO_ENABLED=0` and `cgo` builds.
func DecodeRoaring(roaringBytes []byte) ([]uint32, error) {
	out, err := ffi.DecodeRoaring(roaringBytes)
	return out, wrapErr(err)
}

// ExportPG bulk-writes edges of `g` (`(src, dst[, weight])`) into PostgreSQL `table` via binary `COPY FROM STDIN`.
func ExportPG(ctx context.Context, g *Graph, dsn, table string) (int, error) {
	if g == nil {
		return 0, ErrInvalidConfig
	}
	return g.ExportPG(ctx, dsn, table)
}

// ExportNodeScoresPG bulk-writes per-vertex `float32` scores (`(node_id, score)`) for `g` into PostgreSQL `table` via binary `COPY`.
func ExportNodeScoresPG(ctx context.Context, g *Graph, dsn, table string, scores []float32) (int, error) {
	if g == nil {
		return 0, ErrInvalidConfig
	}
	return g.ExportNodeScoresPG(ctx, dsn, table, scores)
}

// ExportNodeLabelsPG bulk-writes per-vertex `uint32` labels (`(node_id, label)`) for `g` into PostgreSQL `table` via binary `COPY`.
func ExportNodeLabelsPG(ctx context.Context, g *Graph, dsn, table string, labels []uint32) (int, error) {
	if g == nil {
		return 0, ErrInvalidConfig
	}
	return g.ExportNodeLabelsPG(ctx, dsn, table, labels)
}

// CompactToIPC streams a single-pass linear merge of `g`'s base CSR and pending delta mutations into Arrow IPC files.
func CompactToIPC(ctx context.Context, g *Graph, ipcPath string) error {
	if g == nil {
		return ErrInvalidConfig
	}
	return g.CompactToIPC(ctx, ipcPath)
}

// ExportCSV writes at most `maxEdges` edges of `g` to a CSV file.
func ExportCSV(ctx context.Context, g *Graph, path string, maxEdges int) error {
	if g == nil {
		return ErrInvalidConfig
	}
	return g.ExportCSV(ctx, path, maxEdges)
}

// ExportGraphAr writes `g` as chunked Apache GraphAr Parquet tiles.
func ExportGraphAr(ctx context.Context, g *Graph, dir string, chunkNodes int) error {
	if g == nil {
		return ErrInvalidConfig
	}
	return g.ExportGraphAr(ctx, dir, chunkNodes)
}

// ExportIPC writes the CSR arrays of `g` as 64-byte aligned Arrow IPC files.
func ExportIPC(ctx context.Context, g *Graph, path string) error {
	if g == nil {
		return ErrInvalidConfig
	}
	return g.ExportIPC(ctx, path)
}

// ExportHTML serializes `g` into a standalone Cosmograph WebGL GPU interactive HTML file.
func ExportHTML(ctx context.Context, g *Graph, htmlPath string, opts HTMLExportOptions) error {
	if g == nil {
		return ErrInvalidConfig
	}
	return g.ExportHTML(ctx, htmlPath, opts)
}

// ImportArrowBatch imports an edge table zero-copy from an Arrow C Data Interface `ArrowArray` + `ArrowSchema` pair.
func ImportArrowBatch(ctx context.Context, batchArray, batchSchema unsafe.Pointer, opts ArrowEdgeOptions) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.ImportArrowBatch(batchArray, batchSchema, ffi.ArrowEdgeOpts{
		SrcCol:       opts.SrcCol,
		DstCol:       opts.DstCol,
		WeightCol:    opts.WeightCol,
		TimestampCol: opts.TimestampCol,
		Directed:     opts.Directed,
	})
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// ExportArrowCSR exports `g`'s underlying CSR buffers (`indptr`, `indices`, `weights`) zero-copy via the Arrow C Data Interface.
func ExportArrowCSR(ctx context.Context, g *Graph, out ArrowCSRExport) error {
	if g == nil {
		return ErrInvalidConfig
	}
	return g.ExportArrowCSR(ctx, out)
}

// EncodeFeaturesCSR encodes pre-tokenized integer CSR feature sets into a rarity-ordered FeatureSet.
func EncodeFeaturesCSR(ctx context.Context, numNodes int, indptr []int64, indices []uint32, weightedIdf bool) (*FeatureSet, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(indptr) != numNodes+1 {
		return nil, ErrInvalidConfig
	}
	raw, err := ffi.EncodeFeaturesCSR(numNodes, indptr, indices, weightedIdf)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newFeatureSet(raw), nil
}

// LoadFeaturesCSV loads a sparse feature CSV into memory.
func LoadFeaturesCSV(ctx context.Context, csvPath string, opts FeatureCSVOptions) (*FeatureSet, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.LoadFeaturesCSV(csvPath, opts.toFFI())
	if err != nil {
		return nil, wrapErr(err)
	}
	return newFeatureSet(raw), nil
}

// ScanFeaturesCSV mounts a sparse feature CSV as disk tiles.
func ScanFeaturesCSV(ctx context.Context, csvPath string, opts FeatureCSVOptions) (*FeatureSet, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.ScanFeaturesCSV(csvPath, opts.toFFI())
	if err != nil {
		return nil, wrapErr(err)
	}
	return newFeatureSet(raw), nil
}

// LoadFeaturesParquet loads a sparse feature set from a Parquet file.
func LoadFeaturesParquet(ctx context.Context, parquetPath, nodeCol, featuresCol string, weightedIDF bool) (*FeatureSet, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.LoadFeaturesParquet(parquetPath, nodeCol, featuresCol, weightedIDF)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newFeatureSet(raw), nil
}

// LoadVectors loads and L2-normalizes a flat `numNodes x dim` embedding slice.
func LoadVectors(ctx context.Context, flatData []float32, dim int) (*VectorSet, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if dim <= 0 || len(flatData)%dim != 0 {
		return nil, ErrInvalidConfig
	}
	raw, err := ffi.LoadVectors(flatData, dim)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newVectorSet(raw), nil
}

// LoadVectorsPG streams `pgvector` (`vector` / `halfvec`) or `float4[]` / `float8[]` embeddings
// from PostgreSQL via binary `COPY` into an L2-normalized VectorSet.
func LoadVectorsPG(ctx context.Context, dsn, query string) (*VectorSet, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.LoadVectorsPG(dsn, query)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newVectorSet(raw), nil
}
