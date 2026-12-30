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
	StatusCancelled          Status = 6
	StatusBudgetExceeded     Status = 7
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
	case StatusCancelled:
		return "cancelled"
	case StatusBudgetExceeded:
		return "budget_exceeded"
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
	TopK              uint32
	Threshold         float32
	TileNodes         uint32
	Neighbors         string // "directed" (default), "union", or "mutual"
	WorkDir           string
	ReturnDiskScanned bool
	OutDir            string
	Engine            Engine
}

func (o BuildOptions) toFFI() ffi.BuildOpts {
	return ffi.BuildOpts{
		TileNodes: o.TileNodes, Neighbors: o.Neighbors, WorkDir: o.WorkDir, ReturnDiskScanned: o.ReturnDiskScanned,
		TopK:      o.TopK,
		Threshold: o.Threshold,
		OutDir:    o.OutDir,
		Engine:    int(o.Engine),
	}
}

// CSVEdgeOptions configures explicit column names, companion `nodes.csv`, and out-of-core chunking
// for [ImportCSVWithOptions] and [PreflightCSV].
type CSVEdgeOptions struct {
	// Mode accepts "auto" (default), "full" or "lazy".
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

func (o CSVEdgeOptions) toFFI() ffi.CSVEdgeOpts {
	return ffi.CSVEdgeOpts{
		Mode: o.Mode, TimestampCol: o.TimestampCol,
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

// FeatureLoadOptions configures CSV or Parquet input. Mode defaults to auto.
// Set HasHeader and WeightedIDF explicitly for CSV with headers and IDF.
type FeatureLoadOptions = ffi.FeatureLoadOpts

// PGEdgeOptions configures one read-only PostgreSQL snapshot.
// Mode defaults to auto. A nil byte limit uses the runtime budget.
type PGEdgeOptions = ffi.PGEdgeOpts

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

// ArrowEdgeOptions maps local Arrow C Data options to the Rust planner.
// A nil RetainExtraProperties preserves additional columns.
type ArrowEdgeOptions = ffi.ArrowEdgeOpts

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
type Edge = ffi.EdgeItem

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
// Method is required ("mple" or "mcmc_mle"). Zero NegSampleRatio uses all dyads.
// Terms may be shorthand strings (e.g. `"edges"`, `"mutual"`, `"gwesp:0.5"`, `"nodematch"`)
// or structured maps (e.g. `map[string]any{"term": "nodematch", "values": []uint32{...}}`).
type ERGMFitOptions struct {
	Terms          []any   `json:"terms"`
	Method         string  `json:"method"`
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

// ERGMObservation identifies the graph-space watermark and the population
// before any optional induced-subgraph selection. Present on Flight replies.
type ERGMObservation struct {
	ObservationID string `json:"observation_id"`
	AppliedSeq    int64  `json:"applied_seq"`
	GraphNumNodes int    `json:"graph_num_nodes"`
	Masked        bool   `json:"masked"`
}

// ERGMFitResult holds the statistical output of local or remote ERGM parameter estimation.
type ERGMFitResult struct {
	Observation       *ERGMObservation   `json:"observation,omitempty"`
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
	// ExpectedObservation pins the graph, mask and ordered terms for remote GOF.
	ExpectedObservation string    `json:"-"`
	Terms               []any     `json:"terms"`
	Theta               []float64 `json:"theta"`
	NSim                int       `json:"nsim,omitempty"`
	BurnIn              int       `json:"burn_in,omitempty"`
	Interval            int       `json:"interval,omitempty"`
	MCMCChains          int       `json:"mcmc_chains,omitempty"`
	MaxDegreeBin        int       `json:"max_degree_bin,omitempty"`
	MaxESPBin           int       `json:"max_esp_bin,omitempty"`
	MaxDistanceBin      int       `json:"max_distance_bin,omitempty"`
	IncludeDistance     *bool     `json:"include_distance,omitempty"`
	DistancePivots      int       `json:"distance_pivots,omitempty"`
	StartFromObserved   bool      `json:"start_from_observed,omitempty"`
	Seed                uint64    `json:"seed,omitempty"`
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
	Observation       *ERGMObservation `json:"observation,omitempty"`
	NSim              int              `json:"nsim"`
	BurnIn            int              `json:"burn_in"`
	Interval          int              `json:"interval"`
	NumNodes          int              `json:"num_nodes"`
	NumEdges          int              `json:"num_edges"`
	IsDirected        bool             `json:"is_directed"`
	IsApproximate     bool             `json:"is_approximate"`
	PrecisionNote     string           `json:"precision_note"`
	MaxModelAbsTRatio float64          `json:"max_model_abs_t_ratio"`
	MinPValue         float64          `json:"min_p_value"`
	PassRate05        float64          `json:"pass_rate_05"`
	Bins              []ERGMGofBin     `json:"bins"`
}

func edgesToFFI(edges []Edge) []ffi.EdgeItem { return edges }

func edgesFromFFI(items []ffi.EdgeItem) []Edge { return items }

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

// ImportCSVWithOptions imports a CSV/TSV edge list using explicit header column names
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

// PreflightTarget specifies mst (with optional Algorithm), bfs_batches,
// wcc_batches or pagerank_batches. At most one target can be requested.
type PreflightTarget = ffi.PreflightTarget

// PreflightCSV returns the Rust import report as JSON without creating a cache.
func PreflightCSV(ctx context.Context, csvPath string, opts CSVEdgeOptions, targets ...PreflightTarget) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	value, err := ffi.PreflightCSV(csvPath, opts.toFFI(), targets...)
	if err != nil {
		return "", wrapErr(err)
	}
	return value, nil
}

// CatalogOptions selects auto (default), full or lazy. ChunkNodes applies to IPC.
type CatalogOptions = ffi.CatalogOptions

// PreflightCatalogJSON inspects the GraphAr manifest or IPC index without reading adjacency.
func PreflightCatalogJSON(ctx context.Context, path, format string, opts CatalogOptions, targets ...PreflightTarget) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	report, err := ffi.PreflightCatalogJSON(path, format, opts, targets...)
	if err != nil {
		return "", wrapErr(err)
	}
	return report, nil
}

// ImportGraphAr opens a GraphAr directory. Keep mounted files immutable.
func ImportGraphAr(ctx context.Context, rootDir string, opts CatalogOptions) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.ImportGraphAr(rootDir, opts)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// ImportIPC opens an Arrow IPC graph by file prefix. Keep mounted files immutable.
func ImportIPC(ctx context.Context, prefix string, opts CatalogOptions) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.ImportIPC(prefix, opts)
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

// ImportPG imports a graph from PostgreSQL via `COPY (<query>) TO STDOUT (FORMAT BINARY)`.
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

// ImportPGWithOptions imports a graph from PostgreSQL with explicit PGEdgeOptions.
func ImportPGWithOptions(ctx context.Context, dsn, query string, opts PGEdgeOptions) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.ImportPGWithOptions(dsn, query, opts)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// PreflightPG returns a JSON budget report. Only a positive timeout enables EXPLAIN.
func PreflightPG(ctx context.Context, dsn, query string, opts PGEdgeOptions, explainTimeoutMs uint32, targets ...PreflightTarget) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	raw, err := ffi.PreflightPG(dsn, query, opts, explainTimeoutMs, targets...)
	if err != nil {
		return "", wrapErr(err)
	}
	return raw, nil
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

// PreflightArrowJSON consumes one exported array. Export another for import.
func PreflightArrowJSON(ctx context.Context, batchArray, batchSchema unsafe.Pointer, opts ArrowEdgeOptions, targets ...PreflightTarget) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	report, err := ffi.PreflightArrowJSON(batchArray, batchSchema, opts, targets...)
	if err != nil {
		return "", wrapErr(err)
	}
	return report, nil
}

// ImportArrowBatch moves the Arrow array and borrows its schema. Check release
// after a failure. The array and its buffers must be valid native C Data.
func ImportArrowBatch(ctx context.Context, batchArray, batchSchema unsafe.Pointer, opts ArrowEdgeOptions) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.ImportArrowBatch(batchArray, batchSchema, opts)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newGraph(raw), nil
}

// ImportArrowStream transfers an exported ArrowArrayStream in native memory.
// The call is synchronous. Only release a stream whose release callback
// remains set after return. The producer must obey cgo pointer rules.
func ImportArrowStream(ctx context.Context, stream unsafe.Pointer, opts ArrowEdgeOptions) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.ImportArrowStream(stream, opts)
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

// LoadFeaturesCSV loads a sparse feature CSV using the selected mode.
func LoadFeaturesCSV(ctx context.Context, csvPath string, opts FeatureLoadOptions) (*FeatureSet, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.LoadFeaturesCSV(csvPath, opts)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newFeatureSet(raw), nil
}

// LoadFeaturesParquet loads a sparse feature set from a Parquet file.
func LoadFeaturesParquet(ctx context.Context, parquetPath string, opts FeatureLoadOptions) (*FeatureSet, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.LoadFeaturesParquet(parquetPath, opts)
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
