package tidegraph

import (
	"context"
	"errors"
	"fmt"
	"net"
	"strings"
	"sync"
	"time"
	"unsafe"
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

// BuildOptions configures streaming Top-K similarity graph construction (`BuildJaccard`, `BuildMinHash`, `BuildCosineKNN`).
type BuildOptions struct {
	TopK      uint32
	Threshold float32
	OutDir    string
	Engine    Engine
}

// CSVEdgeOptions configures explicit column names, companion `nodes.csv`, and out-of-core chunking
// for `ImportCSVWithOptions` and `ScanCSV`.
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

// ClusterConfig configures a remote `tidegraphd` peer-to-peer distributed worker cluster.
type ClusterConfig struct {
	Peers []string
	Name  string
}

var (
	ErrClosedHandle       = errors.New("tidegraph: handle is already closed")
	ErrInvalidConfig      = errors.New("tidegraph: invalid configuration")
	ErrCgoNotEnabledBuild = errors.New("tidegraph: local embedded mode requires building with `-tags tidegraph_cgo` and libtidegraph_ffi")
)

// Cluster manages remote `tidegraphd` TCP worker endpoints (`CGO_ENABLED=0` compatible).
type Cluster struct {
	mu     sync.RWMutex
	cfg    ClusterConfig
	peers  []string
	closed bool
}

// DialCluster validates and creates a peer-to-peer `tidegraphd` cluster handle without bandwidth throttling.
func DialCluster(cfg ClusterConfig) (*Cluster, error) {
	if len(cfg.Peers) == 0 {
		return nil, fmt.Errorf("%w: Peers must be non-empty", ErrInvalidConfig)
	}
	if strings.TrimSpace(cfg.Name) == "" {
		cfg.Name = "distributed"
	}
	normalized := make([]string, 0, len(cfg.Peers))
	for _, p := range cfg.Peers {
		addr, err := parseClusterEndpoint(p)
		if err != nil {
			return nil, err
		}
		normalized = append(normalized, addr)
	}
	return &Cluster{
		cfg:   cfg,
		peers: normalized,
	}, nil
}

func parseClusterEndpoint(clusterURL string) (string, error) {
	trimmed := strings.TrimSpace(clusterURL)
	if strings.Contains(trimmed, "://") {
		if strings.HasPrefix(trimmed, "tcp://") {
			hostPort := strings.TrimPrefix(trimmed, "tcp://")
			if _, _, err := net.SplitHostPort(hostPort); err != nil {
				return "", fmt.Errorf("%w: invalid host:port in %q: %v", ErrInvalidConfig, clusterURL, err)
			}
			return hostPort, nil
		}
		return "", fmt.Errorf("%w: unsupported cluster scheme in %q (expected host:port or tcp://host:port)", ErrInvalidConfig, clusterURL)
	}
	if _, _, err := net.SplitHostPort(trimmed); err != nil {
		return "", fmt.Errorf("%w: invalid host:port in %q: %v", ErrInvalidConfig, clusterURL, err)
	}
	return trimmed, nil
}

// PingPeers checks TCP reachability of all cluster peers respecting ctx cancellation.
func (c *Cluster) PingPeers(ctx context.Context, timeoutMs int64) error {
	c.mu.RLock()
	closed := c.closed
	peers := append([]string(nil), c.peers...)
	c.mu.RUnlock()

	if closed {
		return ErrClosedHandle
	}
	dialer := net.Dialer{
		Timeout: time.Duration(timeoutMs) * time.Millisecond,
	}
	for _, addr := range peers {
		conn, err := dialer.DialContext(ctx, "tcp", addr)
		if err != nil {
			return err
		}
		_ = conn.Close()
	}
	return nil
}

// ConfigSnapshot returns a copy of the normalized ClusterConfig.
func (c *Cluster) ConfigSnapshot() ClusterConfig {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.cfg
}

// Close marks the Cluster handle closed idempotently.
func (c *Cluster) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.closed = true
	return nil
}

// SetEngine sets the process-wide default execution backend (`EngineAuto`, `EngineCPU`, `EngineGPU`).
func SetEngine(engine Engine) error {
	return cgoSetEngine(engine)
}

// SetEngineName sets the process-wide default execution backend by registered plugin name
// (e.g. "cpu", "gpu", "cuda", "wgpu", "distributed", "graphscope").
func SetEngineName(name string) error {
	return cgoSetEngineName(name)
}

// CurrentEngineName returns the active engine name on the calling thread.
func CurrentEngineName() (string, error) {
	return cgoCurrentEngineName()
}

// ListBackendsJSON returns a JSON array describing all registered plugins, availability, and supported operators.
func ListBackendsJSON() (string, error) {
	return cgoListBackendsJSON()
}

// ConnectCluster registers a `tg-distributed` peer-to-peer worker cluster in the native BackendRegistry.
func ConnectCluster(peers []string, clusterName string) error {
	return cgoConnectCluster(peers, clusterName)
}

// ResetEngine clears any process-wide SetEngine override.
func ResetEngine() error {
	return cgoResetEngine()
}

// Version reports the version of the native TideGraph library this process is linked against.
//
// The remote-client build has no native library, so Version returns ErrCgoNotEnabledBuild there;
// the module's own release version is the git tag (`sdks/go/vX.Y.Z`), not this value.
func Version() (string, error) {
	return cgoVersion()
}

// ImportCSV imports an existing graph into memory from a CSV/TSV edge list.
func ImportCSV(ctx context.Context, csvPath string, hasHeader bool, delimiter byte, directed bool) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return cgoImportCSV(csvPath, hasHeader, delimiter, directed)
}

// ImportCSVWithOptions imports a CSV/TSV edge list into memory using explicit header column names
// (`SrcCol`, `DstCol`, `WeightCol`) and/or a separate vertex CSV (`NodesCSVPath`, `NodeCol`).
func ImportCSVWithOptions(ctx context.Context, csvPath string, opts CSVEdgeOptions) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return cgoImportCSVWithOptions(csvPath, opts)
}

// ScanCSV lazily mounts a large CSV/TSV edge list via external 2-pass bucket-sorting into chunked disk files,
// returning a `< 1 MB` DiskScanned Graph supporting out-of-core streaming and on-demand subgraphs.
func ScanCSV(ctx context.Context, csvPath string, opts CSVEdgeOptions) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return cgoScanCSV(csvPath, opts)
}

// ImportGraphAr imports an existing persisted graph into memory from an Apache GraphAr directory.
func ImportGraphAr(ctx context.Context, rootDir string) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return cgoImportGraphAr(rootDir)
}

// ScanGraphAr lazily mounts an Apache GraphAr directory (`< 1 MB` initial RAM) for out-of-core streaming.
func ScanGraphAr(ctx context.Context, rootDir string) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return cgoScanGraphAr(rootDir)
}

// EncodeFeaturesCSR encodes pre-tokenized integer CSR feature sets into a rarity-ordered FeatureSet.
func EncodeFeaturesCSR(ctx context.Context, numNodes int, indptr []int64, indices []uint32, weightedIdf bool) (*FeatureSet, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(indptr) != numNodes+1 {
		return nil, ErrInvalidConfig
	}
	return cgoEncodeFeaturesCSR(numNodes, indptr, indices, weightedIdf)
}

// LoadVectors loads and L2-normalizes a flat `numNodes x dim` embedding slice.
func LoadVectors(ctx context.Context, flatData []float32, dim int) (*VectorSet, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if dim <= 0 || len(flatData)%dim != 0 {
		return nil, ErrInvalidConfig
	}
	return cgoLoadVectors(flatData, dim)
}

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

// PageRank computes PageRank stationary scores on the graph.
func (g *Graph) PageRank(ctx context.Context, alpha float32, maxIters uint32, tolL1 float32, engine Engine) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	g.mu.RLock()
	defer g.mu.RUnlock()
	if g.closed {
		return nil, ErrClosedHandle
	}
	return cgoGraphPageRank(g.rawPtr, alpha, maxIters, tolL1, engine)
}

// WCC computes Weakly Connected Components labels on the graph.
func (g *Graph) WCC(ctx context.Context, engine Engine) ([]uint32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	g.mu.RLock()
	defer g.mu.RUnlock()
	if g.closed {
		return nil, ErrClosedHandle
	}
	return cgoGraphWCC(g.rawPtr, engine)
}

// Leiden runs multi-level Leiden community detection returning `(labels, modularity)`.
func (g *Graph) Leiden(ctx context.Context, resolution float32, engine Engine) ([]uint32, float64, error) {
	if err := ctx.Err(); err != nil {
		return nil, 0, err
	}
	g.mu.RLock()
	defer g.mu.RUnlock()
	if g.closed {
		return nil, 0, ErrClosedHandle
	}
	return cgoGraphLeiden(g.rawPtr, resolution, engine)
}

// Subgraph extracts the k-hop neighborhood subgraph around seeds.
func (g *Graph) Subgraph(ctx context.Context, seeds []uint32, hops int) (*Graph, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	g.mu.RLock()
	defer g.mu.RUnlock()
	if g.closed {
		return nil, ErrClosedHandle
	}
	return cgoGraphSubgraph(g.rawPtr, seeds, hops)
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

// FeatureSet wraps a native rarity-ordered bipartite node-feature set handle.
type FeatureSet struct {
	mu       sync.RWMutex
	rawPtr   unsafe.Pointer
	release  func()
	closed   bool
	Nodes    int
	Features int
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
	return cgoBuildJaccard(f.rawPtr, opts)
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
	return cgoBuildMinHash(f.rawPtr, opts)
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
	return cgoBuildCosineKNN(v.rawPtr, opts)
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
