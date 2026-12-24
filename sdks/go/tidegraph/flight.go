package tidegraph

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"strconv"
	"strings"
	"sync"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/flight"
	"github.com/apache/arrow-go/v18/arrow/ipc"
	"github.com/apache/arrow-go/v18/arrow/memory"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/metadata"
)

// FlightConfig configures a pure-Go (`CGO_ENABLED=0` compatible) Apache Arrow Flight gRPC connection
// to `tidegraphd --flight-listen <host:port>`.
type FlightConfig struct {
	// Addr is the `host:port` of `tidegraphd --flight-listen` (e.g. "127.0.0.1:8815").
	Addr string
	// Token is an optional shared authentication token sent via `Authorization: Bearer <token>`.
	Token string
	// MaxMsgBytes sets the maximum gRPC inbound/outbound frame size (defaults to 256 MiB).
	MaxMsgBytes int
	// DialOpts overrides or extends gRPC dial options (defaults to insecure transport when omitted).
	DialOpts []grpc.DialOption
}

// FlightPingStatus reports capabilities and hosted graphs returned by `DoAction("ping")`.
type FlightPingStatus struct {
	Status       string   `json:"status"`
	Version      string   `json:"version"`
	Engine       string   `json:"engine"`
	Graphs       []string `json:"graphs"`
	HasPostgres  bool     `json:"has_postgres"`
	HasRedb      bool     `json:"has_redb"`
	HasMetaStore bool     `json:"has_meta_store"`
}

// HostedGraphInfo describes a named Graph hosted inside `tidegraphd`.
type HostedGraphInfo struct {
	Name              string `json:"name"`
	NumNodes          int    `json:"num_nodes"`
	NumEdges          int    `json:"num_edges"`
	Directed          bool   `json:"directed"`
	DiskScanned       bool   `json:"disk_scanned"`
	PendingDeltaEdges int    `json:"pending_delta_edges"`
}

// FlightLoadRequest instructs `tidegraphd` to import or lazy-scan a named graph (`DoAction("load_graph")`).
type FlightLoadRequest struct {
	Name            string `json:"name"`
	Format          string `json:"format"` // "csv", "scan_csv", "graphar", "scan_graphar", "ipc", "scan_ipc", "pg", "scan_pg", "edges"
	Path            string `json:"path,omitempty"`
	DSN             string `json:"dsn,omitempty"`
	Query           string `json:"query,omitempty"`
	Directed        bool   `json:"directed"`
	HasHeader       bool   `json:"has_header"`
	SrcCol          string `json:"src_col,omitempty"`
	DstCol          string `json:"dst_col,omitempty"`
	WeightCol       string `json:"weight_col,omitempty"`
	CacheDir        string `json:"cache_dir,omitempty"`
	ChunkNodes      int    `json:"chunk_nodes,omitempty"`
	NumNodesHint    int    `json:"num_nodes_hint,omitempty"`
	DirectNodeIDs   bool   `json:"direct_node_ids,omitempty"`
	Edges           []Edge `json:"-"`
	ReplayMetaDelta bool   `json:"replay_meta_delta,omitempty"`
}

// FlightDeltaRequest applies incremental `DeltaOverlay` mutations and optional Arrow IPC compaction
// (`DoAction("mutate_delta")`).
type FlightDeltaRequest struct {
	Name         string
	AddEdges     []Edge
	RemoveEdges  [][2]uint32
	SeqID        *int64
	Compact      bool
	CompactToIPC string
}

// FlightPageRankOptions configures remote `PageRank` or `PPR` over Arrow Flight (`DoGet`).
type FlightPageRankOptions struct {
	Alpha       float32
	MaxIters    uint32
	TolL1       float32
	Engine      string
	TopK        int
	OnlyNonzero bool
	// RoaringMask restricts traversal strictly to vertices inside standard portable 32-bit
	// RoaringBitmap bytes (from [EncodeRoaring] or PostgreSQL `pg_roaringbitmap`).
	RoaringMask []byte
	// MinRequiredSeq enforces Read-Your-Writes consistency on mounted spaces (`applied_seq >= MinRequiredSeq`).
	MinRequiredSeq int64
}

// NodeScore pairs a 0-based `NodeID` with its computed centrality / PPR `Score`.
type NodeScore struct {
	NodeID uint32
	Score  float32
}

// FlightHITSNode holds Kleinberg `HITS` Hub and Authority centrality scores for `NodeID`.
type FlightHITSNode struct {
	NodeID    uint32
	Hub       float32
	Authority float32
}

// FlightPropagateNode holds converged single- or multi-channel `propagate` state for `NodeID`.
type FlightPropagateNode struct {
	NodeID   uint32
	Channels []float32
}

// FlightPropagateResult holds converged `propagate` states and superstep metadata streamed via Arrow Flight.
type FlightPropagateResult struct {
	Channels   int
	Iterations uint32
	ResidualL1 float32
	Nodes      []FlightPropagateNode
}

// FlightSubgraph holds an extracted local subgraph streamed back as an Arrow edge table.
type FlightSubgraph struct {
	NumNodes int
	Directed bool
	Edges    []Edge
}

// FlightClient communicates with `tidegraphd --listen` using both strongly-typed
// `tidegraph.v1.TideGraphService` Protobuf gRPC and official Apache Arrow Flight (`FlightService`)
// over a single shared HTTP/2 `*grpc.ClientConn` (`100% CGO_ENABLED=0` compatible).
type FlightClient struct {
	mu     sync.RWMutex
	addr   string
	conn   *grpc.ClientConn
	client flight.Client
	token  string
	closed bool
}

func normalizeDialAddr(raw string) string {
	trimmed := strings.TrimSpace(raw)
	for _, prefix := range []string{"http://", "https://", "grpc://", "flight://", "tcp://"} {
		if strings.HasPrefix(trimmed, prefix) {
			return strings.TrimPrefix(trimmed, prefix)
		}
	}
	return trimmed
}

// DialFlight opens a unified gRPC + Apache Arrow Flight client connection to `tidegraphd`.
func DialFlight(cfg FlightConfig) (*FlightClient, error) {
	addr := normalizeDialAddr(cfg.Addr)
	if addr == "" {
		return nil, fmt.Errorf("%w: FlightConfig.Addr must not be empty", ErrInvalidConfig)
	}
	maxBytes := cfg.MaxMsgBytes
	if maxBytes <= 0 {
		maxBytes = 256 * 1024 * 1024
	}
	opts := make([]grpc.DialOption, 0, len(cfg.DialOpts)+2)
	if len(cfg.DialOpts) == 0 {
		opts = append(opts, grpc.WithTransportCredentials(insecure.NewCredentials()))
	} else {
		opts = append(opts, cfg.DialOpts...)
	}
	opts = append(opts, grpc.WithDefaultCallOptions(
		grpc.MaxCallRecvMsgSize(maxBytes),
		grpc.MaxCallSendMsgSize(maxBytes),
	))

	conn, err := grpc.NewClient(addr, opts...)
	if err != nil {
		return nil, err
	}
	cl := flight.NewClientFromConn(conn, nil)
	return &FlightClient{
		addr:   addr,
		conn:   conn,
		client: cl,
		token:  strings.TrimSpace(cfg.Token),
	}, nil
}

func (fc *FlightClient) grpcConnCtx(ctx context.Context) (*grpc.ClientConn, context.Context, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	fc.mu.RLock()
	defer fc.mu.RUnlock()
	if fc.closed {
		return nil, nil, ErrClosedHandle
	}
	if fc.token != "" {
		ctx = metadata.AppendToOutgoingContext(ctx, "authorization", "Bearer "+fc.token)
	}
	return fc.conn, ctx, nil
}

func (fc *FlightClient) authCtx(ctx context.Context) (flight.Client, context.Context, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	fc.mu.RLock()
	defer fc.mu.RUnlock()
	if fc.closed {
		return nil, nil, ErrClosedHandle
	}
	if fc.token != "" {
		ctx = metadata.AppendToOutgoingContext(ctx, "authorization", "Bearer "+fc.token)
	}
	return fc.client, ctx, nil
}

func (fc *FlightClient) doActionJSON(ctx context.Context, actionType string, reqBody any, out any) error {
	cl, rpcCtx, err := fc.authCtx(ctx)
	if err != nil {
		return err
	}
	var payload []byte
	if reqBody != nil {
		payload, err = json.Marshal(reqBody)
		if err != nil {
			return err
		}
	}
	stream, err := cl.DoAction(rpcCtx, &flight.Action{
		Type: actionType,
		Body: payload,
	})
	if err != nil {
		return err
	}
	res, err := stream.Recv()
	if err != nil {
		return err
	}
	// Drain trailing EOF cleanly so the HTTP/2 stream returns to the pool immediately.
	_, _ = stream.Recv()
	if out != nil {
		if err := json.Unmarshal(res.GetBody(), out); err != nil {
			return err
		}
	}
	return nil
}

// Ping queries `tidegraphd` status, version, active engine, capabilities, and hosted graph names.
func (fc *FlightClient) Ping(ctx context.Context) (FlightPingStatus, error) {
	var out FlightPingStatus
	err := fc.doActionJSON(ctx, "ping", nil, &out)
	return out, err
}

// ListGraphs lists all named graphs currently hosted in `tidegraphd`.
func (fc *FlightClient) ListGraphs(ctx context.Context) ([]HostedGraphInfo, error) {
	var out []HostedGraphInfo
	err := fc.doActionJSON(ctx, "list_graphs", nil, &out)
	return out, err
}

// LoadGraph loads or lazy-scans a graph inside `tidegraphd` from CSV, GraphAr, Arrow IPC, PostgreSQL, or inline edges.
func (fc *FlightClient) LoadGraph(ctx context.Context, req FlightLoadRequest) (HostedGraphInfo, error) {
	type wireLoad struct {
		FlightLoadRequest
		WireEdges [][3]any `json:"edges,omitempty"`
	}
	w := wireLoad{FlightLoadRequest: req}
	if len(req.Edges) > 0 {
		w.WireEdges = make([][3]any, len(req.Edges))
		for i, e := range req.Edges {
			w.WireEdges[i] = [3]any{e.Src, e.Dst, e.Weight}
		}
	}
	var out HostedGraphInfo
	err := fc.doActionJSON(ctx, "load_graph", w, &out)
	return out, err
}

// MutateDelta inserts or removes edges in `O(1)` per edge via `DeltaOverlay` on a hosted graph,
// optionally streaming a linear-merged snapshot to Arrow IPC (`CompactToIPC`).
func (fc *FlightClient) MutateDelta(ctx context.Context, req FlightDeltaRequest) (HostedGraphInfo, error) {
	addWire := make([][3]any, len(req.AddEdges))
	for i, e := range req.AddEdges {
		addWire[i] = [3]any{e.Src, e.Dst, e.Weight}
	}
	removeWire := req.RemoveEdges
	if removeWire == nil {
		removeWire = [][2]uint32{}
	}
	body := map[string]any{
		"name":         req.Name,
		"add_edges":    addWire,
		"remove_edges": removeWire,
		"compact":      req.Compact,
	}
	if req.SeqID != nil {
		body["seq_id"] = *req.SeqID
	}
	if req.CompactToIPC != "" {
		body["compact_to_ipc"] = req.CompactToIPC
	}
	var out HostedGraphInfo
	err := fc.doActionJSON(ctx, "mutate_delta", body, &out)
	return out, err
}

// DropGraph unloads a named graph from `tidegraphd`.
func (fc *FlightClient) DropGraph(ctx context.Context, graphName string) (bool, error) {
	var out struct {
		Dropped bool `json:"dropped"`
	}
	err := fc.doActionJSON(ctx, "drop_graph", map[string]string{"name": graphName}, &out)
	return out.Dropped, err
}

// InternNodes interns external string/UUID vertex keys into dense `uint32` IDs when `tidegraphd`
// was started with `--meta-db <redb_path>`.
func (fc *FlightClient) InternNodes(ctx context.Context, keys []string) ([]uint32, error) {
	if keys == nil {
		keys = []string{}
	}
	var out struct {
		IDs []uint32 `json:"ids"`
	}
	err := fc.doActionJSON(ctx, "intern_nodes", map[string]any{"keys": keys}, &out)
	return out.IDs, err
}

// PutArrowRecords streams pre-built Apache Arrow `RecordBatch`es to `tidegraphd` via `DoPut`
// to create, replace, or incrementally append (`appendDelta == true`) edges on `graphName`.
func (fc *FlightClient) PutArrowRecords(
	ctx context.Context,
	graphName string,
	directed bool,
	appendDelta bool,
	schema *arrow.Schema,
	records []arrow.Record,
) (HostedGraphInfo, error) {
	if strings.TrimSpace(graphName) == "" || schema == nil {
		return HostedGraphInfo{}, ErrInvalidConfig
	}
	cl, rpcCtx, err := fc.authCtx(ctx)
	if err != nil {
		return HostedGraphInfo{}, err
	}
	putStream, err := cl.DoPut(rpcCtx)
	if err != nil {
		return HostedGraphInfo{}, err
	}

	cmdBytes, err := json.Marshal(map[string]any{
		"name":     graphName,
		"directed": directed,
		"append":   appendDelta,
	})
	if err != nil {
		return HostedGraphInfo{}, err
	}

	writer := flight.NewRecordWriter(putStream, ipc.WithSchema(schema))
	writer.SetFlightDescriptor(&flight.FlightDescriptor{
		Type: flight.DescriptorCMD,
		Cmd:  cmdBytes,
	})
	for _, rec := range records {
		if err := writer.Write(rec); err != nil {
			_ = writer.Close()
			return HostedGraphInfo{}, err
		}
	}
	if err := writer.Close(); err != nil {
		return HostedGraphInfo{}, err
	}
	if err := putStream.CloseSend(); err != nil {
		return HostedGraphInfo{}, err
	}

	putRes, err := putStream.Recv()
	if err != nil && err != io.EOF {
		return HostedGraphInfo{}, err
	}
	_, _ = putStream.Recv()

	var info HostedGraphInfo
	if putRes != nil && len(putRes.GetAppMetadata()) > 0 {
		if err := json.Unmarshal(putRes.GetAppMetadata(), &info); err != nil {
			return HostedGraphInfo{}, err
		}
	}
	return info, nil
}

// PutEdges builds an Apache Arrow `RecordBatch` (`src: uint32, dst: uint32, weight: float32`)
// and streams it to `tidegraphd` over `DoPut`.
func (fc *FlightClient) PutEdges(
	ctx context.Context,
	graphName string,
	edges []Edge,
	directed bool,
	appendDelta bool,
) (HostedGraphInfo, error) {
	mem := memory.DefaultAllocator
	schema := arrow.NewSchema([]arrow.Field{
		{Name: "src", Type: arrow.PrimitiveTypes.Uint32, Nullable: false},
		{Name: "dst", Type: arrow.PrimitiveTypes.Uint32, Nullable: false},
		{Name: "weight", Type: arrow.PrimitiveTypes.Float32, Nullable: false},
	}, nil)

	srcB := array.NewUint32Builder(mem)
	defer srcB.Release()
	dstB := array.NewUint32Builder(mem)
	defer dstB.Release()
	wtB := array.NewFloat32Builder(mem)
	defer wtB.Release()

	srcB.Reserve(len(edges))
	dstB.Reserve(len(edges))
	wtB.Reserve(len(edges))
	for _, e := range edges {
		srcB.Append(e.Src)
		dstB.Append(e.Dst)
		wtB.Append(e.Weight)
	}

	srcArr := srcB.NewArray()
	defer srcArr.Release()
	dstArr := dstB.NewArray()
	defer dstArr.Release()
	wtArr := wtB.NewArray()
	defer wtArr.Release()

	rec := array.NewRecord(schema, []arrow.Array{srcArr, dstArr, wtArr}, int64(len(edges)))
	defer rec.Release()

	return fc.PutArrowRecords(ctx, graphName, directed, appendDelta, schema, []arrow.Record{rec})
}

// QueryRecordReader executes an arbitrary JSON query ticket via `DoGet` and returns a streaming
// Apache Arrow `*flight.Reader` (caller must call `reader.Release()` when done).
func (fc *FlightClient) QueryRecordReader(ctx context.Context, ticketJSON []byte) (*flight.Reader, error) {
	cl, rpcCtx, err := fc.authCtx(ctx)
	if err != nil {
		return nil, err
	}
	stream, err := cl.DoGet(rpcCtx, &flight.Ticket{Ticket: ticketJSON})
	if err != nil {
		return nil, err
	}
	return flight.NewRecordReader(stream)
}

func (fc *FlightClient) queryScores(
	ctx context.Context,
	op string,
	graphName string,
	seeds []uint32,
	opts FlightPageRankOptions,
) ([]NodeScore, error) {
	alpha := opts.Alpha
	if alpha == 0 {
		alpha = 0.85
	}
	maxIters := opts.MaxIters
	if maxIters == 0 {
		maxIters = 50
	}
	tol := opts.TolL1
	if tol == 0 {
		tol = 1e-6
	}
	ticket := map[string]any{
		"graph":        graphName,
		"op":           op,
		"alpha":        alpha,
		"max_iters":    maxIters,
		"tol_l1":       tol,
		"only_nonzero": opts.OnlyNonzero,
	}
	if len(seeds) > 0 {
		ticket["seeds"] = seeds
	}
	if opts.Engine != "" {
		ticket["engine"] = opts.Engine
	}
	if opts.TopK > 0 {
		ticket["top_k"] = opts.TopK
	}
	if len(opts.RoaringMask) > 0 {
		ticket["roaring_mask_hex"] = hex.EncodeToString(opts.RoaringMask)
	}
	if opts.MinRequiredSeq > 0 {
		ticket["min_required_seq"] = opts.MinRequiredSeq
	}
	rawTicket, err := json.Marshal(ticket)
	if err != nil {
		return nil, err
	}

	rdr, err := fc.QueryRecordReader(ctx, rawTicket)
	if err != nil {
		return nil, err
	}
	defer rdr.Release()

	var out []NodeScore
	for rdr.Next() {
		rec := rdr.Record()
		idsCol, ok1 := rec.Column(0).(*array.Uint32)
		scCol, ok2 := rec.Column(1).(*array.Float32)
		if !ok1 || !ok2 {
			return nil, fmt.Errorf("tidegraph flight: unexpected Arrow score schema %s", rec.Schema())
		}
		n := int(rec.NumRows())
		for i := 0; i < n; i++ {
			out = append(out, NodeScore{
				NodeID: idsCol.Value(i),
				Score:  scCol.Value(i),
			})
		}
	}
	if err := rdr.Err(); err != nil {
		return nil, err
	}
	return out, nil
}

// PageRank executes remote PageRank (optionally masked by `opts.RoaringMask`) and streams back Arrow scores.
func (fc *FlightClient) PageRank(ctx context.Context, graphName string, opts FlightPageRankOptions) ([]NodeScore, error) {
	return fc.queryScores(ctx, "pagerank", graphName, nil, opts)
}

// PPR executes remote Personalized PageRank from `seeds` (optionally masked by `opts.RoaringMask`)
// and streams back Arrow scores.
func (fc *FlightClient) PPR(ctx context.Context, graphName string, seeds []uint32, opts FlightPageRankOptions) ([]NodeScore, error) {
	return fc.queryScores(ctx, "ppr", graphName, seeds, opts)
}

func (fc *FlightClient) queryU32Column(ctx context.Context, ticket map[string]any) ([]uint32, arrow.Metadata, error) {
	rawTicket, err := json.Marshal(ticket)
	if err != nil {
		return nil, arrow.Metadata{}, err
	}
	rdr, err := fc.QueryRecordReader(ctx, rawTicket)
	if err != nil {
		return nil, arrow.Metadata{}, err
	}
	defer rdr.Release()

	meta := rdr.Schema().Metadata()
	var out []uint32
	for rdr.Next() {
		rec := rdr.Record()
		valCol, ok := rec.Column(1).(*array.Uint32)
		if !ok {
			return nil, meta, fmt.Errorf("tidegraph flight: unexpected Arrow uint32 schema %s", rec.Schema())
		}
		out = append(out, valCol.Uint32Values()...)
	}
	if err := rdr.Err(); err != nil {
		return nil, meta, err
	}
	return out, meta, nil
}

// BFS executes remote Breadth-First Search from `source` (optionally masked by `roaringMask`).
func (fc *FlightClient) BFS(ctx context.Context, graphName string, source uint32, roaringMask []byte, engine string) ([]uint32, error) {
	t := map[string]any{
		"graph":  graphName,
		"op":     "bfs",
		"source": source,
	}
	if engine != "" {
		t["engine"] = engine
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	vals, _, err := fc.queryU32Column(ctx, t)
	return vals, err
}

// Leiden executes remote Leiden community detection (optionally masked by `roaringMask`),
// returning `(labels, modularity)`.
func (fc *FlightClient) Leiden(ctx context.Context, graphName string, resolution float32, roaringMask []byte, engine string) ([]uint32, float64, error) {
	if resolution <= 0 {
		resolution = 1.0
	}
	t := map[string]any{
		"graph":      graphName,
		"op":         "leiden",
		"resolution": resolution,
	}
	if engine != "" {
		t["engine"] = engine
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	labels, meta, err := fc.queryU32Column(ctx, t)
	if err != nil {
		return nil, 0, err
	}
	var mod float64
	if idx := meta.FindKey("modularity"); idx >= 0 {
		mod, _ = strconv.ParseFloat(meta.Values()[idx], 64)
	}
	return labels, mod, nil
}

// WCC executes remote Weakly Connected Components over Arrow Flight (optionally masked by `roaringMask`).
func (fc *FlightClient) WCC(ctx context.Context, graphName string, engine string) ([]uint32, error) {
	t := map[string]any{
		"graph": graphName,
		"op":    "wcc",
	}
	if engine != "" {
		t["engine"] = engine
	}
	vals, _, err := fc.queryU32Column(ctx, t)
	return vals, err
}

// SSSP executes remote Single-Source Shortest Paths (`Delta-Stepping` / `Dijkstra`) from `source`
// (optionally restricted to `roaringMask`), returning `0..N` distances (`+Inf` for unreachable or masked-out vertices).
func (fc *FlightClient) SSSP(ctx context.Context, graphName string, source uint32, delta float32, roaringMask []byte, engine string) ([]float32, error) {
	t := map[string]any{
		"graph":  graphName,
		"op":     "sssp",
		"source": source,
	}
	if delta > 0 {
		t["delta"] = delta
	}
	if engine != "" {
		t["engine"] = engine
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	rawTicket, err := json.Marshal(t)
	if err != nil {
		return nil, err
	}
	rdr, err := fc.QueryRecordReader(ctx, rawTicket)
	if err != nil {
		return nil, err
	}
	defer rdr.Release()

	var out []float32
	for rdr.Next() {
		rec := rdr.Record()
		valCol, ok := rec.Column(1).(*array.Float32)
		if !ok {
			return nil, fmt.Errorf("tidegraph flight: unexpected Arrow float32 schema %s", rec.Schema())
		}
		out = append(out, valCol.Float32Values()...)
	}
	if err := rdr.Err(); err != nil {
		return nil, err
	}
	return out, nil
}

// KCore executes remote K-Core decomposition (`op="kcore"`, optionally restricted to `roaringMask`),
// returning `(coreness, maxCore)` (`math.MaxUint32` for masked-out vertices).
func (fc *FlightClient) KCore(ctx context.Context, graphName string, roaringMask []byte, engine string) ([]uint32, uint32, error) {
	t := map[string]any{
		"graph": graphName,
		"op":    "kcore",
	}
	if engine != "" {
		t["engine"] = engine
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	cores, meta, err := fc.queryU32Column(ctx, t)
	if err != nil {
		return nil, 0, err
	}
	var maxCore uint32
	if idx := meta.FindKey("max_core"); idx >= 0 {
		if v, pErr := strconv.ParseUint(meta.Values()[idx], 10, 32); pErr == nil {
			maxCore = uint32(v)
		}
	}
	return cores, maxCore, nil
}

// SCC executes remote Strongly Connected Components (`op="scc"`, optionally restricted to `roaringMask`),
// returning `(componentLabels, numComponents)` (`math.MaxUint32` for masked-out vertices).
func (fc *FlightClient) SCC(ctx context.Context, graphName string, roaringMask []byte, engine string) ([]uint32, int, error) {
	t := map[string]any{
		"graph": graphName,
		"op":    "scc",
	}
	if engine != "" {
		t["engine"] = engine
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	labels, meta, err := fc.queryU32Column(ctx, t)
	if err != nil {
		return nil, 0, err
	}
	var numComp int
	if idx := meta.FindKey("num_components"); idx >= 0 {
		numComp, _ = strconv.Atoi(meta.Values()[idx])
	}
	return labels, numComp, nil
}

// Betweenness executes remote exact (`kSamples == 0`) or K-pivot sampled (`kSamples > 0`) Brandes
// Betweenness Centrality (`op="betweenness"`, optionally restricted to `roaringMask`).
func (fc *FlightClient) Betweenness(ctx context.Context, graphName string, kSamples int, normalized bool, roaringMask []byte, engine string) ([]NodeScore, error) {
	t := map[string]any{
		"graph":      graphName,
		"op":         "betweenness",
		"k_samples":  kSamples,
		"normalized": normalized,
	}
	if engine != "" {
		t["engine"] = engine
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	rawTicket, err := json.Marshal(t)
	if err != nil {
		return nil, err
	}
	rdr, err := fc.QueryRecordReader(ctx, rawTicket)
	if err != nil {
		return nil, err
	}
	defer rdr.Release()

	var out []NodeScore
	for rdr.Next() {
		rec := rdr.Record()
		idsCol, ok1 := rec.Column(0).(*array.Uint32)
		scCol, ok2 := rec.Column(1).(*array.Float32)
		if !ok1 || !ok2 {
			return nil, fmt.Errorf("tidegraph flight: unexpected betweenness schema %s", rec.Schema())
		}
		n := int(rec.NumRows())
		for i := 0; i < n; i++ {
			out = append(out, NodeScore{
				NodeID: idsCol.Value(i),
				Score:  scCol.Value(i),
			})
		}
	}
	if err := rdr.Err(); err != nil {
		return nil, err
	}
	return out, nil
}

// HITS executes remote Kleinberg Hub & Authority centrality (`op="hits"`, optionally restricted to `roaringMask`).
func (fc *FlightClient) HITS(ctx context.Context, graphName string, maxIters uint32, tol float32, roaringMask []byte, engine string) ([]FlightHITSNode, error) {
	if maxIters == 0 {
		maxIters = 50
	}
	if tol <= 0 {
		tol = 1e-6
	}
	t := map[string]any{
		"graph":     graphName,
		"op":        "hits",
		"max_iters": maxIters,
		"tol":       tol,
	}
	if engine != "" {
		t["engine"] = engine
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	rawTicket, err := json.Marshal(t)
	if err != nil {
		return nil, err
	}
	rdr, err := fc.QueryRecordReader(ctx, rawTicket)
	if err != nil {
		return nil, err
	}
	defer rdr.Release()

	var out []FlightHITSNode
	for rdr.Next() {
		rec := rdr.Record()
		if rec.NumCols() < 3 {
			return nil, fmt.Errorf("tidegraph flight: unexpected HITS column count %d", rec.NumCols())
		}
		idsCol, ok1 := rec.Column(0).(*array.Uint32)
		hubCol, ok2 := rec.Column(1).(*array.Float32)
		authCol, ok3 := rec.Column(2).(*array.Float32)
		if !ok1 || !ok2 || !ok3 {
			return nil, fmt.Errorf("tidegraph flight: unexpected HITS schema %s", rec.Schema())
		}
		n := int(rec.NumRows())
		for i := 0; i < n; i++ {
			out = append(out, FlightHITSNode{
				NodeID:    idsCol.Value(i),
				Hub:       hubCol.Value(i),
				Authority: authCol.Value(i),
			})
		}
	}
	if err := rdr.Err(); err != nil {
		return nil, err
	}
	return out, nil
}

// Propagate executes declarative generalized semiring / synchronous message passing (`op="propagate"`,
// optionally restricted to `roaringMask`) and decodes single- or multi-channel `ch_0..ch_{C-1}` outputs.
func (fc *FlightClient) Propagate(ctx context.Context, graphName string, spec any, maxIters uint32, tolL1 float32, roaringMask []byte, engine string) (FlightPropagateResult, error) {
	if maxIters == 0 {
		maxIters = 50
	}
	if tolL1 <= 0 {
		tolL1 = 1e-6
	}
	t := map[string]any{
		"graph":     graphName,
		"op":        "propagate",
		"spec":      spec,
		"max_iters": maxIters,
		"tol_l1":    tolL1,
	}
	if engine != "" {
		t["engine"] = engine
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	rawTicket, err := json.Marshal(t)
	if err != nil {
		return FlightPropagateResult{}, err
	}
	rdr, err := fc.QueryRecordReader(ctx, rawTicket)
	if err != nil {
		return FlightPropagateResult{}, err
	}
	defer rdr.Release()

	meta := rdr.Schema().Metadata()
	var res FlightPropagateResult
	if idx := meta.FindKey("channels"); idx >= 0 {
		res.Channels, _ = strconv.Atoi(meta.Values()[idx])
	}
	if idx := meta.FindKey("iterations"); idx >= 0 {
		if v, pErr := strconv.ParseUint(meta.Values()[idx], 10, 32); pErr == nil {
			res.Iterations = uint32(v)
		}
	}
	if idx := meta.FindKey("residual_l1"); idx >= 0 {
		if v, pErr := strconv.ParseFloat(meta.Values()[idx], 32); pErr == nil {
			res.ResidualL1 = float32(v)
		}
	}

	for rdr.Next() {
		rec := rdr.Record()
		if rec.NumCols() < 2 {
			return FlightPropagateResult{}, fmt.Errorf("tidegraph flight: unexpected propagate column count %d", rec.NumCols())
		}
		idsCol, ok := rec.Column(0).(*array.Uint32)
		if !ok {
			return FlightPropagateResult{}, fmt.Errorf("tidegraph flight: propagate col 0 is %T", rec.Column(0))
		}
		numCh := int(rec.NumCols()) - 1
		if res.Channels == 0 {
			res.Channels = numCh
		}
		chCols := make([]*array.Float32, numCh)
		for c := 0; c < numCh; c++ {
			fcCol, cOK := rec.Column(c + 1).(*array.Float32)
			if !cOK {
				return FlightPropagateResult{}, fmt.Errorf("tidegraph flight: propagate col %d is %T", c+1, rec.Column(c+1))
			}
			chCols[c] = fcCol
		}
		n := int(rec.NumRows())
		for i := 0; i < n; i++ {
			ch := make([]float32, numCh)
			for c := 0; c < numCh; c++ {
				ch[c] = chCols[c].Value(i)
			}
			res.Nodes = append(res.Nodes, FlightPropagateNode{
				NodeID:   idsCol.Value(i),
				Channels: ch,
			})
		}
	}
	if err := rdr.Err(); err != nil {
		return FlightPropagateResult{}, err
	}
	return res, nil
}

func (fc *FlightClient) queryEdgeSubgraph(ctx context.Context, ticket map[string]any) (FlightSubgraph, error) {
	rawTicket, err := json.Marshal(ticket)
	if err != nil {
		return FlightSubgraph{}, err
	}
	rdr, err := fc.QueryRecordReader(ctx, rawTicket)
	if err != nil {
		return FlightSubgraph{}, err
	}
	defer rdr.Release()

	meta := rdr.Schema().Metadata()
	var sub FlightSubgraph
	if idx := meta.FindKey("num_nodes"); idx >= 0 {
		sub.NumNodes, _ = strconv.Atoi(meta.Values()[idx])
	}
	if idx := meta.FindKey("directed"); idx >= 0 {
		sub.Directed = meta.Values()[idx] == "true"
	}

	for rdr.Next() {
		rec := rdr.Record()
		srcCol, ok1 := rec.Column(0).(*array.Uint32)
		dstCol, ok2 := rec.Column(1).(*array.Uint32)
		wtCol, ok3 := rec.Column(2).(*array.Float32)
		if !ok1 || !ok2 || !ok3 {
			return FlightSubgraph{}, fmt.Errorf("tidegraph flight: unexpected Arrow edge schema %s", rec.Schema())
		}
		n := int(rec.NumRows())
		for i := 0; i < n; i++ {
			sub.Edges = append(sub.Edges, Edge{
				Src:    srcCol.Value(i),
				Dst:    dstCol.Value(i),
				Weight: wtCol.Value(i),
			})
		}
	}
	if err := rdr.Err(); err != nil {
		return FlightSubgraph{}, err
	}
	return sub, nil
}

// Subgraph extracts a `hops`-hop local neighborhood around `seeds` (optionally restricted to `roaringMask`)
// and streams back its Arrow edge batch.
func (fc *FlightClient) Subgraph(ctx context.Context, graphName string, seeds []uint32, hops int, roaringMask []byte) (FlightSubgraph, error) {
	t := map[string]any{
		"graph": graphName,
		"op":    "subgraph",
		"seeds": seeds,
		"hops":  hops,
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	return fc.queryEdgeSubgraph(ctx, t)
}

// FilterNodes extracts the induced subgraph over vertices in portable `roaringMask` bytes.
func (fc *FlightClient) FilterNodes(ctx context.Context, graphName string, roaringMask []byte) (FlightSubgraph, error) {
	if len(roaringMask) == 0 {
		return FlightSubgraph{}, ErrInvalidConfig
	}
	return fc.queryEdgeSubgraph(ctx, map[string]any{
		"graph":            graphName,
		"op":               "filter_nodes",
		"roaring_mask_hex": hex.EncodeToString(roaringMask),
	})
}

// Close closes the underlying Arrow Flight gRPC connection idempotently.
func (fc *FlightClient) Close() error {
	fc.mu.Lock()
	defer fc.mu.Unlock()
	if !fc.closed {
		fc.closed = true
		if fc.client != nil {
			return fc.client.Close()
		}
	}
	return nil
}
