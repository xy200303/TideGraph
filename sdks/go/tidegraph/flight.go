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

// ClientConfig configures a pure-Go (`CGO_ENABLED=0` compatible) unified gRPC + Apache Arrow Flight
// connection to `tidegraphd --listen <host:port>`.
type ClientConfig struct {
	// Addr is the `host:port` of `tidegraphd --listen` (e.g. "127.0.0.1:7687").
	Addr string
	// Token is an optional shared authentication token sent via `Authorization: Bearer <token>`.
	Token string
	// MaxMsgBytes sets the maximum gRPC inbound/outbound frame size (defaults to 256 MiB).
	MaxMsgBytes int
	// DialOpts overrides or extends gRPC dial options (defaults to insecure transport when omitted).
	DialOpts []grpc.DialOption
}

// FlightPageRankOptions configures remote `PageRank` or `PPR` over Arrow Flight (`DoGet`).
type FlightPageRankOptions struct {
	Alpha       float32
	MaxIters    uint32
	TolL1       float32
	Engine      string
	TopK        int
	OnlyNonzero bool
	// SeedKeys resolves external UUIDv7 / string vertex keys directly inside `tidegraphd`
	// without requiring a prior `InternSpaceNodes` round-trip.
	SeedKeys []string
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

// Client communicates with `tidegraphd --listen` using both strongly-typed
// `tidegraph.v1.TideGraphService` Protobuf gRPC and official Apache Arrow Flight (`FlightService`)
// over a single shared HTTP/2 `*grpc.ClientConn` (`100% CGO_ENABLED=0` compatible).
type Client struct {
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

// Dial opens a unified single-port `CGO_ENABLED=0` gRPC + Apache Arrow Flight client connection to `tidegraphd`.
func Dial(cfg ClientConfig) (*Client, error) {
	addr := normalizeDialAddr(cfg.Addr)
	if addr == "" {
		return nil, fmt.Errorf("%w: ClientConfig.Addr must not be empty", ErrInvalidConfig)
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
	return &Client{
		addr:   addr,
		conn:   conn,
		client: cl,
		token:  strings.TrimSpace(cfg.Token),
	}, nil
}

func (c *Client) grpcConnCtx(ctx context.Context) (*grpc.ClientConn, context.Context, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.closed {
		return nil, nil, ErrClosedHandle
	}
	if c.token != "" {
		ctx = metadata.AppendToOutgoingContext(ctx, "authorization", "Bearer "+c.token)
	}
	return c.conn, ctx, nil
}

func (c *Client) authCtx(ctx context.Context) (flight.Client, context.Context, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.closed {
		return nil, nil, ErrClosedHandle
	}
	if c.token != "" {
		ctx = metadata.AppendToOutgoingContext(ctx, "authorization", "Bearer "+c.token)
	}
	return c.client, ctx, nil
}

// PutArrowRecords streams pre-built Apache Arrow `RecordBatch`es to `tidegraphd` via `DoPut`
// to mount, replace, or incrementally append (`appendDelta == true`) edges on `spaceID`.
func (c *Client) PutArrowRecords(
	ctx context.Context,
	spaceID string,
	directed bool,
	appendDelta bool,
	schema *arrow.Schema,
	records []arrow.Record,
) (SpaceInfo, error) {
	if strings.TrimSpace(spaceID) == "" || schema == nil {
		return SpaceInfo{}, ErrInvalidConfig
	}
	cl, rpcCtx, err := c.authCtx(ctx)
	if err != nil {
		return SpaceInfo{}, err
	}
	putStream, err := cl.DoPut(rpcCtx)
	if err != nil {
		return SpaceInfo{}, err
	}

	cmdBytes, err := json.Marshal(map[string]any{
		"name":     spaceID,
		"directed": directed,
		"append":   appendDelta,
	})
	if err != nil {
		return SpaceInfo{}, err
	}

	writer := flight.NewRecordWriter(putStream, ipc.WithSchema(schema))
	writer.SetFlightDescriptor(&flight.FlightDescriptor{
		Type: flight.DescriptorCMD,
		Cmd:  cmdBytes,
	})
	for _, rec := range records {
		if err := writer.Write(rec); err != nil {
			_ = writer.Close()
			return SpaceInfo{}, err
		}
	}
	if err := writer.Close(); err != nil {
		return SpaceInfo{}, err
	}
	if err := putStream.CloseSend(); err != nil {
		return SpaceInfo{}, err
	}

	putRes, err := putStream.Recv()
	if err != nil && err != io.EOF {
		return SpaceInfo{}, err
	}
	_, _ = putStream.Recv()

	var info SpaceInfo
	if putRes != nil && len(putRes.GetAppMetadata()) > 0 {
		if err := json.Unmarshal(putRes.GetAppMetadata(), &info); err != nil {
			return SpaceInfo{}, err
		}
	}
	return info, nil
}

// PutEdges builds an Apache Arrow `RecordBatch` (`src: uint32, dst: uint32, weight: float32`)
// and streams it to `tidegraphd` over `DoPut`.
func (c *Client) PutEdges(
	ctx context.Context,
	spaceID string,
	edges []Edge,
	directed bool,
	appendDelta bool,
) (SpaceInfo, error) {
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

	return c.PutArrowRecords(ctx, spaceID, directed, appendDelta, schema, []arrow.Record{rec})
}

// QueryRecordReader executes an arbitrary JSON query ticket via `DoGet` and returns a streaming
// Apache Arrow `*flight.Reader` (caller must call `reader.Release()` when done).
func (c *Client) QueryRecordReader(ctx context.Context, ticketJSON []byte) (*flight.Reader, error) {
	cl, rpcCtx, err := c.authCtx(ctx)
	if err != nil {
		return nil, err
	}
	stream, err := cl.DoGet(rpcCtx, &flight.Ticket{Ticket: ticketJSON})
	if err != nil {
		return nil, err
	}
	return flight.NewRecordReader(stream)
}

func (c *Client) queryScores(
	ctx context.Context,
	op string,
	spaceID string,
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
		"graph":        spaceID,
		"op":           op,
		"alpha":        alpha,
		"max_iters":    maxIters,
		"tol_l1":       tol,
		"only_nonzero": opts.OnlyNonzero,
	}
	if len(seeds) > 0 {
		ticket["seeds"] = seeds
	}
	if len(opts.SeedKeys) > 0 {
		ticket["seed_keys"] = opts.SeedKeys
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

	rdr, err := c.QueryRecordReader(ctx, rawTicket)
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
func (c *Client) PageRank(ctx context.Context, spaceID string, opts FlightPageRankOptions) ([]NodeScore, error) {
	return c.queryScores(ctx, "pagerank", spaceID, nil, opts)
}

// PPR executes remote Personalized PageRank from `seeds` (optionally masked by `opts.RoaringMask`)
// and streams back Arrow scores.
func (c *Client) PPR(ctx context.Context, spaceID string, seeds []uint32, opts FlightPageRankOptions) ([]NodeScore, error) {
	return c.queryScores(ctx, "ppr", spaceID, seeds, opts)
}

// PPRByKeys executes remote Personalized PageRank directly from external string/UUIDv7 `seedKeys`
// without a separate `InternSpaceNodes` call.
func (c *Client) PPRByKeys(ctx context.Context, spaceID string, seedKeys []string, opts FlightPageRankOptions) ([]NodeScore, error) {
	opts.SeedKeys = seedKeys
	return c.queryScores(ctx, "ppr", spaceID, nil, opts)
}

func (c *Client) queryU32Column(ctx context.Context, ticket map[string]any) ([]uint32, arrow.Metadata, error) {
	rawTicket, err := json.Marshal(ticket)
	if err != nil {
		return nil, arrow.Metadata{}, err
	}
	rdr, err := c.QueryRecordReader(ctx, rawTicket)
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
func (c *Client) BFS(ctx context.Context, spaceID string, source uint32, roaringMask []byte, engine string) ([]uint32, error) {
	t := map[string]any{
		"graph":  spaceID,
		"op":     "bfs",
		"source": source,
	}
	if engine != "" {
		t["engine"] = engine
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	vals, _, err := c.queryU32Column(ctx, t)
	return vals, err
}

// BFSByKey executes remote Breadth-First Search directly from an external string/UUIDv7 `sourceKey`.
func (c *Client) BFSByKey(ctx context.Context, spaceID string, sourceKey string, roaringMask []byte, engine string) ([]uint32, error) {
	t := map[string]any{
		"graph":      spaceID,
		"op":         "bfs",
		"source_key": sourceKey,
	}
	if engine != "" {
		t["engine"] = engine
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	vals, _, err := c.queryU32Column(ctx, t)
	return vals, err
}

// Leiden executes remote Leiden community detection (optionally masked by `roaringMask`),
// returning `(labels, modularity)`.
func (c *Client) Leiden(ctx context.Context, spaceID string, resolution float32, roaringMask []byte, engine string) ([]uint32, float64, error) {
	if resolution <= 0 {
		resolution = 1.0
	}
	t := map[string]any{
		"graph":      spaceID,
		"op":         "leiden",
		"resolution": resolution,
	}
	if engine != "" {
		t["engine"] = engine
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	labels, meta, err := c.queryU32Column(ctx, t)
	if err != nil {
		return nil, 0, err
	}
	var mod float64
	if idx := meta.FindKey("modularity"); idx >= 0 {
		mod, _ = strconv.ParseFloat(meta.Values()[idx], 64)
	}
	return labels, mod, nil
}

// WCC executes remote Weakly Connected Components over Arrow Flight.
func (c *Client) WCC(ctx context.Context, spaceID string, engine string) ([]uint32, error) {
	t := map[string]any{
		"graph": spaceID,
		"op":    "wcc",
	}
	if engine != "" {
		t["engine"] = engine
	}
	vals, _, err := c.queryU32Column(ctx, t)
	return vals, err
}

// SSSP executes remote Single-Source Shortest Paths (`Delta-Stepping` / `Dijkstra`) from `source`
// (optionally restricted to `roaringMask`), returning `0..N` distances (`+Inf` for unreachable or masked-out vertices).
func (c *Client) SSSP(ctx context.Context, spaceID string, source uint32, delta float32, roaringMask []byte, engine string) ([]float32, error) {
	t := map[string]any{
		"graph":  spaceID,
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
	rdr, err := c.QueryRecordReader(ctx, rawTicket)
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

// SSSPByKey executes remote Single-Source Shortest Paths directly from an external string/UUIDv7 `sourceKey`.
func (c *Client) SSSPByKey(ctx context.Context, spaceID string, sourceKey string, delta float32, roaringMask []byte, engine string) ([]float32, error) {
	t := map[string]any{
		"graph":      spaceID,
		"op":         "sssp",
		"source_key": sourceKey,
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
	rdr, err := c.QueryRecordReader(ctx, rawTicket)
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
func (c *Client) KCore(ctx context.Context, spaceID string, roaringMask []byte, engine string) ([]uint32, uint32, error) {
	t := map[string]any{
		"graph": spaceID,
		"op":    "kcore",
	}
	if engine != "" {
		t["engine"] = engine
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	cores, meta, err := c.queryU32Column(ctx, t)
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
func (c *Client) SCC(ctx context.Context, spaceID string, roaringMask []byte, engine string) ([]uint32, int, error) {
	t := map[string]any{
		"graph": spaceID,
		"op":    "scc",
	}
	if engine != "" {
		t["engine"] = engine
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	labels, meta, err := c.queryU32Column(ctx, t)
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
func (c *Client) Betweenness(ctx context.Context, spaceID string, kSamples int, normalized bool, roaringMask []byte, engine string) ([]NodeScore, error) {
	t := map[string]any{
		"graph":      spaceID,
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
	rdr, err := c.QueryRecordReader(ctx, rawTicket)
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
func (c *Client) HITS(ctx context.Context, spaceID string, maxIters uint32, tol float32, roaringMask []byte, engine string) ([]FlightHITSNode, error) {
	if maxIters == 0 {
		maxIters = 50
	}
	if tol <= 0 {
		tol = 1e-6
	}
	t := map[string]any{
		"graph":     spaceID,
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
	rdr, err := c.QueryRecordReader(ctx, rawTicket)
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
func (c *Client) Propagate(ctx context.Context, spaceID string, spec any, maxIters uint32, tolL1 float32, roaringMask []byte, engine string) (FlightPropagateResult, error) {
	if maxIters == 0 {
		maxIters = 50
	}
	if tolL1 <= 0 {
		tolL1 = 1e-6
	}
	t := map[string]any{
		"graph":     spaceID,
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
	rdr, err := c.QueryRecordReader(ctx, rawTicket)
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
		for ch := 0; ch < numCh; ch++ {
			fcCol, cOK := rec.Column(ch + 1).(*array.Float32)
			if !cOK {
				return FlightPropagateResult{}, fmt.Errorf("tidegraph flight: propagate col %d is %T", ch+1, rec.Column(ch+1))
			}
			chCols[ch] = fcCol
		}
		n := int(rec.NumRows())
		for i := 0; i < n; i++ {
			ch := make([]float32, numCh)
			for k := 0; k < numCh; k++ {
				ch[k] = chCols[k].Value(i)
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

func (c *Client) queryEdgeSubgraph(ctx context.Context, ticket map[string]any) (FlightSubgraph, error) {
	rawTicket, err := json.Marshal(ticket)
	if err != nil {
		return FlightSubgraph{}, err
	}
	rdr, err := c.QueryRecordReader(ctx, rawTicket)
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
func (c *Client) Subgraph(ctx context.Context, spaceID string, seeds []uint32, hops int, roaringMask []byte) (FlightSubgraph, error) {
	t := map[string]any{
		"graph": spaceID,
		"op":    "subgraph",
		"seeds": seeds,
		"hops":  hops,
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	return c.queryEdgeSubgraph(ctx, t)
}

// SubgraphByKeys extracts a `hops`-hop local neighborhood around external string/UUIDv7 `seedKeys`.
func (c *Client) SubgraphByKeys(ctx context.Context, spaceID string, seedKeys []string, hops int, roaringMask []byte) (FlightSubgraph, error) {
	t := map[string]any{
		"graph":     spaceID,
		"op":        "subgraph",
		"seed_keys": seedKeys,
		"hops":      hops,
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	return c.queryEdgeSubgraph(ctx, t)
}

// FilterNodes extracts the induced subgraph over vertices in portable `roaringMask` bytes.
func (c *Client) FilterNodes(ctx context.Context, spaceID string, roaringMask []byte) (FlightSubgraph, error) {
	if len(roaringMask) == 0 {
		return FlightSubgraph{}, ErrInvalidConfig
	}
	return c.queryEdgeSubgraph(ctx, map[string]any{
		"graph":            spaceID,
		"op":               "filter_nodes",
		"roaring_mask_hex": hex.EncodeToString(roaringMask),
	})
}

// BellmanFord executes remote negative-weight single-source shortest paths (`op="bellman_ford"`) via Arrow Flight.
func (c *Client) BellmanFord(ctx context.Context, spaceID string, source uint32, roaringMask []byte, engine string) (BellmanFordResult, error) {
	t := map[string]any{
		"graph":  spaceID,
		"op":     "bellman_ford",
		"source": source,
	}
	if engine != "" {
		t["engine"] = engine
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	rawTicket, err := json.Marshal(t)
	if err != nil {
		return BellmanFordResult{}, err
	}
	rdr, err := c.QueryRecordReader(ctx, rawTicket)
	if err != nil {
		return BellmanFordResult{}, err
	}
	defer rdr.Release()

	meta := rdr.Schema().Metadata()
	var res BellmanFordResult
	if idx := meta.FindKey("has_negative_cycle"); idx >= 0 {
		res.HasNegativeCycle = meta.Values()[idx] == "true"
	}
	for rdr.Next() {
		rec := rdr.Record()
		if rec.NumCols() < 3 {
			return BellmanFordResult{}, fmt.Errorf("tidegraph flight: unexpected bellman_ford cols %d", rec.NumCols())
		}
		distCol, ok1 := rec.Column(1).(*array.Float32)
		predCol, ok2 := rec.Column(2).(*array.Uint32)
		if !ok1 || !ok2 {
			return BellmanFordResult{}, fmt.Errorf("tidegraph flight: unexpected bellman_ford schema %s", rec.Schema())
		}
		n := int(rec.NumRows())
		for i := 0; i < n; i++ {
			res.Distances = append(res.Distances, distCol.Value(i))
			res.Predecessors = append(res.Predecessors, predCol.Value(i))
		}
	}
	if err := rdr.Err(); err != nil {
		return BellmanFordResult{}, err
	}
	return res, nil
}

// KShortestPaths executes remote Yen Top-K loopless simple shortest paths (`op="k_shortest_paths"`) via Arrow Flight.
func (c *Client) KShortestPaths(ctx context.Context, spaceID string, source, target uint32, k int, roaringMask []byte, engine string) ([]ShortestPath, error) {
	t := map[string]any{
		"graph":  spaceID,
		"op":     "k_shortest_paths",
		"source": source,
		"target": target,
		"k":      k,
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
	rdr, err := c.QueryRecordReader(ctx, rawTicket)
	if err != nil {
		return nil, err
	}
	defer rdr.Release()

	var out []ShortestPath
	for rdr.Next() {
		rec := rdr.Record()
		if rec.NumCols() < 4 {
			return nil, fmt.Errorf("tidegraph flight: unexpected k_shortest_paths cols %d", rec.NumCols())
		}
		rankCol, ok1 := rec.Column(0).(*array.Uint32)
		nodeCol, ok2 := rec.Column(2).(*array.Uint32)
		distCol, ok3 := rec.Column(3).(*array.Float32)
		if !ok1 || !ok2 || !ok3 {
			return nil, fmt.Errorf("tidegraph flight: unexpected k_shortest_paths schema %s", rec.Schema())
		}
		n := int(rec.NumRows())
		for i := 0; i < n; i++ {
			r := int(rankCol.Value(i))
			for len(out) <= r {
				out = append(out, ShortestPath{})
			}
			out[r].Distance = distCol.Value(i)
			out[r].Nodes = append(out[r].Nodes, nodeCol.Value(i))
		}
	}
	if err := rdr.Err(); err != nil {
		return nil, err
	}
	return out, nil
}

// FindCycle executes remote cycle witness extraction (`op="find_cycle"`) via Arrow Flight.
func (c *Client) FindCycle(ctx context.Context, spaceID string, source *uint32, roaringMask []byte, engine string) ([]uint32, bool, error) {
	t := map[string]any{
		"graph": spaceID,
		"op":    "find_cycle",
	}
	if source != nil {
		t["source"] = *source
	}
	if engine != "" {
		t["engine"] = engine
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	rawTicket, err := json.Marshal(t)
	if err != nil {
		return nil, false, err
	}
	rdr, err := c.QueryRecordReader(ctx, rawTicket)
	if err != nil {
		return nil, false, err
	}
	defer rdr.Release()

	meta := rdr.Schema().Metadata()
	hasCycle := false
	if idx := meta.FindKey("has_cycle"); idx >= 0 {
		hasCycle = meta.Values()[idx] == "true"
	}
	var nodes []uint32
	for rdr.Next() {
		rec := rdr.Record()
		if rec.NumCols() < 2 {
			return nil, false, fmt.Errorf("tidegraph flight: unexpected find_cycle cols %d", rec.NumCols())
		}
		nodeCol, ok := rec.Column(1).(*array.Uint32)
		if !ok {
			return nil, false, fmt.Errorf("tidegraph flight: unexpected find_cycle schema %s", rec.Schema())
		}
		n := int(rec.NumRows())
		for i := 0; i < n; i++ {
			nodes = append(nodes, nodeCol.Value(i))
		}
	}
	if err := rdr.Err(); err != nil {
		return nil, false, err
	}
	return nodes, hasCycle && len(nodes) > 0, nil
}

// MaxFlow executes remote Dinic maximum `s-t` flow and minimum cut (`op="max_flow"`) via Arrow Flight.
func (c *Client) MaxFlow(ctx context.Context, spaceID string, source, sink uint32, roaringMask []byte, engine string) (MaxFlowResult, error) {
	t := map[string]any{
		"graph":  spaceID,
		"op":     "max_flow",
		"source": source,
		"sink":   sink,
	}
	if engine != "" {
		t["engine"] = engine
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	rawTicket, err := json.Marshal(t)
	if err != nil {
		return MaxFlowResult{}, err
	}
	rdr, err := c.QueryRecordReader(ctx, rawTicket)
	if err != nil {
		return MaxFlowResult{}, err
	}
	defer rdr.Release()

	var res MaxFlowResult
	meta := rdr.Schema().Metadata()
	if idx := meta.FindKey("max_flow"); idx >= 0 {
		res.MaxFlow, _ = strconv.ParseFloat(meta.Values()[idx], 64)
	}
	for rdr.Next() {
		rec := rdr.Record()
		if rec.NumCols() < 2 {
			return MaxFlowResult{}, fmt.Errorf("tidegraph flight: unexpected max_flow cols %d", rec.NumCols())
		}
		cutCol, ok := rec.Column(1).(*array.Uint32)
		if !ok {
			return MaxFlowResult{}, fmt.Errorf("tidegraph flight: unexpected max_flow schema %s", rec.Schema())
		}
		n := int(rec.NumRows())
		for i := 0; i < n; i++ {
			res.SourcePartition = append(res.SourcePartition, cutCol.Value(i) == 1)
		}
	}
	if err := rdr.Err(); err != nil {
		return MaxFlowResult{}, err
	}
	return res, nil
}

// KTruss executes remote triangle-support K-Truss edge decomposition (`op="k_truss"`) via Arrow Flight.
func (c *Client) KTruss(ctx context.Context, spaceID string, roaringMask []byte, engine string) (KTrussResult, error) {
	t := map[string]any{
		"graph": spaceID,
		"op":    "k_truss",
	}
	if engine != "" {
		t["engine"] = engine
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	rawTicket, err := json.Marshal(t)
	if err != nil {
		return KTrussResult{}, err
	}
	rdr, err := c.QueryRecordReader(ctx, rawTicket)
	if err != nil {
		return KTrussResult{}, err
	}
	defer rdr.Release()

	var res KTrussResult
	meta := rdr.Schema().Metadata()
	if idx := meta.FindKey("max_truss"); idx >= 0 {
		if v, pErr := strconv.ParseUint(meta.Values()[idx], 10, 32); pErr == nil {
			res.MaxTruss = uint32(v)
		}
	}
	for rdr.Next() {
		rec := rdr.Record()
		if rec.NumCols() < 3 {
			return KTrussResult{}, fmt.Errorf("tidegraph flight: unexpected k_truss cols %d", rec.NumCols())
		}
		srcCol, ok1 := rec.Column(0).(*array.Uint32)
		dstCol, ok2 := rec.Column(1).(*array.Uint32)
		trCol, ok3 := rec.Column(2).(*array.Uint32)
		if !ok1 || !ok2 || !ok3 {
			return KTrussResult{}, fmt.Errorf("tidegraph flight: unexpected k_truss schema %s", rec.Schema())
		}
		n := int(rec.NumRows())
		for i := 0; i < n; i++ {
			res.Edges = append(res.Edges, TrussEdge{
				Src:       srcCol.Value(i),
				Dst:       dstCol.Value(i),
				Trussness: trCol.Value(i),
			})
		}
	}
	if err := rdr.Err(); err != nil {
		return KTrussResult{}, err
	}
	return res, nil
}

// GreedyColoring executes remote Welsh-Powell greedy vertex coloring (`op="greedy_coloring"`) via Arrow Flight.
func (c *Client) GreedyColoring(ctx context.Context, spaceID string, roaringMask []byte, engine string) (ColoringResult, error) {
	t := map[string]any{
		"graph": spaceID,
		"op":    "greedy_coloring",
	}
	if engine != "" {
		t["engine"] = engine
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	rawTicket, err := json.Marshal(t)
	if err != nil {
		return ColoringResult{}, err
	}
	rdr, err := c.QueryRecordReader(ctx, rawTicket)
	if err != nil {
		return ColoringResult{}, err
	}
	defer rdr.Release()

	var res ColoringResult
	meta := rdr.Schema().Metadata()
	if idx := meta.FindKey("num_colors"); idx >= 0 {
		if v, pErr := strconv.ParseUint(meta.Values()[idx], 10, 32); pErr == nil {
			res.NumColors = uint32(v)
		}
	}
	for rdr.Next() {
		rec := rdr.Record()
		if rec.NumCols() < 2 {
			return ColoringResult{}, fmt.Errorf("tidegraph flight: unexpected greedy_coloring cols %d", rec.NumCols())
		}
		colArr, ok := rec.Column(1).(*array.Uint32)
		if !ok {
			return ColoringResult{}, fmt.Errorf("tidegraph flight: unexpected greedy_coloring schema %s", rec.Schema())
		}
		n := int(rec.NumRows())
		for i := 0; i < n; i++ {
			res.Colors = append(res.Colors, colArr.Value(i))
		}
	}
	if err := rdr.Err(); err != nil {
		return ColoringResult{}, err
	}
	return res, nil
}

// LinkPrediction executes remote pairwise topological link prediction (`op="link_prediction"`) via Arrow Flight.
func (c *Client) LinkPrediction(ctx context.Context, spaceID string, pairs []NodePair, metric LinkPredictionMetric, roaringMask []byte, engine string) ([]float32, error) {
	wirePairs := make([][2]uint32, len(pairs))
	for i, p := range pairs {
		wirePairs[i] = [2]uint32{p.Src, p.Dst}
	}
	t := map[string]any{
		"graph":  spaceID,
		"op":     "link_prediction",
		"pairs":  wirePairs,
		"metric": metric.String(),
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
	rdr, err := c.QueryRecordReader(ctx, rawTicket)
	if err != nil {
		return nil, err
	}
	defer rdr.Release()

	var scores []float32
	for rdr.Next() {
		rec := rdr.Record()
		if rec.NumCols() < 3 {
			return nil, fmt.Errorf("tidegraph flight: unexpected link_prediction cols %d", rec.NumCols())
		}
		scCol, ok := rec.Column(2).(*array.Float32)
		if !ok {
			return nil, fmt.Errorf("tidegraph flight: unexpected link_prediction schema %s", rec.Schema())
		}
		n := int(rec.NumRows())
		for i := 0; i < n; i++ {
			scores = append(scores, scCol.Value(i))
		}
	}
	if err := rdr.Err(); err != nil {
		return nil, err
	}
	return scores, nil
}

// MaxWeightMatching executes remote Edmonds Blossom maximum-weight matching (`op="max_weight_matching"`) via Arrow Flight.
func (c *Client) MaxWeightMatching(ctx context.Context, spaceID string, maxCardinality bool, roaringMask []byte, engine string) (MatchingResult, error) {
	t := map[string]any{
		"graph":           spaceID,
		"op":              "max_weight_matching",
		"max_cardinality": maxCardinality,
	}
	if engine != "" {
		t["engine"] = engine
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	rawTicket, err := json.Marshal(t)
	if err != nil {
		return MatchingResult{}, err
	}
	rdr, err := c.QueryRecordReader(ctx, rawTicket)
	if err != nil {
		return MatchingResult{}, err
	}
	defer rdr.Release()

	var res MatchingResult
	meta := rdr.Schema().Metadata()
	if idx := meta.FindKey("total_weight"); idx >= 0 {
		res.TotalWeight, _ = strconv.ParseFloat(meta.Values()[idx], 64)
	}
	for rdr.Next() {
		rec := rdr.Record()
		if rec.NumCols() < 3 {
			return MatchingResult{}, fmt.Errorf("tidegraph flight: unexpected max_weight_matching cols %d", rec.NumCols())
		}
		srcCol, ok1 := rec.Column(0).(*array.Uint32)
		dstCol, ok2 := rec.Column(1).(*array.Uint32)
		wtCol, ok3 := rec.Column(2).(*array.Float32)
		if !ok1 || !ok2 || !ok3 {
			return MatchingResult{}, fmt.Errorf("tidegraph flight: unexpected max_weight_matching schema %s", rec.Schema())
		}
		n := int(rec.NumRows())
		for i := 0; i < n; i++ {
			res.Pairs = append(res.Pairs, Edge{
				Src:    srcCol.Value(i),
				Dst:    dstCol.Value(i),
				Weight: wtCol.Value(i),
			})
		}
	}
	if err := rdr.Err(); err != nil {
		return MatchingResult{}, err
	}
	return res, nil
}

// SteinerTree executes remote Kou-Markowsky-Berman 2(1 - 1/|L|)-approximation Steiner Tree (`op="steiner_tree"`) via Arrow Flight.
func (c *Client) SteinerTree(ctx context.Context, spaceID string, terminals []uint32, roaringMask []byte, engine string) ([]Edge, error) {
	t := map[string]any{
		"graph":     spaceID,
		"op":        "steiner_tree",
		"terminals": terminals,
	}
	if engine != "" {
		t["engine"] = engine
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	sub, err := c.queryEdgeSubgraph(ctx, t)
	if err != nil {
		return nil, err
	}
	return sub.Edges, nil
}

// ERGMFit executes remote Exponential Random Graph Model parameter inference (`op="ergm_fit"`) via Arrow Flight.
func (c *Client) ERGMFit(ctx context.Context, spaceID string, opts ERGMFitOptions, roaringMask []byte, engine string) (ERGMFitResult, error) {
	t := map[string]any{
		"graph": spaceID,
		"op":    "ergm_fit",
		"spec":  opts,
	}
	if engine != "" {
		t["engine"] = engine
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	rawTicket, err := json.Marshal(t)
	if err != nil {
		return ERGMFitResult{}, err
	}
	rdr, err := c.QueryRecordReader(ctx, rawTicket)
	if err != nil {
		return ERGMFitResult{}, err
	}
	defer rdr.Release()

	meta := rdr.Schema().Metadata()
	findStr := func(key string) string {
		if idx := meta.FindKey(key); idx >= 0 {
			return meta.Values()[idx]
		}
		return ""
	}
	res := ERGMFitResult{
		MethodUsed:        findStr("method_used"),
		IsApproximate:     findStr("is_approximate") == "true",
		PrecisionNote:     findStr("precision_note"),
		Converged:         findStr("converged") == "true",
		DegeneracyWarning: findStr("degeneracy_warning") == "true",
	}
	res.LogLikelihood, _ = strconv.ParseFloat(findStr("log_likelihood"), 64)
	res.AIC, _ = strconv.ParseFloat(findStr("aic"), 64)
	res.BIC, _ = strconv.ParseFloat(findStr("bic"), 64)
	res.NumNodes, _ = strconv.Atoi(findStr("num_nodes"))
	res.NumEdges, _ = strconv.Atoi(findStr("num_edges"))
	res.EvaluatedDyads, _ = strconv.ParseUint(findStr("evaluated_dyads"), 10, 64)
	if it, pErr := strconv.ParseUint(findStr("iterations"), 10, 32); pErr == nil {
		res.Iterations = uint32(it)
	}

	for rdr.Next() {
		rec := rdr.Record()
		if rec.NumCols() < 7 {
			return ERGMFitResult{}, fmt.Errorf("tidegraph flight: unexpected ergm_fit cols %d", rec.NumCols())
		}
		termCol, ok0 := rec.Column(0).(*array.String)
		thCol, ok1 := rec.Column(1).(*array.Float64)
		seCol, ok2 := rec.Column(2).(*array.Float64)
		zCol, ok3 := rec.Column(3).(*array.Float64)
		pCol, ok4 := rec.Column(4).(*array.Float64)
		obsCol, ok5 := rec.Column(5).(*array.Float64)
		trCol, ok6 := rec.Column(6).(*array.Float64)
		if !ok0 || !ok1 || !ok2 || !ok3 || !ok4 || !ok5 || !ok6 {
			return ERGMFitResult{}, fmt.Errorf("tidegraph flight: unexpected ergm_fit schema %s", rec.Schema())
		}
		var lag1Col, essCol *array.Float64
		if rec.NumCols() >= 9 {
			lag1Col, _ = rec.Column(7).(*array.Float64)
			essCol, _ = rec.Column(8).(*array.Float64)
		}
		n := int(rec.NumRows())
		for i := 0; i < n; i++ {
			var trPtr, lag1Ptr, essPtr *float64
			if !trCol.IsNull(i) {
				v := trCol.Value(i)
				trPtr = &v
			}
			if lag1Col != nil && !lag1Col.IsNull(i) {
				v := lag1Col.Value(i)
				lag1Ptr = &v
			}
			if essCol != nil && !essCol.IsNull(i) {
				v := essCol.Value(i)
				essPtr = &v
			}
			res.Estimates = append(res.Estimates, ERGMTermEstimate{
				Name:             termCol.Value(i),
				Theta:            thCol.Value(i),
				StdError:         seCol.Value(i),
				ZScore:           zCol.Value(i),
				PValue:           pCol.Value(i),
				ObservedStat:     obsCol.Value(i),
				MCMCTRatio:       trPtr,
				MCMCLag1Autocorr: lag1Ptr,
				MCMCESS:          essPtr,
			})
		}
	}
	if err := rdr.Err(); err != nil {
		return ERGMFitResult{}, err
	}
	return res, nil
}

// ERGMGof executes remote parallel Tie-No-Tie Monte Carlo Goodness-of-Fit diagnostics (`op="ergm_gof"`) via Arrow Flight.
func (c *Client) ERGMGof(ctx context.Context, spaceID string, opts ERGMGofOptions, roaringMask []byte, engine string) (ERGMGofResult, error) {
	t := map[string]any{
		"graph": spaceID,
		"op":    "ergm_gof",
		"spec":  opts,
	}
	if engine != "" {
		t["engine"] = engine
	}
	if len(roaringMask) > 0 {
		t["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	rawTicket, err := json.Marshal(t)
	if err != nil {
		return ERGMGofResult{}, err
	}
	rdr, err := c.QueryRecordReader(ctx, rawTicket)
	if err != nil {
		return ERGMGofResult{}, err
	}
	defer rdr.Release()

	meta := rdr.Schema().Metadata()
	findStr := func(key string) string {
		if idx := meta.FindKey(key); idx >= 0 {
			return meta.Values()[idx]
		}
		return ""
	}
	res := ERGMGofResult{
		IsDirected:    findStr("is_directed") == "true",
		IsApproximate: findStr("is_approximate") == "true",
		PrecisionNote: findStr("precision_note"),
	}
	res.NSim, _ = strconv.Atoi(findStr("nsim"))
	res.BurnIn, _ = strconv.Atoi(findStr("burn_in"))
	res.Interval, _ = strconv.Atoi(findStr("interval"))
	res.NumNodes, _ = strconv.Atoi(findStr("num_nodes"))
	res.NumEdges, _ = strconv.Atoi(findStr("num_edges"))
	res.MaxModelAbsTRatio, _ = strconv.ParseFloat(findStr("max_model_abs_t_ratio"), 64)
	res.MinPValue, _ = strconv.ParseFloat(findStr("min_p_value"), 64)
	res.PassRate05, _ = strconv.ParseFloat(findStr("pass_rate_05"), 64)

	for rdr.Next() {
		rec := rdr.Record()
		if rec.NumCols() < 13 {
			return ERGMGofResult{}, fmt.Errorf("tidegraph flight: unexpected ergm_gof cols %d", rec.NumCols())
		}
		catCol, ok0 := rec.Column(0).(*array.String)
		lblCol, ok1 := rec.Column(1).(*array.String)
		idxCol, ok2 := rec.Column(2).(*array.Uint32)
		obsCol, ok3 := rec.Column(3).(*array.Float64)
		meanCol, ok4 := rec.Column(4).(*array.Float64)
		sdCol, ok5 := rec.Column(5).(*array.Float64)
		minCol, ok6 := rec.Column(6).(*array.Float64)
		q025Col, ok7 := rec.Column(7).(*array.Float64)
		medCol, ok8 := rec.Column(8).(*array.Float64)
		q975Col, ok9 := rec.Column(9).(*array.Float64)
		maxCol, ok10 := rec.Column(10).(*array.Float64)
		zCol, ok11 := rec.Column(11).(*array.Float64)
		pCol, ok12 := rec.Column(12).(*array.Float64)
		if !ok0 || !ok1 || !ok2 || !ok3 || !ok4 || !ok5 || !ok6 || !ok7 || !ok8 || !ok9 || !ok10 || !ok11 || !ok12 {
			return ERGMGofResult{}, fmt.Errorf("tidegraph flight: unexpected ergm_gof schema %s", rec.Schema())
		}
		n := int(rec.NumRows())
		for i := 0; i < n; i++ {
			res.Bins = append(res.Bins, ERGMGofBin{
				Category:  catCol.Value(i),
				Label:     lblCol.Value(i),
				BinIndex:  idxCol.Value(i),
				Observed:  obsCol.Value(i),
				SimMean:   meanCol.Value(i),
				SimSD:     sdCol.Value(i),
				SimMin:    minCol.Value(i),
				SimQ025:   q025Col.Value(i),
				SimMedian: medCol.Value(i),
				SimQ975:   q975Col.Value(i),
				SimMax:    maxCol.Value(i),
				ZScore:    zCol.Value(i),
				PValue:    pCol.Value(i),
			})
		}
	}
	if err := rdr.Err(); err != nil {
		return ERGMGofResult{}, err
	}
	return res, nil
}

// Close closes the underlying unified gRPC + Arrow Flight connection idempotently.
func (c *Client) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if !c.closed {
		c.closed = true
		if c.client != nil {
			return c.client.Close()
		}
	}
	return nil
}
