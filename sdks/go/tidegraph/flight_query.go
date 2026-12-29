package tidegraph

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strconv"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
)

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
	rdr, err := c.openTicketReader(ctx, t, engine, roaringMask)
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
	rdr, err := c.openTicketReader(ctx, t, engine, roaringMask)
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
	rdr, err := c.openTicketReader(ctx, t, engine, roaringMask)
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
	rdr, err := c.openTicketReader(ctx, t, engine, roaringMask)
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
	rdr, err := c.openTicketReader(ctx, t, engine, roaringMask)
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
	rdr, err := c.openTicketReader(ctx, t, engine, roaringMask)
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
	rdr, err := c.openTicketReader(ctx, t, engine, roaringMask)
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
	rdr, err := c.openTicketReader(ctx, t, engine, roaringMask)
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
	rdr, err := c.openTicketReader(ctx, t, engine, roaringMask)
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
	rdr, err := c.openTicketReader(ctx, t, engine, roaringMask)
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
	rdr, err := c.openTicketReader(ctx, t, engine, roaringMask)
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
	rdr, err := c.openTicketReader(ctx, t, engine, roaringMask)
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
	rdr, err := c.openTicketReader(ctx, t, engine, roaringMask)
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
