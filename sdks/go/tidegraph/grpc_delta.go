package tidegraph

import (
	"context"
	"google.golang.org/protobuf/encoding/protowire"
)

// DeltaEdge represents an incremental typed/temporal provenance edge upsert (`kg_edges` row).
// Either numeric `(Src, Dst)` or external UUIDv7 strings `(SrcKey, DstKey)` may be populated.
type DeltaEdge struct {
	Src          uint32
	Dst          uint32
	Weight       float32
	HasTimestamp bool
	TimestampMs  int64
	EdgeType     uint32
	EdgeSeqID    int64
	SrcKey       string
	DstKey       string
}

// EdgeKey identifies a directed/undirected edge endpoint pair for tombstone deletion.
type EdgeKey struct {
	Src    uint32
	Dst    uint32
	SrcKey string
	DstKey string
}

// NodeTypeEntry assigns a compact 16-bit ontology type (`0..63` bitmask-indexable, up to `65535`) to a vertex.
type NodeTypeEntry struct {
	NodeID   uint32
	NodeType uint32
	NodeKey  string
}

// ApplyDeltaRequest appends a micro-CSR delta batch to `SpaceID` and advances `applied_seq` to `SeqID`.
type ApplyDeltaRequest struct {
	SpaceID   string
	SeqID     int64
	Upserts   []DeltaEdge
	Removals  []EdgeKey
	NodeTypes []NodeTypeEntry
	Compact   bool
}

// SyncSpaceDeltaRequest instructs `tidegraphd` to pull missing `seq_id > applied_seq` rows from PostgreSQL
// up to at least `MinRequiredSeq`.
type SyncSpaceDeltaRequest struct {
	SpaceID        string
	MinRequiredSeq int64
	OverrideDSN    string
	OverrideQuery  string
}

// CompactSpaceRequest merges L1 micro-CSR segments into the 64B-aligned L0 base CSR, optionally
// reclaiming dead `u32` vertex ID holes and exporting an `mmap`-ready Arrow IPC snapshot.
type CompactSpaceRequest struct {
	SpaceID            string
	ReclaimHoles       bool
	HoleRatioThreshold float32
	MinNodesForReindex uint64
	IPCOutputPath      string
}

// CompactSpaceResult reports the post-compaction SpaceInfo and whether `u32` hole reindexing ran.
type CompactSpaceResult struct {
	Space          SpaceInfo
	ReindexedHoles bool
}

// ContextAnchor specifies a starting entity (by dense `NodeID` or UUIDv7 `ExternalID`) and initial prior score.
type ContextAnchor struct {
	NodeID     uint32
	ExternalID string
	Score      float32
}

// CausalOrder controls cross-hop monotonic timestamp constraints during graph traversal.
type CausalOrder uint32

const (
	CausalOrderNone               CausalOrder = 0
	CausalOrderNonDecreasing      CausalOrder = 1
	CausalOrderStrictlyIncreasing CausalOrder = 2
)

// ContextSubgraphRequest configures bounded sublinear GraphRAG core subgraph extraction (`QueryContextSubgraph`)
// with Read-Your-Writes watermark verification (`MinRequiredSeq`).
type ContextSubgraphRequest struct {
	SpaceID              string
	MinRequiredSeq       int64
	Anchors              []ContextAnchor
	Alpha                float32
	Eps                  float32
	DegreePenalty        float32
	ReverseWeightScale   float32
	MaxNodes             uint32
	MaxEdges             uint32
	MaxHops              uint32
	DisableBridgeAnchors bool
	NodeTypeMask         uint64
	EdgeTypeMask         uint64
	RoaringMask          []byte
	TimeHalfLifeMs       int64
	HasReferenceTs       bool
	ReferenceTsMs        int64
	HasTimeWindow        bool
	MinTsMs              int64
	MaxTsMs              int64
	CausalOrder          CausalOrder
	HasMaxHopLag         bool
	MaxHopLagMs          int64
}

// ContextSubgraphResponse holds the watermark-verified GraphRAG subgraph ready for LLM prompt serialization.
type ContextSubgraphResponse struct {
	AppliedSeq int64
	Nodes      []ContextNode
	Edges      []ContextEdge
}

// CausalSeed specifies a root event/entity for monotonic temporal causal traversal (`QueryCausalSubgraph`).
type CausalSeed struct {
	NodeID       uint32
	ExternalID   string
	HasInitialTs bool
	InitialTsMs  int64
}

// CausalSubgraphRequest configures cross-hop monotonic temporal causal traversal (`QueryCausalSubgraph`).
type CausalSubgraphRequest struct {
	SpaceID        string
	MinRequiredSeq int64
	Seeds          []CausalSeed
	MaxHops        uint32
	MaxNodes       uint32
	MaxEdges       uint32
	Order          CausalOrder
	HasTimeWindow  bool
	MinTsMs        int64
	MaxTsMs        int64
	HasMaxHopLag   bool
	MaxHopLagMs    int64
	NodeTypeMask   uint64
	EdgeTypeMask   uint64
	RoaringMask    []byte
}

// CausalSubgraphResponse holds the watermark-verified monotonic temporal causal subgraph.
type CausalSubgraphResponse struct {
	AppliedSeq int64
	Nodes      []CausalNode
	Edges      []ContextEdge
}

func marshalDeltaEdge(e DeltaEdge) []byte {
	var b []byte
	b = appendU32(b, 1, e.Src)
	b = appendU32(b, 2, e.Dst)
	b = appendF32(b, 3, e.Weight)
	b = appendBool(b, 4, e.HasTimestamp)
	b = appendI64(b, 5, e.TimestampMs)
	b = appendU32(b, 6, e.EdgeType)
	b = appendI64(b, 7, e.EdgeSeqID)
	b = appendString(b, 8, e.SrcKey)
	b = appendString(b, 9, e.DstKey)
	return b
}

func marshalEdgeKey(k EdgeKey) []byte {
	var b []byte
	b = appendU32(b, 1, k.Src)
	b = appendU32(b, 2, k.Dst)
	b = appendString(b, 3, k.SrcKey)
	b = appendString(b, 4, k.DstKey)
	return b
}

func marshalNodeTypeEntry(n NodeTypeEntry) []byte {
	var b []byte
	b = appendU32(b, 1, n.NodeID)
	b = appendU32(b, 2, n.NodeType)
	b = appendString(b, 3, n.NodeKey)
	return b
}

func (r ApplyDeltaRequest) marshalWire() []byte {
	var b []byte
	b = appendString(b, 1, r.SpaceID)
	b = appendI64(b, 2, r.SeqID)
	for _, u := range r.Upserts {
		b = appendMsg(b, 3, marshalDeltaEdge(u))
	}
	for _, rem := range r.Removals {
		b = appendMsg(b, 4, marshalEdgeKey(rem))
	}
	for _, nt := range r.NodeTypes {
		b = appendMsg(b, 5, marshalNodeTypeEntry(nt))
	}
	b = appendBool(b, 6, r.Compact)
	return b
}

func (r SyncSpaceDeltaRequest) marshalWire() []byte {
	var b []byte
	b = appendString(b, 1, r.SpaceID)
	b = appendI64(b, 2, r.MinRequiredSeq)
	b = appendString(b, 3, r.OverrideDSN)
	b = appendString(b, 4, r.OverrideQuery)
	return b
}

func (r CompactSpaceRequest) marshalWire() []byte {
	var b []byte
	b = appendString(b, 1, r.SpaceID)
	b = appendBool(b, 2, r.ReclaimHoles)
	b = appendF32(b, 3, r.HoleRatioThreshold)
	b = appendU64(b, 4, r.MinNodesForReindex)
	b = appendString(b, 5, r.IPCOutputPath)
	return b
}

func (r ContextSubgraphRequest) marshalWire() []byte {
	var b []byte
	b = appendString(b, 1, r.SpaceID)
	b = appendI64(b, 2, r.MinRequiredSeq)
	for _, a := range r.Anchors {
		var ab []byte
		ab = appendU32(ab, 1, a.NodeID)
		ab = appendString(ab, 2, a.ExternalID)
		ab = appendF32(ab, 3, a.Score)
		b = appendMsg(b, 3, ab)
	}
	b = appendF32(b, 4, r.Alpha)
	b = appendF32(b, 5, r.Eps)
	b = appendF32(b, 6, r.DegreePenalty)
	b = appendF32(b, 7, r.ReverseWeightScale)
	b = appendU32(b, 8, r.MaxNodes)
	b = appendU32(b, 9, r.MaxEdges)
	b = appendU32(b, 10, r.MaxHops)
	b = appendBool(b, 11, r.DisableBridgeAnchors)
	b = appendU64(b, 12, r.NodeTypeMask)
	b = appendU64(b, 13, r.EdgeTypeMask)
	b = appendBytes(b, 14, r.RoaringMask)
	b = appendI64(b, 15, r.TimeHalfLifeMs)
	b = appendBool(b, 16, r.HasReferenceTs)
	b = appendI64(b, 17, r.ReferenceTsMs)
	b = appendBool(b, 18, r.HasTimeWindow)
	b = appendI64(b, 19, r.MinTsMs)
	b = appendI64(b, 20, r.MaxTsMs)
	b = appendU32(b, 21, uint32(r.CausalOrder))
	b = appendBool(b, 22, r.HasMaxHopLag)
	b = appendI64(b, 23, r.MaxHopLagMs)
	return b
}

func (r CausalSubgraphRequest) marshalWire() []byte {
	var b []byte
	b = appendString(b, 1, r.SpaceID)
	b = appendI64(b, 2, r.MinRequiredSeq)
	for _, s := range r.Seeds {
		var sb []byte
		sb = appendU32(sb, 1, s.NodeID)
		sb = appendString(sb, 2, s.ExternalID)
		sb = appendBool(sb, 3, s.HasInitialTs)
		sb = appendI64(sb, 4, s.InitialTsMs)
		b = appendMsg(b, 3, sb)
	}
	b = appendU32(b, 4, r.MaxHops)
	b = appendU32(b, 5, r.MaxNodes)
	b = appendU32(b, 6, r.MaxEdges)
	b = appendU32(b, 7, uint32(r.Order))
	b = appendBool(b, 8, r.HasTimeWindow)
	b = appendI64(b, 9, r.MinTsMs)
	b = appendI64(b, 10, r.MaxTsMs)
	b = appendBool(b, 11, r.HasMaxHopLag)
	b = appendI64(b, 12, r.MaxHopLagMs)
	b = appendU64(b, 13, r.NodeTypeMask)
	b = appendU64(b, 14, r.EdgeTypeMask)
	b = appendBytes(b, 15, r.RoaringMask)
	return b
}

func (r *CompactSpaceResult) unmarshalWire(data []byte) error {
	return walkWire(data, func(num protowire.Number, _ protowire.Type, val []byte) error {
		switch num {
		case 1:
			sub, err := readBytes(val)
			if err != nil {
				return err
			}
			return r.Space.unmarshalWire(sub)
		case 2:
			v, err := readVarint(val)
			r.ReindexedHoles = v != 0
			return err
		}
		return nil
	})
}

func (r *ContextSubgraphResponse) unmarshalWire(data []byte) error {
	return walkWire(data, func(num protowire.Number, _ protowire.Type, val []byte) error {
		switch num {
		case 1:
			v, err := readVarint(val)
			r.AppliedSeq = int64(v)
			return err
		case 2:
			sub, err := readBytes(val)
			if err != nil {
				return err
			}
			n, err := unmarshalContextNode(sub)
			if err != nil {
				return err
			}
			r.Nodes = append(r.Nodes, n)
		case 3:
			sub, err := readBytes(val)
			if err != nil {
				return err
			}
			e, err := unmarshalContextEdge(sub)
			if err != nil {
				return err
			}
			r.Edges = append(r.Edges, e)
		}
		return nil
	})
}

func (r *CausalSubgraphResponse) unmarshalWire(data []byte) error {
	return walkWire(data, func(num protowire.Number, _ protowire.Type, val []byte) error {
		switch num {
		case 1:
			v, err := readVarint(val)
			r.AppliedSeq = int64(v)
			return err
		case 2:
			sub, err := readBytes(val)
			if err != nil {
				return err
			}
			n, err := unmarshalCausalNode(sub)
			if err != nil {
				return err
			}
			r.Nodes = append(r.Nodes, n)
		case 3:
			sub, err := readBytes(val)
			if err != nil {
				return err
			}
			e, err := unmarshalContextEdge(sub)
			if err != nil {
				return err
			}
			r.Edges = append(r.Edges, e)
		}
		return nil
	})
}

// ApplyDelta applies an atomic micro-CSR delta batch (upserts, tombstones, node types) and advances
// `spaceID`'s watermark to `req.SeqID`.
func (c *Client) ApplyDelta(ctx context.Context, req ApplyDeltaRequest) (SpaceInfo, error) {
	var out SpaceInfo
	err := c.invokeProto(ctx, "ApplyDelta", req, &out)
	return out, err
}

// SyncSpaceDelta pulls missing `seq_id > applied_seq` rows from PostgreSQL up to `req.MinRequiredSeq`.
func (c *Client) SyncSpaceDelta(ctx context.Context, req SyncSpaceDeltaRequest) (SpaceInfo, error) {
	var out SpaceInfo
	err := c.invokeProto(ctx, "SyncSpaceDelta", req, &out)
	return out, err
}

// CompactSpace merges pending L1 micro-CSR segments into the L0 base CSR (optionally reclaiming `u32` vertex ID holes).
func (c *Client) CompactSpace(ctx context.Context, req CompactSpaceRequest) (CompactSpaceResult, error) {
	var out CompactSpaceResult
	err := c.invokeProto(ctx, "CompactSpace", req, &out)
	return out, err
}

// QueryContextSubgraph extracts a bounded GraphRAG core subgraph (sublinear bidirectional ACL push +
// hub damping + Steiner bridges + Roaring/type masks) after verifying `applied_seq >= req.MinRequiredSeq`.
func (c *Client) QueryContextSubgraph(ctx context.Context, req ContextSubgraphRequest) (ContextSubgraphResponse, error) {
	var out ContextSubgraphResponse
	err := c.invokeProto(ctx, "QueryContextSubgraph", req, &out)
	return out, err
}

// QueryCausalSubgraph extracts a cross-hop monotonic temporal causal subgraph (`t_{k+1} >= t_k` or `>`)
// after verifying `applied_seq >= req.MinRequiredSeq`.
func (c *Client) QueryCausalSubgraph(ctx context.Context, req CausalSubgraphRequest) (CausalSubgraphResponse, error) {
	var out CausalSubgraphResponse
	err := c.invokeProto(ctx, "QueryCausalSubgraph", req, &out)
	return out, err
}
