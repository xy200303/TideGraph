package tidegraph

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"strings"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/protobuf/encoding/protowire"
)

// HealthStatus is returned by `GET /readyz` (`GET /healthz`) on `tidegraphd`'s unified port.
type HealthStatus struct {
	Status  string `json:"status"`
	Service string `json:"service"`
	Version string `json:"version"`
	Engine  string `json:"engine"`
	Auth    string `json:"auth"`
	Spaces  int    `json:"spaces"`
}

// ServicePingStatus reports capabilities and hosted spaces returned by `TideGraphService.Ping`.
type ServicePingStatus struct {
	Status         string
	Version        string
	Engine         string
	Spaces         []string
	HasPostgres    bool
	HasRedb        bool
	HasObjectStore bool
	HasMetaStore   bool
}

// SpaceInfo describes a multi-tenant MVCC graph space hosted in `tidegraphd`.
type SpaceInfo struct {
	SpaceID             string `json:"space_id"`
	NumNodes            uint64 `json:"num_nodes"`
	NumEdges            uint64 `json:"num_edges"`
	LogicalNumEdges     uint64 `json:"logical_num_edges"`
	NumSelfLoops        uint64 `json:"num_self_loops"`
	PendingSegments     uint64 `json:"pending_segments"`
	PendingDeltaEntries uint64 `json:"pending_delta_entries"`
	AppliedSeq          int64  `json:"applied_seq"`
	Directed            bool   `json:"directed"`
	Hibernated          bool   `json:"hibernated"`
	HasPGSync           bool   `json:"has_pg_sync"`
	ResidentBytes       uint64 `json:"resident_bytes"`
	DiskScanned         bool   `json:"disk_scanned"`
}

// CreateTokenRequest mints a scoped `tg_<8hex_id>_<32hex_secret>` API key via `TideGraphService.CreateToken`
// (requires the primary Master Token `TIDEGRAPH_TOKEN`).
type CreateTokenRequest struct {
	Name          string
	Role          string   // "read", "write", or "admin"
	SpacePatterns []string // glob scopes such as []string{"tenant_a:*"} or []string{"acme:cmdb", "shared:*"}
	TTLSec        uint64   // 0 = never expires
}

// TokenInfo describes a registered scoped API token (`tg_<id>_••••`) without exposing its secret.
type TokenInfo struct {
	ID            string   `json:"id"`
	Name          string   `json:"name"`
	TokenPreview  string   `json:"token_preview"`
	Role          string   `json:"role"`
	SpacePatterns []string `json:"space_patterns"`
	CreatedAtMs   int64    `json:"created_at_ms"`
	HasExpiry     bool     `json:"has_expiry"`
	ExpiresAtMs   int64    `json:"expires_at_ms"`
}

// IssuedToken holds the one-time raw `tg_<8hex_id>_<32hex_secret>` credential and its persisted metadata.
type IssuedToken struct {
	Token string    `json:"token"`
	Info  TokenInfo `json:"info"`
}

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

// MountSpaceRequest mounts or replaces a multi-tenant graph space in `tidegraphd`.
type MountSpaceRequest struct {
	SpaceID              string
	Format               string // "empty", "edges", "csv", "graphar", "graphar_uri", "ipc", "pg"
	Path                 string
	DSN                  string
	Query                string
	Directed             bool
	AppliedSeq           int64
	PGDeltaQueryTemplate string
	InlineEdges          []DeltaEdge
	NodeKeys             []string
	NodeTypes            []NodeTypeEntry
	DirectNodeIDs        bool
	NumNodesHint         uint64
	Mode                 string // CSV, GraphAr, IPC or PostgreSQL. Empty selects auto.
	TimestampCol         string
	ChunkNodes           uint64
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

// ContextNode describes a selected vertex in a GraphRAG `ContextSubgraphResponse`.
type ContextNode struct {
	NodeID      uint32
	ExternalID  string
	NodeType    uint32
	AnchorScore float32
	PPRScore    float32
	FusedScore  float32
	Hop         uint32
	IsAnchor    bool
	IsBridge    bool
}

// ContextEdge describes a selected provenance-preserving edge in a `ContextSubgraphResponse` or `CausalSubgraphResponse`.
type ContextEdge struct {
	Src           uint32
	Dst           uint32
	Weight        float32
	EdgeType      uint32
	EdgeSeqID     int64
	HasTimestamp  bool
	TimestampMs   int64
	IsBridge      bool
	SrcExternalID string
	DstExternalID string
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

// CausalNode describes a causally reachable vertex with its earliest valid arrival timestamp.
type CausalNode struct {
	NodeID               uint32
	ExternalID           string
	NodeType             uint32
	Hop                  uint32
	HasEarliestArrivalTs bool
	EarliestArrivalTsMs  int64
	PathScore            float32
}

// CausalSubgraphResponse holds the watermark-verified monotonic temporal causal subgraph.
type CausalSubgraphResponse struct {
	AppliedSeq int64
	Nodes      []CausalNode
	Edges      []ContextEdge
}

// RunPGPipelineRequest triggers a single-flight Zero-ETL PostgreSQL graph build & analytics pipeline on `tidegraphd`.
type RunPGPipelineRequest struct {
	SpaceID              string
	DSN                  string
	EdgesQuery           string
	VectorsQuery         string
	KNNTopK              uint32
	KNNThreshold         float32
	RunPageRank          bool
	PageRankAlpha        float32
	RunLeiden            bool
	LeidenResolution     float32
	ScoresOutTable       string
	CommunitiesOutTable  string
	KNNEdgesOutTable     string
	AppliedSeq           int64
	PGDeltaQueryTemplate string
	Directed             bool
	Engine               string
	StageDelayMs         uint32
}

// PipelineProgress is streamed after each stage of [Client.RunPGPipeline].
type PipelineProgress struct {
	Stage          string
	Percent        uint32
	Message        string
	NumNodes       uint64
	NumEdges       uint64
	NumCommunities uint32
	Modularity     float64
	Done           bool
}

// ============================================================================
// PROTOBUF V3 WIRE CODEC (`application/grpc+proto`, ZERO EXTERNAL `protoc` DEP)
// ============================================================================

type protoWireMarshal interface {
	marshalWire() []byte
}

type protoWireUnmarshal interface {
	unmarshalWire([]byte) error
}

type tgProtoCodec struct{}

func (tgProtoCodec) Name() string { return "proto" }

func (tgProtoCodec) Marshal(v any) ([]byte, error) {
	if v == nil {
		return nil, nil
	}
	m, ok := v.(protoWireMarshal)
	if !ok {
		return nil, fmt.Errorf("tidegraph grpc: %T does not implement protoWireMarshal", v)
	}
	return m.marshalWire(), nil
}

func (tgProtoCodec) Unmarshal(data []byte, v any) error {
	u, ok := v.(protoWireUnmarshal)
	if !ok {
		return fmt.Errorf("tidegraph grpc: %T does not implement protoWireUnmarshal", v)
	}
	return u.unmarshalWire(data)
}

func appendString(b []byte, num protowire.Number, v string) []byte {
	if v == "" {
		return b
	}
	b = protowire.AppendTag(b, num, protowire.BytesType)
	return protowire.AppendString(b, v)
}

func appendBytes(b []byte, num protowire.Number, v []byte) []byte {
	if len(v) == 0 {
		return b
	}
	b = protowire.AppendTag(b, num, protowire.BytesType)
	return protowire.AppendBytes(b, v)
}

func appendBool(b []byte, num protowire.Number, v bool) []byte {
	if !v {
		return b
	}
	b = protowire.AppendTag(b, num, protowire.VarintType)
	return protowire.AppendVarint(b, 1)
}

func appendU32(b []byte, num protowire.Number, v uint32) []byte {
	if v == 0 {
		return b
	}
	b = protowire.AppendTag(b, num, protowire.VarintType)
	return protowire.AppendVarint(b, uint64(v))
}

func appendU64(b []byte, num protowire.Number, v uint64) []byte {
	if v == 0 {
		return b
	}
	b = protowire.AppendTag(b, num, protowire.VarintType)
	return protowire.AppendVarint(b, v)
}

func appendI64(b []byte, num protowire.Number, v int64) []byte {
	if v == 0 {
		return b
	}
	b = protowire.AppendTag(b, num, protowire.VarintType)
	return protowire.AppendVarint(b, uint64(v))
}

func appendF32(b []byte, num protowire.Number, v float32) []byte {
	if v == 0 {
		return b
	}
	b = protowire.AppendTag(b, num, protowire.Fixed32Type)
	return protowire.AppendFixed32(b, math.Float32bits(v))
}

func appendMsg(b []byte, num protowire.Number, sub []byte) []byte {
	b = protowire.AppendTag(b, num, protowire.BytesType)
	return protowire.AppendBytes(b, sub)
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

type emptyWireReq struct{}

func (emptyWireReq) marshalWire() []byte { return nil }

type spaceIDWireReq struct {
	spaceID        string
	minRequiredSeq int64
}

func (r spaceIDWireReq) marshalWire() []byte {
	var b []byte
	b = appendString(b, 1, r.spaceID)
	b = appendI64(b, 2, r.minRequiredSeq)
	return b
}

func (r MountSpaceRequest) marshalWire() []byte {
	var b []byte
	b = appendString(b, 1, r.SpaceID)
	b = appendString(b, 2, r.Format)
	b = appendString(b, 3, r.Path)
	b = appendString(b, 4, r.DSN)
	b = appendString(b, 5, r.Query)
	b = appendBool(b, 6, r.Directed)
	b = appendI64(b, 7, r.AppliedSeq)
	b = appendString(b, 8, r.PGDeltaQueryTemplate)
	for _, e := range r.InlineEdges {
		b = appendMsg(b, 9, marshalDeltaEdge(e))
	}
	for _, k := range r.NodeKeys {
		b = protowire.AppendTag(b, 10, protowire.BytesType)
		b = protowire.AppendString(b, k)
	}
	for _, nt := range r.NodeTypes {
		b = appendMsg(b, 11, marshalNodeTypeEntry(nt))
	}
	b = appendBool(b, 12, r.DirectNodeIDs)
	b = appendU64(b, 13, r.NumNodesHint)
	b = appendString(b, 14, r.Mode)
	b = appendString(b, 15, r.TimestampCol)
	b = appendU64(b, 16, r.ChunkNodes)
	return b
}

type internNodesWireReq struct {
	spaceID string
	keys    []string
}

func (r internNodesWireReq) marshalWire() []byte {
	var b []byte
	b = appendString(b, 1, r.spaceID)
	for _, k := range r.keys {
		b = protowire.AppendTag(b, 2, protowire.BytesType)
		b = protowire.AppendString(b, k)
	}
	return b
}

type resolveNodesWireReq struct {
	spaceID string
	ids     []uint32
}

func (r resolveNodesWireReq) marshalWire() []byte {
	var b []byte
	b = appendString(b, 1, r.spaceID)
	if len(r.ids) > 0 {
		var packed []byte
		for _, id := range r.ids {
			packed = protowire.AppendVarint(packed, uint64(id))
		}
		b = protowire.AppendTag(b, 2, protowire.BytesType)
		b = protowire.AppendBytes(b, packed)
	}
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

func (r RunPGPipelineRequest) marshalWire() []byte {
	var b []byte
	b = appendString(b, 1, r.SpaceID)
	b = appendString(b, 2, r.DSN)
	b = appendString(b, 3, r.EdgesQuery)
	b = appendString(b, 4, r.VectorsQuery)
	b = appendU32(b, 5, r.KNNTopK)
	b = appendF32(b, 6, r.KNNThreshold)
	b = appendBool(b, 7, r.RunPageRank)
	b = appendF32(b, 8, r.PageRankAlpha)
	b = appendBool(b, 9, r.RunLeiden)
	b = appendF32(b, 10, r.LeidenResolution)
	b = appendString(b, 11, r.ScoresOutTable)
	b = appendString(b, 12, r.CommunitiesOutTable)
	b = appendString(b, 13, r.KNNEdgesOutTable)
	b = appendI64(b, 14, r.AppliedSeq)
	b = appendString(b, 15, r.PGDeltaQueryTemplate)
	b = appendBool(b, 16, r.Directed)
	b = appendString(b, 17, r.Engine)
	b = appendU32(b, 18, r.StageDelayMs)
	return b
}

func (r CreateTokenRequest) marshalWire() []byte {
	var b []byte
	b = appendString(b, 1, r.Name)
	b = appendString(b, 2, r.Role)
	for _, pat := range r.SpacePatterns {
		b = protowire.AppendTag(b, 3, protowire.BytesType)
		b = protowire.AppendString(b, pat)
	}
	b = appendU64(b, 4, r.TTLSec)
	return b
}

type revokeTokenWireReq struct {
	tokenID string
}

func (r revokeTokenWireReq) marshalWire() []byte {
	var b []byte
	return appendString(b, 1, r.tokenID)
}

func walkWire(data []byte, visit func(num protowire.Number, typ protowire.Type, val []byte) error) error {
	for len(data) > 0 {
		num, typ, tagLen := protowire.ConsumeTag(data)
		if tagLen < 0 {
			return protowire.ParseError(tagLen)
		}
		data = data[tagLen:]
		valLen := protowire.ConsumeFieldValue(num, typ, data)
		if valLen < 0 {
			return protowire.ParseError(valLen)
		}
		if err := visit(num, typ, data[:valLen]); err != nil {
			return err
		}
		data = data[valLen:]
	}
	return nil
}

func readVarint(val []byte) (uint64, error) {
	v, n := protowire.ConsumeVarint(val)
	if n < 0 {
		return 0, protowire.ParseError(n)
	}
	return v, nil
}

func readBytes(val []byte) ([]byte, error) {
	v, n := protowire.ConsumeBytes(val)
	if n < 0 {
		return nil, protowire.ParseError(n)
	}
	return v, nil
}

func readString(val []byte) (string, error) {
	b, err := readBytes(val)
	if err != nil {
		return "", err
	}
	return string(b), nil
}

func readF32(val []byte) (float32, error) {
	v, n := protowire.ConsumeFixed32(val)
	if n < 0 {
		return 0, protowire.ParseError(n)
	}
	return math.Float32frombits(v), nil
}

func readF64(val []byte) (float64, error) {
	v, n := protowire.ConsumeFixed64(val)
	if n < 0 {
		return 0, protowire.ParseError(n)
	}
	return math.Float64frombits(v), nil
}

func (s *ServicePingStatus) unmarshalWire(data []byte) error {
	return walkWire(data, func(num protowire.Number, _ protowire.Type, val []byte) error {
		switch num {
		case 1:
			v, err := readString(val)
			s.Status = v
			return err
		case 2:
			v, err := readString(val)
			s.Version = v
			return err
		case 3:
			v, err := readString(val)
			s.Engine = v
			return err
		case 4:
			v, err := readString(val)
			if err != nil {
				return err
			}
			s.Spaces = append(s.Spaces, v)
		case 5:
			v, err := readVarint(val)
			s.HasPostgres = v != 0
			return err
		case 6:
			v, err := readVarint(val)
			s.HasRedb = v != 0
			return err
		case 7:
			v, err := readVarint(val)
			s.HasObjectStore = v != 0
			return err
		case 8:
			v, err := readVarint(val)
			s.HasMetaStore = v != 0
			return err
		}
		return nil
	})
}

func (s *SpaceInfo) unmarshalWire(data []byte) error {
	return walkWire(data, func(num protowire.Number, _ protowire.Type, val []byte) error {
		switch num {
		case 1:
			v, err := readString(val)
			s.SpaceID = v
			return err
		case 2:
			v, err := readVarint(val)
			s.NumNodes = v
			return err
		case 3:
			v, err := readVarint(val)
			s.NumEdges = v
			return err
		case 4:
			v, err := readVarint(val)
			s.PendingSegments = v
			return err
		case 5:
			v, err := readVarint(val)
			s.PendingDeltaEntries = v
			return err
		case 6:
			v, err := readVarint(val)
			s.AppliedSeq = int64(v)
			return err
		case 7:
			v, err := readVarint(val)
			s.Directed = v != 0
			return err
		case 8:
			v, err := readVarint(val)
			s.Hibernated = v != 0
			return err
		case 9:
			v, err := readVarint(val)
			s.HasPGSync = v != 0
			return err
		case 10:
			v, err := readVarint(val)
			s.ResidentBytes = v
			return err
		case 11:
			v, err := readVarint(val)
			s.DiskScanned = v != 0
			return err
		case 12:
			v, err := readVarint(val)
			s.LogicalNumEdges = v
			return err
		case 13:
			v, err := readVarint(val)
			s.NumSelfLoops = v
			return err
		}
		return nil
	})
}

func (t *TokenInfo) unmarshalWire(data []byte) error {
	return walkWire(data, func(num protowire.Number, _ protowire.Type, val []byte) error {
		switch num {
		case 1:
			v, err := readString(val)
			t.ID = v
			return err
		case 2:
			v, err := readString(val)
			t.Name = v
			return err
		case 3:
			v, err := readString(val)
			t.TokenPreview = v
			return err
		case 4:
			v, err := readString(val)
			t.Role = v
			return err
		case 5:
			v, err := readString(val)
			if err != nil {
				return err
			}
			t.SpacePatterns = append(t.SpacePatterns, v)
		case 6:
			v, err := readVarint(val)
			t.CreatedAtMs = int64(v)
			return err
		case 7:
			v, err := readVarint(val)
			t.HasExpiry = v != 0
			return err
		case 8:
			v, err := readVarint(val)
			t.ExpiresAtMs = int64(v)
			return err
		}
		return nil
	})
}

func (r *IssuedToken) unmarshalWire(data []byte) error {
	return walkWire(data, func(num protowire.Number, _ protowire.Type, val []byte) error {
		switch num {
		case 1:
			v, err := readString(val)
			r.Token = v
			return err
		case 2:
			sub, err := readBytes(val)
			if err != nil {
				return err
			}
			return r.Info.unmarshalWire(sub)
		}
		return nil
	})
}

type listTokensWireResp struct {
	tokens []TokenInfo
}

func (r *listTokensWireResp) unmarshalWire(data []byte) error {
	return walkWire(data, func(num protowire.Number, _ protowire.Type, val []byte) error {
		if num == 1 {
			sub, err := readBytes(val)
			if err != nil {
				return err
			}
			var info TokenInfo
			if err := info.unmarshalWire(sub); err != nil {
				return err
			}
			r.tokens = append(r.tokens, info)
		}
		return nil
	})
}

type boolFlagWireResp struct {
	spaceID string
	flag    bool
}

func (r *boolFlagWireResp) unmarshalWire(data []byte) error {
	return walkWire(data, func(num protowire.Number, _ protowire.Type, val []byte) error {
		switch num {
		case 1:
			v, err := readString(val)
			r.spaceID = v
			return err
		case 2:
			v, err := readVarint(val)
			r.flag = v != 0
			return err
		}
		return nil
	})
}

type listSpacesWireResp struct {
	spaces []SpaceInfo
}

func (r *listSpacesWireResp) unmarshalWire(data []byte) error {
	return walkWire(data, func(num protowire.Number, _ protowire.Type, val []byte) error {
		if num == 1 {
			sub, err := readBytes(val)
			if err != nil {
				return err
			}
			var info SpaceInfo
			if err := info.unmarshalWire(sub); err != nil {
				return err
			}
			r.spaces = append(r.spaces, info)
		}
		return nil
	})
}

type internNodesWireResp struct {
	ids []uint32
}

func (r *internNodesWireResp) unmarshalWire(data []byte) error {
	return walkWire(data, func(num protowire.Number, typ protowire.Type, val []byte) error {
		if num != 1 {
			return nil
		}
		if typ == protowire.BytesType {
			packed, err := readBytes(val)
			if err != nil {
				return err
			}
			for len(packed) > 0 {
				v, n := protowire.ConsumeVarint(packed)
				if n < 0 {
					return protowire.ParseError(n)
				}
				r.ids = append(r.ids, uint32(v))
				packed = packed[n:]
			}
			return nil
		}
		v, err := readVarint(val)
		if err != nil {
			return err
		}
		r.ids = append(r.ids, uint32(v))
		return nil
	})
}

type resolveNodesWireResp struct {
	keys []string
}

func (r *resolveNodesWireResp) unmarshalWire(data []byte) error {
	return walkWire(data, func(num protowire.Number, _ protowire.Type, val []byte) error {
		if num != 1 {
			return nil
		}
		s, err := readString(val)
		if err != nil {
			return err
		}
		r.keys = append(r.keys, s)
		return nil
	})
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

func unmarshalContextNode(data []byte) (ContextNode, error) {
	var n ContextNode
	err := walkWire(data, func(num protowire.Number, _ protowire.Type, val []byte) error {
		var err error
		switch num {
		case 1:
			var v uint64
			v, err = readVarint(val)
			n.NodeID = uint32(v)
		case 2:
			n.ExternalID, err = readString(val)
		case 3:
			var v uint64
			v, err = readVarint(val)
			n.NodeType = uint32(v)
		case 4:
			n.AnchorScore, err = readF32(val)
		case 5:
			n.PPRScore, err = readF32(val)
		case 6:
			n.FusedScore, err = readF32(val)
		case 7:
			var v uint64
			v, err = readVarint(val)
			n.Hop = uint32(v)
		case 8:
			var v uint64
			v, err = readVarint(val)
			n.IsAnchor = v != 0
		case 9:
			var v uint64
			v, err = readVarint(val)
			n.IsBridge = v != 0
		}
		return err
	})
	return n, err
}

func unmarshalContextEdge(data []byte) (ContextEdge, error) {
	var e ContextEdge
	err := walkWire(data, func(num protowire.Number, _ protowire.Type, val []byte) error {
		var err error
		switch num {
		case 1:
			var v uint64
			v, err = readVarint(val)
			e.Src = uint32(v)
		case 2:
			var v uint64
			v, err = readVarint(val)
			e.Dst = uint32(v)
		case 3:
			e.Weight, err = readF32(val)
		case 4:
			var v uint64
			v, err = readVarint(val)
			e.EdgeType = uint32(v)
		case 5:
			var v uint64
			v, err = readVarint(val)
			e.EdgeSeqID = int64(v)
		case 6:
			var v uint64
			v, err = readVarint(val)
			e.HasTimestamp = v != 0
		case 7:
			var v uint64
			v, err = readVarint(val)
			e.TimestampMs = int64(v)
		case 8:
			var v uint64
			v, err = readVarint(val)
			e.IsBridge = v != 0
		case 9:
			e.SrcExternalID, err = readString(val)
		case 10:
			e.DstExternalID, err = readString(val)
		}
		return err
	})
	return e, err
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

func unmarshalCausalNode(data []byte) (CausalNode, error) {
	var n CausalNode
	err := walkWire(data, func(num protowire.Number, _ protowire.Type, val []byte) error {
		var err error
		switch num {
		case 1:
			var v uint64
			v, err = readVarint(val)
			n.NodeID = uint32(v)
		case 2:
			n.ExternalID, err = readString(val)
		case 3:
			var v uint64
			v, err = readVarint(val)
			n.NodeType = uint32(v)
		case 4:
			var v uint64
			v, err = readVarint(val)
			n.Hop = uint32(v)
		case 5:
			var v uint64
			v, err = readVarint(val)
			n.HasEarliestArrivalTs = v != 0
		case 6:
			var v uint64
			v, err = readVarint(val)
			n.EarliestArrivalTsMs = int64(v)
		case 7:
			n.PathScore, err = readF32(val)
		}
		return err
	})
	return n, err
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

func (p *PipelineProgress) unmarshalWire(data []byte) error {
	*p = PipelineProgress{}
	return walkWire(data, func(num protowire.Number, _ protowire.Type, val []byte) error {
		var err error
		switch num {
		case 1:
			p.Stage, err = readString(val)
		case 2:
			var v uint64
			v, err = readVarint(val)
			p.Percent = uint32(v)
		case 3:
			p.Message, err = readString(val)
		case 4:
			p.NumNodes, err = readVarint(val)
		case 5:
			p.NumEdges, err = readVarint(val)
		case 6:
			var v uint64
			v, err = readVarint(val)
			p.NumCommunities = uint32(v)
		case 7:
			p.Modularity, err = readF64(val)
		case 8:
			var v uint64
			v, err = readVarint(val)
			p.Done = v != 0
		}
		return err
	})
}

// ============================================================================
// STRONGLY-TYPED `tidegraph.v1.TideGraphService` CLIENT METHODS ON Client
// ============================================================================

const tideGraphSvcPrefix = "/tidegraph.v1.TideGraphService/"

func (c *Client) invokeProto(ctx context.Context, method string, req protoWireMarshal, resp protoWireUnmarshal) error {
	conn, rpcCtx, err := c.grpcConnCtx(ctx)
	if err != nil {
		return err
	}
	return conn.Invoke(rpcCtx, tideGraphSvcPrefix+method, req, resp, grpc.ForceCodec(tgProtoCodec{}))
}

// Healthz queries the co-hosted HTTP/1.1 `GET /readyz` probe on `tidegraphd`'s unified port.
func (c *Client) Healthz(ctx context.Context) (HealthStatus, error) {
	c.mu.RLock()
	closed := c.closed
	addr := c.addr
	c.mu.RUnlock()
	if closed {
		return HealthStatus{}, ErrClosedHandle
	}
	url := "http://" + addr + "/readyz"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return HealthStatus{}, err
	}
	httpClient := &http.Client{Timeout: 5 * time.Second}
	resp, err := httpClient.Do(req)
	if err != nil {
		return HealthStatus{}, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return HealthStatus{}, err
	}
	if resp.StatusCode != http.StatusOK {
		return HealthStatus{}, fmt.Errorf("tidegraph readyz HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}
	var out HealthStatus
	if err := json.Unmarshal(body, &out); err != nil {
		return HealthStatus{}, err
	}
	return out, nil
}

// Metrics fetches the co-hosted Prometheus text exposition endpoint (`GET /metrics`) on `tidegraphd`'s unified port.
func (c *Client) Metrics(ctx context.Context) (string, error) {
	c.mu.RLock()
	closed := c.closed
	addr := c.addr
	c.mu.RUnlock()
	if closed {
		return "", ErrClosedHandle
	}
	url := "http://" + addr + "/metrics"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return "", err
	}
	httpClient := &http.Client{Timeout: 5 * time.Second}
	resp, err := httpClient.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("tidegraph metrics HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}
	return string(body), nil
}

// CreateToken mints a new scoped `tg_<8hex_id>_<32hex_secret>` API token online without restarting `tidegraphd`
// (requires Master Token `TIDEGRAPH_TOKEN`). The raw `IssuedToken.Token` is returned only once.
func (c *Client) CreateToken(ctx context.Context, req CreateTokenRequest) (IssuedToken, error) {
	var out IssuedToken
	err := c.invokeProto(ctx, "CreateToken", req, &out)
	return out, err
}

// ListTokens lists metadata for all registered scoped `tg_...` API tokens (requires Master Token `TIDEGRAPH_TOKEN`).
func (c *Client) ListTokens(ctx context.Context) ([]TokenInfo, error) {
	var out listTokensWireResp
	err := c.invokeProto(ctx, "ListTokens", emptyWireReq{}, &out)
	return out.tokens, err
}

// RevokeToken immediately revokes a scoped API token by its 8-hex ID or `tg_<id>` prefix
// (requires Master Token `TIDEGRAPH_TOKEN`).
func (c *Client) RevokeToken(ctx context.Context, tokenID string) (bool, error) {
	var out boolFlagWireResp
	err := c.invokeProto(ctx, "RevokeToken", revokeTokenWireReq{tokenID: tokenID}, &out)
	return out.flag, err
}

// PingService invokes `TideGraphService.Ping` over Protobuf gRPC.
func (c *Client) PingService(ctx context.Context) (ServicePingStatus, error) {
	var out ServicePingStatus
	err := c.invokeProto(ctx, "Ping", emptyWireReq{}, &out)
	return out, err
}

// MountSpace mounts or replaces a multi-tenant MVCC graph space in `tidegraphd`.
func (c *Client) MountSpace(ctx context.Context, req MountSpaceRequest) (SpaceInfo, error) {
	var out SpaceInfo
	err := c.invokeProto(ctx, "MountSpace", req, &out)
	return out, err
}

// UnmountSpace unloads a mounted graph space and frees its memory / cached segments.
func (c *Client) UnmountSpace(ctx context.Context, spaceID string) (bool, error) {
	var out boolFlagWireResp
	err := c.invokeProto(ctx, "UnmountSpace", spaceIDWireReq{spaceID: spaceID}, &out)
	return out.flag, err
}

// GetSpace returns metadata and current watermark for `spaceID`, ensuring `applied_seq >= minRequiredSeq`
// via Read-Your-Writes catch-up when `minRequiredSeq > 0`.
func (c *Client) GetSpace(ctx context.Context, spaceID string, minRequiredSeq int64) (SpaceInfo, error) {
	var out SpaceInfo
	err := c.invokeProto(ctx, "GetSpace", spaceIDWireReq{spaceID: spaceID, minRequiredSeq: minRequiredSeq}, &out)
	return out, err
}

// ListSpaces lists all multi-tenant graph spaces currently managed by `tidegraphd`.
func (c *Client) ListSpaces(ctx context.Context) ([]SpaceInfo, error) {
	var out listSpacesWireResp
	err := c.invokeProto(ctx, "ListSpaces", emptyWireReq{}, &out)
	return out.spaces, err
}

// HibernateSpace flushes `spaceID` to a 64B-aligned Arrow IPC snapshot on disk and releases RAM
// until the next read or write transparently `mmap`-wakes it.
func (c *Client) HibernateSpace(ctx context.Context, spaceID string) (bool, error) {
	var out boolFlagWireResp
	err := c.invokeProto(ctx, "HibernateSpace", spaceIDWireReq{spaceID: spaceID}, &out)
	return out.flag, err
}

// InternSpaceNodes interns external string/UUIDv7 vertex keys into `spaceID`'s persistent `u32` dictionary.
func (c *Client) InternSpaceNodes(ctx context.Context, spaceID string, keys []string) ([]uint32, error) {
	var out internNodesWireResp
	err := c.invokeProto(ctx, "InternSpaceNodes", internNodesWireReq{spaceID: spaceID, keys: keys}, &out)
	return out.ids, err
}

// ResolveSpaceNodes batch-resolves dense `u32` vertex IDs back to their external string/UUIDv7 keys
// in `O(len(ids))` without scanning the full space dictionary. Unmapped IDs return `""`.
func (c *Client) ResolveSpaceNodes(ctx context.Context, spaceID string, ids []uint32) ([]string, error) {
	var out resolveNodesWireResp
	err := c.invokeProto(ctx, "ResolveSpaceNodes", resolveNodesWireReq{spaceID: spaceID, ids: ids}, &out)
	return out.keys, err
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

// RunPGPipeline executes a single-flight Zero-ETL PostgreSQL graph build & analytics pipeline on `tidegraphd`,
// invoking `onProgress` (when non-nil) for each streamed stage and returning the final stage snapshot.
// Cancelling `ctx` aborts the in-flight pipeline at the next stage boundary and releases the per-space lock.
func (c *Client) RunPGPipeline(
	ctx context.Context,
	req RunPGPipelineRequest,
	onProgress func(PipelineProgress),
) (PipelineProgress, error) {
	conn, rpcCtx, err := c.grpcConnCtx(ctx)
	if err != nil {
		return PipelineProgress{}, err
	}
	desc := &grpc.StreamDesc{
		StreamName:    "RunPGPipeline",
		ServerStreams: true,
	}
	stream, err := conn.NewStream(rpcCtx, desc, tideGraphSvcPrefix+"RunPGPipeline", grpc.ForceCodec(tgProtoCodec{}))
	if err != nil {
		return PipelineProgress{}, err
	}
	if err := stream.SendMsg(req); err != nil {
		return PipelineProgress{}, err
	}
	if err := stream.CloseSend(); err != nil {
		return PipelineProgress{}, err
	}
	var last PipelineProgress
	for {
		var msg PipelineProgress
		err := stream.RecvMsg(&msg)
		if err == io.EOF {
			return last, nil
		}
		if err != nil {
			return last, err
		}
		last = msg
		if onProgress != nil {
			onProgress(msg)
		}
	}
}
