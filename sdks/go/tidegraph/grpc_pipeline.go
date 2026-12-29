package tidegraph

import (
	"context"
	"google.golang.org/grpc"
	"google.golang.org/protobuf/encoding/protowire"
	"io"
)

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
