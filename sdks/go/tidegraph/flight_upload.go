package tidegraph

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/flight"
	"github.com/apache/arrow-go/v18/arrow/ipc"
	"github.com/apache/arrow-go/v18/arrow/memory"
)

// ArrowImportOptions describes an Arrow Flight upload. The server selects storage
// in auto mode. Append only accepts column names, sequence and host limit.
type ArrowImportOptions struct {
	Directed              bool    `json:"directed"`
	Append                bool    `json:"append"`
	SeqID                 *int64  `json:"seq_id,omitempty"`
	Mode                  string  `json:"mode,omitempty"`
	ChunkNodes            *uint64 `json:"chunk_nodes,omitempty"`
	NumNodes              *uint64 `json:"num_nodes_hint,omitempty"`
	HostLimitBytes        *uint64 `json:"host_limit_bytes,omitempty"`
	ScratchLimitBytes     *uint64 `json:"scratch_limit_bytes,omitempty"`
	RetainExtraProperties *bool   `json:"retain_extra_properties,omitempty"`
	SrcCol                string  `json:"src_col,omitempty"`
	DstCol                string  `json:"dst_col,omitempty"`
	WeightCol             string  `json:"weight_col,omitempty"`
	TimestampCol          string  `json:"timestamp_col,omitempty"`
	EdgeTypeCol           string  `json:"edge_type_col,omitempty"`
	EdgeSeqIDCol          string  `json:"edge_seq_id_col,omitempty"`
}

// PutArrowRecords streams pre-built Apache Arrow `RecordBatch`es to `tidegraphd` via `DoPut`
// to mount, replace, or incrementally append edges on `spaceID`.
func (c *Client) PutArrowRecords(
	ctx context.Context,
	spaceID string,
	opts ArrowImportOptions,
	schema *arrow.Schema,
	records []arrow.Record,
) (SpaceInfo, error) {
	if strings.TrimSpace(spaceID) == "" || schema == nil || len(records) == 0 {
		return SpaceInfo{}, ErrInvalidConfig
	}
	var rows uint64
	for _, rec := range records {
		if rec == nil || !schema.Equal(rec.Schema()) || rec.NumRows() < 0 || ^uint64(0)-rows < uint64(rec.NumRows()) {
			return SpaceInfo{}, ErrInvalidConfig
		}
		rows += uint64(rec.NumRows())
	}
	reader, err := array.NewRecordReader(schema, records)
	if err != nil {
		return SpaceInfo{}, err
	}
	defer reader.Release()
	return c.PutArrowReader(ctx, spaceID, opts, reader, rows)
}

// PutArrowReader borrows a forward-only reader. The caller releases it after
// return. expectedRows counts input rows before undirected expansion. An empty
// graph needs a zero-row batch so the server can validate the column layout.
func (c *Client) PutArrowReader(
	ctx context.Context,
	spaceID string,
	opts ArrowImportOptions,
	reader array.RecordReader,
	expectedRows uint64,
) (SpaceInfo, error) {
	if strings.TrimSpace(spaceID) == "" || reader == nil || reader.Schema() == nil {
		return SpaceInfo{}, ErrInvalidConfig
	}
	cmdBytes, err := json.Marshal(struct {
		ArrowImportOptions
		Name         string `json:"name"`
		ExpectedRows uint64 `json:"expected_rows"`
	}{opts, spaceID, expectedRows})
	if err != nil {
		return SpaceInfo{}, err
	}
	info, err := c.putArrow(ctx, spaceID, cmdBytes, reader, expectedRows)
	if err != nil {
		return SpaceInfo{}, err
	}
	if (!opts.Append && info.Directed != opts.Directed) || (opts.SeqID != nil && info.AppliedSeq != *opts.SeqID) {
		return SpaceInfo{}, fmt.Errorf("unexpected graph upload receipt")
	}
	return info, nil
}

// gRPC may signal a rejected upload with EOF on Send. Read its terminal
// status before canceling the stream. Never retry a mutation or replace a
// local reader/encoding failure with a transport error.
func flightSendError[T any](sendErr error, recv func() (T, error)) error {
	if errors.Is(sendErr, io.EOF) {
		if _, remoteErr := recv(); remoteErr != nil && !errors.Is(remoteErr, io.EOF) {
			return remoteErr
		}
	}
	return sendErr
}

func (c *Client) putArrow(
	ctx context.Context, spaceID string, cmdBytes []byte, reader array.RecordReader, expectedRows uint64,
) (SpaceInfo, error) {
	schema := reader.Schema()
	cl, rpcCtx, err := c.authCtx(ctx)
	if err != nil {
		return SpaceInfo{}, err
	}
	rpcCtx, cancel := context.WithCancel(rpcCtx)
	defer cancel()
	putStream, err := cl.DoPut(rpcCtx)
	if err != nil {
		return SpaceInfo{}, err
	}

	writer := flight.NewRecordWriter(putStream, ipc.WithSchema(schema))
	writer.SetFlightDescriptor(&flight.FlightDescriptor{
		Type: flight.DescriptorCMD,
		Cmd:  cmdBytes,
	})
	// Closing the IPC writer does not close the gRPC request. Only signal
	// transport EOF after the producer confirms successful completion.
	abort := func(err error) (SpaceInfo, error) {
		cancel()
		_ = writer.Close()
		return SpaceInfo{}, err
	}
	// A producer may still fail after yielding all expected rows. Keep the
	// completing page alive across Next and never send it on that path.
	remaining := expectedRows
	var last arrow.Record
	for {
		if err := rpcCtx.Err(); err != nil {
			return abort(err)
		}
		if !reader.Next() {
			break
		}
		rec := reader.Record()
		if rec == nil || !schema.Equal(rec.Schema()) || rec.NumRows() < 0 || uint64(rec.NumRows()) > remaining {
			return abort(ErrInvalidConfig)
		}
		remaining -= uint64(rec.NumRows())
		if remaining == 0 {
			if last == nil {
				rec.Retain()
				defer rec.Release()
				last = rec
			}
			continue
		}
		if rec.NumRows() > 0 {
			if err := writer.Write(rec); err != nil {
				return abort(flightSendError(err, putStream.Recv))
			}
		}
	}
	if err := reader.Err(); err != nil {
		return abort(err)
	}
	if last == nil || remaining != 0 {
		return abort(ErrInvalidConfig)
	}
	if err := rpcCtx.Err(); err != nil {
		return abort(err)
	}
	if err := writer.Write(last); err != nil {
		return abort(flightSendError(err, putStream.Recv))
	}
	if err := writer.Close(); err != nil {
		return SpaceInfo{}, flightSendError(err, putStream.Recv)
	}
	if err := putStream.CloseSend(); err != nil {
		return SpaceInfo{}, flightSendError(err, putStream.Recv)
	}

	putRes, err := putStream.Recv()
	if err != nil {
		return SpaceInfo{}, err
	}
	if _, err = putStream.Recv(); err != io.EOF {
		if err == nil {
			err = fmt.Errorf("unexpected extra DoPut response")
		}
		return SpaceInfo{}, err
	}
	var info SpaceInfo
	if err = json.Unmarshal(putRes.GetAppMetadata(), &info); err != nil {
		return SpaceInfo{}, err
	}
	if info.SpaceID != spaceID {
		return SpaceInfo{}, fmt.Errorf("unexpected DoPut graph identity")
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
	return c.PutEdgesWithOptions(ctx, spaceID, edges, ArrowImportOptions{Directed: directed, Append: appendDelta})
}

// PutEdgesWithOptions uses the same upload protocol as PutArrowRecords.
func (c *Client) PutEdgesWithOptions(ctx context.Context, spaceID string, edges []Edge, opts ArrowImportOptions) (SpaceInfo, error) {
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

	return c.PutArrowRecords(ctx, spaceID, opts, schema, []arrow.Record{rec})
}
