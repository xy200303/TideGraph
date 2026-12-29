package tidegraph

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/flight"
	"github.com/apache/arrow-go/v18/arrow/ipc"
	"github.com/apache/arrow-go/v18/arrow/memory"
	"google.golang.org/grpc/metadata"
)

// SBMSnapshot binds labels to the observed graph, including the internal ID
// order. A stale snapshot requires rechecking the labels, not an automatic retry.
type SBMSnapshot struct {
	Graph      string
	NumNodes   uint64
	AppliedSeq int64
	SnapshotID string
}

// SBMSnapshot describes the current immutable graph for a later SBMFit call.
func (c *Client) SBMSnapshot(ctx context.Context, graph string, minRequiredSeq int64) (SBMSnapshot, error) {
	ticket, err := json.Marshal(map[string]any{"op": "sbm_snapshot", "version": 1, "graph": graph, "min_required_seq": minRequiredSeq})
	if err != nil {
		return SBMSnapshot{}, err
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	reader, err := c.QueryRecordReader(ctx, ticket)
	if err != nil {
		return SBMSnapshot{}, err
	}
	defer reader.Release()
	var result SBMSnapshot
	for reader.Next() {
		r := reader.Record()
		if result.SnapshotID != "" || r.NumRows() != 1 || r.NumCols() != 3 {
			return SBMSnapshot{}, fmt.Errorf("invalid SBM snapshot shape")
		}
		for i, key := range []string{"num_nodes", "applied_seq", "snapshot_id"} {
			if r.Schema().Field(i).Name != key || r.Column(i).NullN() != 0 {
				return SBMSnapshot{}, fmt.Errorf("invalid SBM snapshot column %s", key)
			}
		}
		n, nok := r.Column(0).(*array.Uint64)
		seq, sok := r.Column(1).(*array.Int64)
		id, iok := r.Column(2).(*array.String)
		if !nok || !sok || !iok || n.Value(0) > math.MaxUint32 || seq.Value(0) < minRequiredSeq || len(id.Value(0)) != 64 {
			return SBMSnapshot{}, fmt.Errorf("invalid SBM snapshot")
		}
		if _, err := hex.DecodeString(id.Value(0)); err != nil {
			return SBMSnapshot{}, err
		}
		result = SBMSnapshot{Graph: graph, NumNodes: n.Value(0), AppliedSeq: seq.Value(0), SnapshotID: strings.Clone(id.Value(0))}
	}
	if err := reader.Err(); err != nil {
		return SBMSnapshot{}, err
	}
	if result.SnapshotID == "" {
		return SBMSnapshot{}, fmt.Errorf("missing SBM snapshot")
	}
	return result, nil
}

// SBMFit sends bounded Arrow pages on one Flight exchange. No local TG library
// is needed. Use the order of the snapshot for labels. Results are Go-owned.
func (c *Client) SBMFit(ctx context.Context, snapshot SBMSnapshot, labels []uint32, groups uint32, method, engine string) (SBMFitResult, error) {
	return c.sbmFit(ctx, snapshot, labels, groups, method, engine, nil)
}

// SBMFitBatches borrows each validated record for the duration of visit.
// Call Retain and later Release to keep it. Pairs in the returned summary
// is nil. A visitor error cancels the exchange. Publish staged output only
// after the final status and totals have been checked.
func (c *Client) SBMFitBatches(ctx context.Context, snapshot SBMSnapshot, labels []uint32, groups uint32, method, engine string, visit func(arrow.Record) error) (SBMFitResult, error) {
	if visit == nil {
		return SBMFitResult{}, ErrInvalidConfig
	}
	return c.sbmFit(ctx, snapshot, labels, groups, method, engine, visit)
}

func (c *Client) sbmFit(ctx context.Context, snapshot SBMSnapshot, labels []uint32, groups uint32, method, engine string, visit func(arrow.Record) error) (SBMFitResult, error) {
	if uint64(len(labels)) != snapshot.NumNodes || snapshot.NumNodes > math.MaxUint32 || snapshot.Graph == "" || len(snapshot.SnapshotID) != 64 || groups == 0 {
		return SBMFitResult{}, ErrInvalidConfig
	}
	cmd, err := json.Marshal(map[string]any{
		"op": "sbm_fit", "version": 1, "graph": snapshot.Graph, "applied_seq": snapshot.AppliedSeq,
		"snapshot_id": snapshot.SnapshotID, "num_nodes": snapshot.NumNodes, "group_count": groups,
		"method": method, "engine": engine,
	})
	if err != nil {
		return SBMFitResult{}, err
	}
	cl, ctx, err := c.authCtx(ctx)
	if err != nil {
		return SBMFitResult{}, err
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	exchange, err := cl.DoExchange(metadata.AppendToOutgoingContext(ctx, "x-tidegraph-operation", "sbm_fit"))
	if err != nil {
		return SBMFitResult{}, err
	}

	schema := arrow.NewSchema([]arrow.Field{{Name: "node_id", Type: arrow.PrimitiveTypes.Uint32}, {Name: "group_id", Type: arrow.PrimitiveTypes.Uint32}}, nil)
	writer := flight.NewRecordWriter(exchange, ipc.WithSchema(schema))
	// Arrow Go may emit both schema and batch inside the first Write call.
	// Send a dedicated command so the descriptor occurs exactly once.
	if err = exchange.Send(&flight.FlightData{FlightDescriptor: &flight.FlightDescriptor{Type: flight.DescriptorCMD, Cmd: cmd}}); err != nil {
		_ = writer.Close()
		return SBMFitResult{}, err
	}
	for start := 0; start < len(labels); {
		end := start + min(len(labels)-start, 65536)
		if err = writeSBMPage(writer, schema, start, labels[start:end]); err != nil {
			_ = writer.Close()
			// A server rejection during upload may arrive as EOF on Send.
			if err == io.EOF {
				if _, remoteErr := exchange.Recv(); remoteErr != nil {
					return SBMFitResult{}, remoteErr
				}
			}
			return SBMFitResult{}, err
		}
		start = end
	}
	if err = writer.Close(); err != nil {
		return SBMFitResult{}, err
	}
	if err = exchange.CloseSend(); err != nil {
		return SBMFitResult{}, err
	}
	reader, err := flight.NewRecordReader(exchange)
	if err != nil {
		return SBMFitResult{}, err
	}
	defer reader.Release()
	return readSBM(reader, snapshot, groups, method, visit)
}

func writeSBMPage(writer *flight.Writer, schema *arrow.Schema, start int, labels []uint32) error {
	ids := array.NewUint32Builder(memory.DefaultAllocator)
	values := array.NewUint32Builder(memory.DefaultAllocator)
	defer ids.Release()
	defer values.Release()
	ids.Reserve(len(labels))
	values.Reserve(len(labels))
	for i, value := range labels {
		ids.Append(uint32(start + i))
		values.Append(value)
	}
	nodes := ids.NewArray()
	groups := values.NewArray()
	defer nodes.Release()
	defer groups.Release()
	batch := array.NewRecord(schema, []arrow.Array{nodes, groups}, int64(len(labels)))
	defer batch.Release()
	return writer.Write(batch)
}

func readSBM(reader *flight.Reader, snapshot SBMSnapshot, groups uint32, method string, visit func(arrow.Record) error) (SBMFitResult, error) {
	meta := reader.Schema().Metadata().ToMap()
	for key, expected := range map[string]string{
		"op": "sbm_fit", "statistics_version": "1", "snapshot_id": snapshot.SnapshotID,
		"graph": snapshot.Graph, "num_nodes": strconv.FormatUint(snapshot.NumNodes, 10),
		"applied_seq": strconv.FormatInt(snapshot.AppliedSeq, 10), "group_count": strconv.FormatUint(uint64(groups), 10),
	} {
		if meta[key] != expected {
			return SBMFitResult{}, fmt.Errorf("SBM response mismatched %s", key)
		}
	}
	var plan struct {
		Plan struct{ Method, Kernel string }
	}
	if err := json.Unmarshal([]byte(meta["execution"]), &plan); err != nil || plan.Plan.Method != method || plan.Plan.Kernel == "" {
		return SBMFitResult{}, fmt.Errorf("invalid SBM execution metadata")
	}
	result := SBMFitResult{ExecutionJSON: strings.Clone(meta["execution"])}
	var err error
	result.PossibleDyads, err = strconv.ParseUint(meta["possible_dyads"], 10, 64)
	if err != nil {
		return SBMFitResult{}, err
	}
	result.ObservedEdges, err = strconv.ParseUint(meta["observed_edges"], 10, 64)
	if err != nil {
		return SBMFitResult{}, err
	}
	var left, right uint32
	var size, totalNodes, observed, possible uint64
	for reader.Next() {
		r := reader.Record()
		if r.NumCols() != 6 || r.NumRows() < 1 || r.NumRows() > 16384 {
			return SBMFitResult{}, fmt.Errorf("invalid SBM page dimensions")
		}
		for i, key := range []string{"left", "right", "possible_dyads", "observed_edges", "probability", "right_size"} {
			if r.Schema().Field(i).Name != key || i != 4 && r.Column(i).NullN() != 0 {
				return SBMFitResult{}, fmt.Errorf("invalid SBM field %s", key)
			}
		}
		l, lok := r.Column(0).(*array.Uint32)
		h, hok := r.Column(1).(*array.Uint32)
		d, dok := r.Column(2).(*array.Uint64)
		e, eok := r.Column(3).(*array.Uint64)
		p, pok := r.Column(4).(*array.Float64)
		counts, cok := r.Column(5).(*array.Uint64)
		if !lok || !hok || !dok || !eok || !pok || !cok {
			return SBMFitResult{}, fmt.Errorf("invalid SBM pair types")
		}
		for i := 0; i < l.Len(); i++ {
			if left == 0 {
				size = counts.Value(i)
			}
			if right >= groups || l.Value(i) != left || h.Value(i) != right || counts.Value(i) != size || size > snapshot.NumNodes ||
				e.Value(i) > d.Value(i) || p.IsNull(i) != (d.Value(i) == 0) || d.Value(i) > result.PossibleDyads-possible || e.Value(i) > result.ObservedEdges-observed {
				return SBMFitResult{}, fmt.Errorf("invalid SBM pair at (%d, %d)", left, right)
			}
			cell := SBMPair{Left: left, Right: right, PossibleDyads: d.Value(i), ObservedEdges: e.Value(i)}
			if !p.IsNull(i) {
				cell.Probability = p.Value(i)
				if math.IsNaN(cell.Probability) || cell.Probability < 0 || cell.Probability > 1 {
					return SBMFitResult{}, fmt.Errorf("invalid SBM probability")
				}
				cell.HasProbability = true
			}
			if visit == nil {
				result.Pairs = append(result.Pairs, cell)
			}
			possible += cell.PossibleDyads
			observed += cell.ObservedEdges
			if left == right {
				result.GroupSizes = append(result.GroupSizes, size)
				totalNodes += size
				left = 0
				right++
			} else {
				left++
			}
		}
		if visit != nil {
			if err := visit(r); err != nil {
				return SBMFitResult{}, err
			}
		}
	}
	if err := reader.Err(); err != nil {
		return SBMFitResult{}, err
	}
	if right != groups || totalNodes != snapshot.NumNodes || observed != result.ObservedEdges || possible != result.PossibleDyads {
		return SBMFitResult{}, fmt.Errorf("incomplete SBM result")
	}
	return result, nil
}
