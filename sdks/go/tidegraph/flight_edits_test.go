package tidegraph

import (
	"context"
	"errors"
	"testing"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/memory"
	"google.golang.org/grpc/codes"
	grpcstatus "google.golang.org/grpc/status"
)

func verifyRemoteEdgeIDs(t *testing.T, ctx context.Context, addr string, admin, readonly *Client) {
	t.Helper()
	const space = "tenant_go_edges"
	schema := arrow.NewSchema([]arrow.Field{
		{Name: "src", Type: arrow.PrimitiveTypes.Uint32},
		{Name: "dst", Type: arrow.PrimitiveTypes.Uint32},
		{Name: "edge_seq_id", Type: arrow.PrimitiveTypes.Int64},
	}, nil)
	b := array.NewRecordBuilder(memory.DefaultAllocator, schema)
	defer b.Release()
	record := func(id int64) arrow.Record {
		b.Field(0).(*array.Uint32Builder).Append(0)
		b.Field(1).(*array.Uint32Builder).Append(1)
		b.Field(2).(*array.Int64Builder).Append(id)
		return b.NewRecord()
	}
	one, two := record(41), record(42)
	defer one.Release()
	defer two.Release()
	reader := func(rows ...arrow.Record) array.RecordReader {
		r, err := array.NewRecordReader(schema, rows)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	seq := int64(20)
	info, err := admin.PutArrowRecords(ctx, space, ArrowImportOptions{Mode: "full", Directed: true, SeqID: &seq, EdgeSeqIDCol: "edge_seq_id"}, schema, []arrow.Record{one, two})
	if err != nil || info.NumEdges != 2 {
		t.Fatalf("mount: %+v %v", info, err)
	}
	defer admin.UnmountSpace(ctx, space)
	if _, err := readonly.EditSnapshot(ctx, space); grpcstatus.Code(err) != codes.PermissionDenied {
		t.Fatalf("read-only snapshot: %v", err)
	}
	issued, err := admin.CreateToken(ctx, CreateTokenRequest{Name: "edit-test", Role: "write", SpacePatterns: []string{space}})
	if err != nil {
		t.Fatal(err)
	}
	defer admin.RevokeToken(ctx, issued.Info.ID)
	client, err := Dial(ClientConfig{Addr: addr, Token: issued.Token})
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()
	if _, err := client.EditSnapshot(ctx, "tenant_go_space"); grpcstatus.Code(err) != codes.PermissionDenied {
		t.Fatalf("wrong scope: %v", err)
	}
	parent, err := client.EditSnapshot(ctx, space)
	if err != nil || parent.AppliedSeq != 20 || !parent.Directed {
		t.Fatalf("snapshot: %+v %v", parent, err)
	}
	erase := func(c *Client, p EditSnapshot, row arrow.Record) (SpaceInfo, error) {
		r := reader(row)
		defer r.Release()
		return c.RemoveEdgesByID(ctx, p, r, EdgeRemovalOptions{SeqID: p.AppliedSeq + 1, ExpectedRows: 1})
	}
	if _, err := erase(readonly, parent, one); grpcstatus.Code(err) != codes.PermissionDenied {
		t.Fatalf("read-only mutation: %v", err)
	}
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	rows := reader(one)
	defer rows.Release()
	if _, err := client.RemoveEdgesByID(canceled, parent, rows, EdgeRemovalOptions{SeqID: 21, ExpectedRows: 1}); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled edit: %v", err)
	}
	broken := producerFailure{reader(one, two), errors.New("late failure")}
	defer broken.Release()
	if _, err := client.RemoveEdgesByID(ctx, parent, broken, EdgeRemovalOptions{SeqID: 21, ExpectedRows: 2}); !errors.Is(err, broken.err) {
		t.Fatalf("producer error: %v", err)
	}
	if got, err := client.EditSnapshot(ctx, space); err != nil || got != parent {
		t.Fatalf("partial edit: %+v %v", got, err)
	}
	info, err = erase(client, parent, one)
	if err != nil || info.AppliedSeq != 21 || info.NumEdges != 1 || info.LogicalNumEdges != 1 {
		t.Fatalf("remove 41: %+v %v", info, err)
	}
	before, err := client.EditSnapshot(ctx, space)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := admin.CompactSpace(ctx, CompactSpaceRequest{SpaceID: space}); err != nil {
		t.Fatal(err)
	}
	if _, err := erase(client, before, two); grpcstatus.Code(err) != codes.FailedPrecondition {
		t.Fatalf("stale parent: %v", err)
	}
	after, err := client.EditSnapshot(ctx, space)
	if err != nil || before.Revision == after.Revision || before.AppliedSeq != after.AppliedSeq {
		t.Fatalf("same-sequence compaction: %+v %v", after, err)
	}
	info, err = erase(client, after, two)
	if err != nil || info.NumEdges != 0 || info.AppliedSeq != 22 {
		t.Fatalf("remove 42: %+v %v", info, err)
	}
	empty := b.NewRecord()
	defer empty.Release()
	failed := producerFailure{reader(empty), errors.New("late failure on empty batch")}
	defer failed.Release()
	mount := ArrowImportOptions{Mode: "full", EdgeSeqIDCol: "edge_seq_id"}
	if _, err := admin.PutArrowReader(ctx, space, mount, failed, 0); !errors.Is(err, failed.err) {
		t.Fatalf("empty producer error: %v", err)
	}
	if snap, err := client.EditSnapshot(ctx, space); err != nil || snap.AppliedSeq != 22 {
		t.Fatalf("unexpected replacement: %+v %v", snap, err)
	}
	zeroRows := reader(empty)
	defer zeroRows.Release()
	if info, err := admin.PutArrowReader(ctx, space, mount, zeroRows, 0); err != nil || info.NumNodes != 0 || info.NumEdges != 0 || info.AppliedSeq != 0 {
		t.Fatalf("empty mount: %+v %v", info, err)
	}
}
