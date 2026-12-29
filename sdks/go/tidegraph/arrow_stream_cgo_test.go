//go:build tidegraph_cgo && cgo

package tidegraph

import (
	"context"
	"path/filepath"
	"runtime"
	"testing"
	"unsafe"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/cdata"
	"github.com/apache/arrow-go/v18/arrow/memory"
)

func TestImportArrowStream(t *testing.T) {
	schema := arrow.NewSchema([]arrow.Field{
		{Name: "src", Type: arrow.PrimitiveTypes.Uint32},
		{Name: "dst", Type: arrow.PrimitiveTypes.Uint32},
	}, nil)
	reader, err := array.NewRecordReader(schema, nil)
	if err != nil {
		t.Fatal(err)
	}
	// No Go-owned value buffers cross the boundary. The C stream owns the
	// reader, including the callbacks for a schema-only input.
	var stream cdata.CArrowArrayStream
	cdata.ExportRecordReader(reader, &stream)
	opts := ArrowEdgeOptions{NumNodesHint: 17, Mode: "full"}
	ctx := context.Background()
	graph, err := ImportArrowStream(ctx, unsafe.Pointer(&stream), opts)
	if err != nil {
		t.Fatal(err)
	}
	defer graph.Close()
	if graph.NumNodes() != 17 || graph.NumEdges() != 0 {
		t.Fatalf("unexpected empty stream: %d nodes, %d entries", graph.NumNodes(), graph.NumEdges())
	}
	if _, err := ImportArrowStream(ctx, unsafe.Pointer(&stream), opts); err == nil {
		t.Fatal("accepted a consumed stream")
	}
}

// Pass the same three primitive columns through import and deletion. The
// caller owns the schema. Rust must consume the array even on a missing ID.
func withEdgeIDs(t *testing.T, ids []int64, call func(unsafe.Pointer, unsafe.Pointer) error) error {
	t.Helper()
	var pinned runtime.Pinner
	defer pinned.Unpin()
	var batch cdata.CArrowArray
	var schema cdata.CArrowSchema
	defer cdata.ReleaseCArrowSchema(&schema)
	defer cdata.ReleaseCArrowArray(&batch)
	alloc := memory.NewCheckedAllocator(memory.DefaultAllocator)
	// Check the Rust release before the fallback release above.
	defer alloc.AssertSize(t, 0)
	builder := array.NewRecordBuilder(alloc, arrow.NewSchema([]arrow.Field{
		{Name: "src", Type: arrow.PrimitiveTypes.Uint32},
		{Name: "dst", Type: arrow.PrimitiveTypes.Uint32},
		{Name: "edge_seq_id", Type: arrow.PrimitiveTypes.Int64},
	}, nil))
	defer builder.Release()
	for _, id := range ids {
		builder.Field(0).(*array.Uint32Builder).Append(0)
		builder.Field(1).(*array.Uint32Builder).Append(1)
		builder.Field(2).(*array.Int64Builder).Append(id)
	}
	record := builder.NewRecord()
	defer record.Release()
	// cdata stores pointers to the Go buffers in C until the consumer returns.
	for _, col := range record.Columns() {
		for _, buf := range col.Data().Buffers() {
			if buf != nil && buf.Len() != 0 {
				pinned.Pin(&buf.Bytes()[0])
			}
		}
	}
	cdata.ExportArrowRecordBatch(record, &batch, &schema)
	return call(unsafe.Pointer(&batch), unsafe.Pointer(&schema))
}

func TestRemoveArrowEdgeIDs(t *testing.T) {
	ctx := context.Background()
	var base *Graph
	err := withEdgeIDs(t, []int64{41, 42}, func(a, s unsafe.Pointer) error {
		var err error
		base, err = ImportArrowBatch(ctx, a, s, ArrowEdgeOptions{
			Directed: true, Mode: "full", EdgeSeqIDCol: "edge_seq_id",
		})
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	defer base.Close()
	dir := t.TempDir()
	prefix := filepath.Join(dir, "base")
	if err := base.CompactToIPC(ctx, prefix); err != nil {
		t.Fatal(err)
	}
	opts := CatalogOptions{Mode: "lazy", ChunkNodes: 1}
	disk, err := ImportIPC(ctx, prefix, opts)
	if err != nil {
		t.Fatal(err)
	}
	defer disk.Close()
	remove := func(g *Graph, ids ...int64) error {
		return withEdgeIDs(t, ids, func(a, s unsafe.Pointer) error {
			return g.RemoveEdgesByID(ctx, a, s)
		})
	}
	if err := remove(disk, 41, 99); err == nil || disk.NumEdges() != 2 {
		t.Fatalf("partially applied invalid batch, entries=%d err=%v", disk.NumEdges(), err)
	}
	if err := remove(disk, 41); err != nil || disk.NumEdges() != 1 {
		t.Fatalf("remove 41, entries=%d err=%v", disk.NumEdges(), err)
	}
	next := filepath.Join(dir, "next")
	if err := disk.CompactDisk(ctx, next); err != nil {
		t.Fatal(err)
	}
	reopened, err := ImportIPC(ctx, next, opts)
	if err != nil {
		t.Fatal(err)
	}
	defer reopened.Close()
	if err := remove(reopened, 41); err == nil {
		t.Fatal("removed identity 41 twice")
	}
	if err := remove(reopened, 42); err != nil || reopened.NumEdges() != 0 || disk.NumEdges() != 1 || base.NumEdges() != 2 {
		t.Fatalf("remove 42, entries=%d/%d/%d err=%v", reopened.NumEdges(), disk.NumEdges(), base.NumEdges(), err)
	}
}
