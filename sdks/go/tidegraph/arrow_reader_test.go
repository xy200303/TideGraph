package tidegraph

import (
	"context"
	"errors"
	"testing"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/memory"
)

type producerFailure struct {
	array.RecordReader
	err error
}

func (r producerFailure) Err() error { return r.err }

func verifyArrowReader(t *testing.T, ctx context.Context, client *Client) {
	t.Helper()
	schema := arrow.NewSchema([]arrow.Field{
		{Name: "src", Type: arrow.PrimitiveTypes.Uint32},
		{Name: "dst", Type: arrow.PrimitiveTypes.Uint32},
	}, nil)
	b := array.NewUint32Builder(memory.DefaultAllocator)
	defer b.Release()
	b.Append(1)
	value := b.NewArray()
	defer value.Release()
	rec := array.NewRecord(schema, []arrow.Array{value, value}, 1)
	defer rec.Release()
	open := func() array.RecordReader {
		reader, err := array.NewRecordReader(schema, []arrow.Record{rec, rec})
		if err != nil {
			t.Fatal(err)
		}
		return reader
	}
	opts := ArrowImportOptions{Mode: "lazy"}
	reader := open()
	defer reader.Release()
	info, err := client.PutArrowReader(ctx, "reader", opts, reader, 2)
	if err != nil || !info.DiskScanned || info.NumSelfLoops != 2 || info.LogicalNumEdges != 2 {
		t.Fatalf("PutArrowReader = %+v, %v", info, err)
	}
	for _, n := range []uint64{1, 3} {
		r := open()
		_, err := client.PutArrowReader(ctx, "reader", opts, r, n)
		r.Release()
		if !errors.Is(err, ErrInvalidConfig) {
			t.Fatalf("accepted wrong count %d: %v", n, err)
		}
	}
	fault := errors.New("producer failed after final row")
	broken := producerFailure{open(), fault}
	defer broken.Release()
	if _, err := client.PutArrowReader(ctx, "reader", ArrowImportOptions{}, broken, 2); !errors.Is(err, fault) {
		t.Fatalf("producer error lost: %v", err)
	}
	got, err := client.GetSpace(ctx, "reader", 0)
	if err != nil || !got.DiskScanned || got.NumSelfLoops != 2 {
		t.Fatalf("failed upload changed the snapshot: %+v, %v", got, err)
	}
	if _, err := client.UnmountSpace(ctx, "reader"); err != nil {
		t.Fatal(err)
	}
}
