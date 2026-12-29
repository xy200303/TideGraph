//go:build tidegraph_cgo

package ffi

/*
#include <stdlib.h>
#include "arrow_batch.h"

static inline int tg_go_valid_column(char format, const struct ArrowArray* array, const struct ArrowSchema* schema) {
    return schema->release && schema->format && schema->format[0] == format && !schema->format[1] &&
        !schema->n_children && !schema->dictionary && !array->n_children && !array->dictionary &&
        array->length >= 0 && !array->offset && !array->null_count && array->n_buffers == 2 &&
        array->buffers && (!array->length || array->buffers[1]);
}

static inline const void* tg_go_batch_values(char format, const struct ArrowArray* array, const struct ArrowSchema* schema) {
    if (!array->length || !tg_go_valid_column(format, array, schema)) return NULL;
    return array->buffers[1];
}
*/
import "C"

import (
	"context"
	"fmt"
	"runtime"
	"strings"
	"unsafe"
)

// The returned Go slice outlives the released native array.
func takeScores(arr *C.struct_ArrowArray, schema *C.struct_ArrowSchema) ([]float32, error) {
	defer C.tg_release_batch(arr, schema)
	return copyScores(arr, schema)
}

func takeHits(h *C.struct_ArrowArray, hs *C.struct_ArrowSchema, a *C.struct_ArrowArray, aschema *C.struct_ArrowSchema) ([]float32, []float32, error) {
	defer C.tg_release_batch(h, hs)
	defer C.tg_release_batch(a, aschema)
	hubs, err := copyScores(h, hs)
	if err != nil {
		return nil, nil, err
	}
	auth, err := copyScores(a, aschema)
	if err != nil {
		return nil, nil, err
	}
	return hubs, auth, nil
}

func copyScores(arr *C.struct_ArrowArray, schema *C.struct_ArrowSchema) ([]float32, error) {
	return copyNumeric[float32](arr, schema)
}

type numeric interface {
	byte | uint32 | uint64 | float32
}

// Never copy the slots after publication. Install all releases before checking
// any array, so a malformed sibling cannot strand an otherwise valid owner.
type nativeColumn[T numeric] struct {
	array  C.struct_ArrowArray
	schema C.struct_ArrowSchema
}

func (c *nativeColumn[T]) release() {
	C.tg_release_batch(&c.array, &c.schema)
}

func (c *nativeColumn[T]) copyValues() ([]T, error) {
	return copyNumeric[T](&c.array, &c.schema)
}

// Borrow only until the deferred release. Aggregate decoders can build the
// final Go result without copying each intermediate column first.
func (c *nativeColumn[T]) values() ([]T, error) {
	return numericView[T](&c.array, &c.schema)
}

func copyNumeric[T numeric](arr *C.struct_ArrowArray, schema *C.struct_ArrowSchema) ([]T, error) {
	values, err := numericView[T](arr, schema)
	if err != nil {
		return nil, err
	}
	out := make([]T, len(values))
	copy(out, values)
	return out, nil
}

func numericView[T numeric](arr *C.struct_ArrowArray, schema *C.struct_ArrowSchema) ([]T, error) {
	var zero T
	var format C.char
	switch any(zero).(type) {
	case byte:
		format = 'C'
	case uint32:
		format = 'I'
	case uint64:
		format = 'L'
	case float32:
		format = 'f'
	}
	if arr.release == nil || schema.release == nil || arr.length < 0 ||
		uint64(arr.length) > uint64(^uint(0)>>1)/uint64(unsafe.Sizeof(zero)) {
		return nil, fmt.Errorf("invalid Arrow length or owner")
	}
	if C.tg_go_valid_column(format, arr, schema) == 0 {
		return nil, fmt.Errorf("invalid Arrow column for %T", zero)
	}
	if arr.length == 0 {
		return []T{}, nil
	}
	values := C.tg_go_batch_values(format, arr, schema)
	return unsafe.Slice((*T)(values), int(arr.length)), nil
}

func withBatchOptions(engine int, opts BatchOptions, invoke func(*C.TgBatchOptions) C.TgStatus) error {
	if engine < int(C.TG_ENGINE_DEFAULT) || engine > int(C.TG_ENGINE_GPU_WGPU) || strings.ContainsRune(opts.ScratchDir, 0) {
		return ErrInvalidConfig
	}
	native := C.TgBatchOptions{
		version: C.TG_BATCH_OPTIONS_VERSION, struct_size: C.sizeof_TgBatchOptions,
	}
	for _, field := range [...]struct {
		value *uint64
		flag  C.uint32_t
		dst   *C.size_t
	}{
		{opts.HostLimitBytes, C.TG_BATCH_HOST_LIMIT, &native.host_limit_bytes},
		{opts.ScratchLimitBytes, C.TG_BATCH_SCRATCH_LIMIT, &native.scratch_limit_bytes},
		{opts.ChunkCacheLimitBytes, C.TG_BATCH_CACHE_LIMIT, &native.chunk_cache_limit_bytes},
	} {
		if field.value != nil {
			native.flags |= field.flag
			*field.dst = C.size_t(*field.value)
			if uint64(*field.dst) != *field.value {
				return fmt.Errorf("%w: batch byte limit exceeds address space", ErrInvalidConfig)
			}
		}
	}
	if opts.ScratchDir != "" {
		native.scratch_dir = C.CString(opts.ScratchDir)
		defer C.free(unsafe.Pointer(native.scratch_dir))
	}
	// Retrieve errors on the same native thread as the failed call.
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if st := invoke(&native); st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func ExplainBFSBatches(graph unsafe.Pointer, source uint32, engine int, opts BatchOptions) (string, error) {
	var raw *C.char
	if err := withBatchOptions(engine, opts, func(o *C.TgBatchOptions) C.TgStatus {
		return C.tg_graph_explain_bfs_batches_json(graphPtr(graph), C.uint32_t(source), C.TgEngine(engine), o, &raw)
	}); err != nil {
		return "", err
	}
	defer C.tg_string_free(raw)
	return C.GoString(raw), nil
}

func ExplainWCCBatches(graph unsafe.Pointer, engine int, opts BatchOptions) (string, error) {
	var raw *C.char
	if err := withBatchOptions(engine, opts, func(o *C.TgBatchOptions) C.TgStatus {
		return C.tg_graph_explain_wcc_batches_json(graphPtr(graph), C.TgEngine(engine), o, &raw)
	}); err != nil {
		return "", err
	}
	defer C.tg_string_free(raw)
	return C.GoString(raw), nil
}

func ExplainPageRankBatches(graph unsafe.Pointer, p PageRankParams, engine int, opts BatchOptions) (string, error) {
	var raw *C.char
	if err := withBatchOptions(engine, opts, func(o *C.TgBatchOptions) C.TgStatus {
		return C.tg_graph_explain_pagerank_batches_json(graphPtr(graph), C.float(p.Alpha), C.uint32_t(p.MaxIters), C.float(p.TolL1), C.TgEngine(engine), o, &raw)
	}); err != nil {
		return "", err
	}
	defer C.tg_string_free(raw)
	return C.GoString(raw), nil
}

type batchReader[T uint32 | float32] struct {
	ptr    *C.TgBatchCursor
	format C.char
}

func OpenBFS(ctx context.Context, graph unsafe.Pointer, source uint32, engine int, opts BatchOptions) (BatchReader[uint32], error) {
	return openBatch[uint32](ctx, engine, opts, 'I', func(o *C.TgBatchOptions, out **C.TgBatchCursor) C.TgStatus {
		return C.tg_graph_bfs_open(graphPtr(graph), C.uint32_t(source), C.TgEngine(engine), o, out)
	})
}

func OpenWCC(ctx context.Context, graph unsafe.Pointer, engine int, opts BatchOptions) (BatchReader[uint32], error) {
	return openBatch[uint32](ctx, engine, opts, 'I', func(o *C.TgBatchOptions, out **C.TgBatchCursor) C.TgStatus {
		return C.tg_graph_wcc_open(graphPtr(graph), C.TgEngine(engine), o, out)
	})
}

func OpenPageRank(ctx context.Context, graph unsafe.Pointer, p PageRankParams, engine int, opts BatchOptions) (BatchReader[float32], error) {
	return openBatch[float32](ctx, engine, opts, 'f', func(o *C.TgBatchOptions, out **C.TgBatchCursor) C.TgStatus {
		return C.tg_graph_pagerank_open(graphPtr(graph), C.float(p.Alpha), C.uint32_t(p.MaxIters), C.float(p.TolL1), C.TgEngine(engine), o, out)
	})
}

// The caller pins the OS thread through statusErr so native diagnostics
// survive a cancellation race. The callback cannot outlive the token.
func withCancellation(ctx context.Context, invoke func(*C.TgCancellation) C.TgStatus) C.TgStatus {
	if ctx.Done() == nil {
		return invoke(nil)
	}
	if ctx.Err() != nil {
		return C.TG_STATUS_CANCELLED
	}
	var token *C.TgCancellation
	if st := C.tg_cancellation_new(&token); st != C.TG_STATUS_OK {
		return st
	}
	finished := make(chan struct{})
	stop := context.AfterFunc(ctx, func() { C.tg_cancel(token); close(finished) })
	defer func() {
		if !stop() {
			<-finished
		}
		C.tg_cancellation_free(token)
	}()
	return invoke(token)
}

func GraphCompactDisk(ctx context.Context, ptr unsafe.Pointer, path string) error {
	if path == "" || strings.ContainsRune(path, 0) {
		return ErrInvalidConfig
	}
	native := C.CString(path)
	defer C.free(unsafe.Pointer(native))
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	st := withCancellation(ctx, func(token *C.TgCancellation) C.TgStatus {
		return C.tg_graph_compact_disk(graphPtr(ptr), native, token)
	})
	if st == C.TG_STATUS_CANCELLED && ctx.Err() != nil {
		return ctx.Err()
	}
	if st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func GraphRemoveEdgesByID(ptr, array, schema unsafe.Pointer) error {
	if array == nil || schema == nil {
		return ErrInvalidConfig
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if st := C.tg_graph_remove_edges_by_id(graphPtr(ptr), (*C.struct_ArrowArray)(array), (*C.struct_ArrowSchema)(schema)); st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func openBatch[T uint32 | float32](ctx context.Context, engine int, opts BatchOptions, format C.char, open func(*C.TgBatchOptions, **C.TgBatchCursor) C.TgStatus) (BatchReader[T], error) {
	var ptr *C.TgBatchCursor
	if err := withBatchOptions(engine, opts, func(o *C.TgBatchOptions) C.TgStatus {
		return withCancellation(ctx, func(token *C.TgCancellation) C.TgStatus {
			o.cancellation = token
			return open(o, &ptr)
		})
	}); err != nil {
		if native, ok := err.(*StatusFailure); ok && native.Code == int(C.TG_STATUS_CANCELLED) && ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, err
	}
	return &batchReader[T]{ptr: ptr, format: format}, nil
}

func (r *batchReader[T]) read(first *C.size_t, arr *C.struct_ArrowArray, schema *C.struct_ArrowSchema) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if st := C.tg_batch_next(r.ptr, first, arr, schema); st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func (r *batchReader[T]) Next(visit func(int, []T) error) (bool, error) {
	var first C.size_t
	var arr C.struct_ArrowArray
	var schema C.struct_ArrowSchema
	if err := r.read(&first, &arr, &schema); err != nil {
		return false, err
	}
	if arr.release == nil {
		return false, nil
	}
	defer C.tg_release_batch(&arr, &schema)
	values := C.tg_go_batch_values(r.format, &arr, &schema)
	if values == nil || int(first) < 0 || C.int64_t(int(arr.length)) != arr.length {
		return false, fmt.Errorf("invalid numeric Arrow batch")
	}
	return true, visit(int(first), unsafe.Slice((*T)(values), int(arr.length)))
}

func (r *batchReader[T]) ReportJSON() (string, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var raw *C.char
	if st := C.tg_batch_report_json(r.ptr, &raw); st != C.TG_STATUS_OK {
		return "", statusErr(st)
	}
	defer C.tg_string_free(raw)
	return C.GoString(raw), nil
}

func (r *batchReader[T]) Close() {
	C.tg_batch_free(r.ptr)
	r.ptr = nil
}
