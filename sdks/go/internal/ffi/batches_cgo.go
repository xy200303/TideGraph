//go:build tidegraph_cgo && cgo

package ffi

/*
#include <stdlib.h>
#include "arrow_batch.h"
*/
import "C"

import (
	"context"
	"fmt"
	"runtime"
	"strings"
	"unsafe"
)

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
