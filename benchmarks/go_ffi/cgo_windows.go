//go:build amd64 && cgo

package ffiprobe

/*
#include "../../include/tidegraph.h"
_Static_assert(sizeof(TgStatus)==4 && sizeof(TgEngine)==4 && sizeof(bool)==1, "scalar ABI");
static inline void release_bfs(struct ArrowArray* a, struct ArrowSchema* s) {
    if (a->release) a->release(a);
    if (s->release) s->release(s);
}
_Static_assert(sizeof(struct ArrowArray)==80 && offsetof(struct ArrowArray, release)==64, "array ABI");
_Static_assert(sizeof(struct ArrowSchema)==72 && offsetof(struct ArrowSchema, release)==56, "schema ABI");
*/
import "C"
import (
	"testing"
	"unsafe"
)

func load(t testing.TB) {
	if C.tg_abi_version() != C.TG_ABI_VERSION {
		t.Fatal("wrong TideGraph ABI")
	}
	t.Log("DLL", C.GoString(C.tg_version_string()))
}

func create(src, dst []uint32) (unsafe.Pointer, int32) {
	var g *C.TgGraph
	s := C.tg_import_edges(C.size_t(len(src)), (*C.uint32_t)(&src[0]), (*C.uint32_t)(&dst[0]), nil, C.size_t(len(src)), true, &g)
	return unsafe.Pointer(g), int32(s)
}

func destroy(g unsafe.Pointer) { C.tg_graph_free((*C.TgGraph)(g)) }

func degree(g unsafe.Pointer, node uintptr, d *uint32) int32 {
	return int32(C.tg_graph_degree((*C.TgGraph)(g), C.size_t(node), (*C.uint32_t)(d)))
}

func bfs(g unsafe.Pointer) ([]uint32, int32) {
	var a C.struct_ArrowArray
	var schema C.struct_ArrowSchema
	if s := C.tg_graph_bfs((*C.TgGraph)(g), 0, C.TG_ENGINE_CPU, &a, &schema); s != 0 {
		return nil, int32(s)
	}
	defer C.release_bfs(&a, &schema)
	if a.length != nodes || a.n_buffers != 2 || a.null_count != 0 || a.offset != 0 || a.buffers == nil || a.release == nil || schema.release == nil || C.GoString(schema.format) != "I" {
		return nil, -1
	}
	data := unsafe.Slice(a.buffers, 2)[1]
	if data == nil {
		return nil, -1
	}
	return append([]uint32(nil), unsafe.Slice((*uint32)(data), nodes)...), 0
}
