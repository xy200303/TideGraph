//go:build tidegraph_cgo && cgo

package ffi

/*
#include <stdlib.h>
#include "arrow_batch.h"

static void tg_go_release_labels(struct ArrowArray* a) { a->release = NULL; }
static void tg_go_release_label_schema(struct ArrowSchema* s) { s->release = NULL; }

// Only the synchronous call borrows the pinned Go slice. Both Arrow descriptors
// and the buffer pointer table are owned by this stack frame.
static TgStatus tg_go_sbm(const TgGraph* graph, const uint32_t* labels, int64_t count,
    uint32_t groups, const char* method, TgEngine engine, struct ArrowArray* sizes,
    struct ArrowSchema* ss, struct ArrowArray* pairs, struct ArrowSchema* ps,
    uint64_t* possible, uint64_t* observed, char** execution) {
    const void* buffers[] = {NULL, labels};
    struct ArrowArray array = {0};
    struct ArrowSchema schema = {0};
    array.length = count;
    array.n_buffers = 2;
    array.buffers = buffers;
    array.release = tg_go_release_labels;
    schema.format = "I";
    schema.release = tg_go_release_label_schema;
    TgStatus status = tg_graph_sbm_fit(graph, &array, &schema, groups, method, engine,
        sizes, ss, pairs, ps, possible, observed, execution);
    tg_release_batch(&array, &schema);
    return status;
}
*/
import "C"

import (
	"fmt"
	"runtime"
	"strings"
	"unsafe"
)

func GraphSBMFit(ptr unsafe.Pointer, labels []uint32, groups uint32, method string, engine int) (SBMFitResult, error) {
	if strings.ContainsRune(method, 0) || engine < int(C.TG_ENGINE_DEFAULT) || engine > int(C.TG_ENGINE_GPU_WGPU) {
		return SBMFitResult{}, ErrInvalidConfig
	}
	name := C.CString(method)
	defer C.free(unsafe.Pointer(name))
	var sizes nativeColumn[uint64]
	var pairs C.struct_ArrowArray
	var schema C.struct_ArrowSchema
	var possible, observed C.uint64_t
	var execution *C.char
	status := C.tg_go_sbm(graphPtr(ptr), (*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(labels))),
		C.int64_t(len(labels)), C.uint32_t(groups), name, C.TgEngine(engine),
		&sizes.array, &sizes.schema, &pairs, &schema, &possible, &observed, &execution)
	runtime.KeepAlive(labels)
	if status != C.TG_STATUS_OK {
		return SBMFitResult{}, statusErr(status)
	}
	defer sizes.release()
	defer C.tg_release_batch(&pairs, &schema)
	defer C.tg_string_free(execution)
	if execution == nil || sizes.array.length != C.int64_t(groups) {
		return SBMFitResult{}, fmt.Errorf("invalid SBM fit metadata")
	}
	counts, err := sizes.copyValues()
	if err != nil {
		return SBMFitResult{}, err
	}
	cells, err := copySBMPairs(&pairs, &schema)
	if err != nil {
		return SBMFitResult{}, err
	}
	return SBMFitResult{GroupSizes: counts, Pairs: cells, PossibleDyads: uint64(possible),
		ObservedEdges: uint64(observed), ExecutionJSON: C.GoString(execution)}, nil
}

func copySBMPairs(a *C.struct_ArrowArray, s *C.struct_ArrowSchema) ([]SBMPair, error) {
	if a.release == nil || s.release == nil || C.GoString(s.format) != "+s" ||
		a.offset != 0 || a.null_count != 0 || a.n_children != 5 || s.n_children != 5 ||
		a.children == nil || s.children == nil || a.length < 0 ||
		uint64(a.length) > uint64(^uint(0)>>1)/uint64(unsafe.Sizeof(SBMPair{})) {
		return nil, fmt.Errorf("invalid SBM pair table")
	}
	columns := unsafe.Slice(a.children, 5)
	fields := unsafe.Slice(s.children, 5)
	for i, name := range [...]string{"left", "right", "possible_dyads", "observed_edges", "probability"} {
		if columns[i] == nil || fields[i] == nil || columns[i].length != a.length || C.GoString(fields[i].name) != name {
			return nil, fmt.Errorf("invalid SBM column %s", name)
		}
	}
	left, err := numericView[uint32](columns[0], fields[0])
	if err != nil {
		return nil, err
	}
	right, err := numericView[uint32](columns[1], fields[1])
	if err != nil {
		return nil, err
	}
	possible, err := numericView[uint64](columns[2], fields[2])
	if err != nil {
		return nil, err
	}
	observed, err := numericView[uint64](columns[3], fields[3])
	if err != nil {
		return nil, err
	}

	p, field := columns[4], fields[4]
	if p.release == nil || field.release == nil || C.GoString(field.format) != "g" ||
		p.null_count < 0 || p.null_count > p.length || p.n_buffers != 2 || p.buffers == nil ||
		p.offset != 0 || p.n_children != 0 || field.n_children != 0 || p.dictionary != nil || field.dictionary != nil {
		return nil, fmt.Errorf("invalid SBM probability column")
	}
	buffers := unsafe.Slice(p.buffers, 2)
	if (p.null_count > 0 && buffers[0] == nil) || (p.length > 0 && buffers[1] == nil) {
		return nil, fmt.Errorf("missing SBM probability buffers")
	}
	var valid []byte
	if buffers[0] != nil {
		valid = unsafe.Slice((*byte)(buffers[0]), (len(left)+7)/8)
	}
	values := unsafe.Slice((*float64)(buffers[1]), len(left))
	cells := make([]SBMPair, len(left))
	for i := range cells {
		cells[i] = SBMPair{Left: left[i], Right: right[i], PossibleDyads: possible[i], ObservedEdges: observed[i]}
		if valid == nil || valid[i/8]&(1<<uint(i%8)) != 0 {
			cells[i].Probability = values[i]
			cells[i].HasProbability = true
		}
	}
	return cells, nil
}
