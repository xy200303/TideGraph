//go:build tidegraph_cgo

package tidegraph

/*
#cgo CFLAGS: -I${SRCDIR}/../../include
#cgo LDFLAGS: -L${SRCDIR}/../../target/release -ltidegraph
#include <stdlib.h>
#include "tidegraph.h"
*/
import "C"

import (
	"context"
	"errors"
	"unsafe"
)

type cgoEngine struct {
	ptr *C.TgContext
}

func openLocalEngine(cfg Config) (localEngineHandle, error) {
	var cWorkDir *C.char
	if cfg.WorkDir != "" {
		cWorkDir = C.CString(cfg.WorkDir)
		defer C.free(unsafe.Pointer(cWorkDir))
	}
	var out *C.TgContext
	st := C.tg_context_new(
		C.TgDevice(cfg.Device),
		C.size_t(cfg.TileNodes),
		C.uint64_t(cfg.MaxNetBwBps),
		cWorkDir,
		&out,
	)
	if st != C.TG_STATUS_OK {
		return nil, errors.New(C.GoString(C.tg_last_error_message()))
	}
	return &cgoEngine{ptr: out}, nil
}

func (e *cgoEngine) encodeBipartiteCsr(
	ctx context.Context,
	numNodes int,
	indptr []int64,
	indices []uint32,
	weightedIdf bool,
) (*BipartiteSet, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(indptr) != numNodes+1 {
		return nil, ErrInvalidConfig
	}
	var idxPtr *C.uint32_t
	if len(indices) > 0 {
		idxPtr = (*C.uint32_t)(unsafe.Pointer(&indices[0]))
	}
	var outBi *C.TgBipartite
	st := C.tg_encode_bipartite_csr(
		e.ptr,
		C.size_t(numNodes),
		(*C.int64_t)(unsafe.Pointer(&indptr[0])),
		C.size_t(len(indptr)),
		idxPtr,
		C.size_t(len(indices)),
		C.bool(weightedIdf),
		&outBi,
	)
	if st != C.TG_STATUS_OK {
		return nil, errors.New(C.GoString(C.tg_last_error_message()))
	}
	var nNodes, nEnts C.size_t
	_ = C.tg_bipartite_dimensions(outBi, &nNodes, &nEnts)
	return &BipartiteSet{
		Nodes:    int(nNodes),
		Entities: int(nEnts),
		release: func() {
			C.tg_bipartite_free(outBi)
		},
	}, nil
}

func (e *cgoEngine) closeEngine() error {
	if e.ptr != nil {
		C.tg_context_free(e.ptr)
		e.ptr = nil
	}
	return nil
}
