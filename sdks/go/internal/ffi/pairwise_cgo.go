//go:build tidegraph_cgo

package ffi

/*
#include <stdbool.h>
#include <stdint.h>
*/
import "C"

import "runtime/cgo"

//export tgGoPairScoreCallback
func tgGoPairScoreCallback(u, v C.uint32_t, handle C.uintptr_t, outW *C.float) C.bool {
	fn := cgo.Handle(handle).Value().(func(uint32, uint32) (float32, bool))
	w, ok := fn(uint32(u), uint32(v))
	if ok {
		*outW = C.float(w)
		return C.bool(true)
	}
	return C.bool(false)
}
