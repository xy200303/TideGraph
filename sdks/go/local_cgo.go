//go:build tidegraph_cgo

package tidegraph

/*
#cgo CFLAGS: -I${SRCDIR}/../../include
#cgo LDFLAGS: -L${SRCDIR}/../../target/release -ltidegraph_ffi
#include <stdlib.h>
#include "tidegraph.h"
*/
import "C"

import (
	"errors"
	"unsafe"
)

func lastErr() error {
	return errors.New(C.GoString(C.tg_last_error_message()))
}

func wrapGraph(outG *C.TgGraph) *Graph {
	var nNodes, nEdges C.size_t
	var dir, diskScanned C.bool
	var dens C.double
	_ = C.tg_graph_stats(outG, &nNodes, &nEdges, &dir, &dens)
	_ = C.tg_graph_is_disk_scanned(outG, &diskScanned)
	return &Graph{
		rawPtr:      uintptr(unsafe.Pointer(outG)),
		Nodes:       int(nNodes),
		Edges:       int(nEdges),
		Directed:    bool(dir),
		DiskScanned: bool(diskScanned),
		Density:     float64(dens),
		release: func() {
			C.tg_graph_free(outG)
		},
	}
}

func cgoSetEngine(engine Engine) error {
	st := C.tg_set_engine(C.TgEngine(engine))
	if st != C.TG_STATUS_OK {
		return lastErr()
	}
	return nil
}

func cgoResetEngine() error {
	C.tg_reset_engine()
	return nil
}

func cgoImportCSV(csvPath string, hasHeader bool, delimiter byte, directed bool) (*Graph, error) {
	cPath := C.CString(csvPath)
	defer C.free(unsafe.Pointer(cPath))
	var outG *C.TgGraph
	st := C.tg_import_csv(cPath, C.bool(hasHeader), C.uint8_t(delimiter), C.bool(directed), &outG)
	if st != C.TG_STATUS_OK {
		return nil, lastErr()
	}
	return wrapGraph(outG), nil
}

func withCgoCSVEdgeOptions(opts CSVEdgeOptions, fn func(*C.TgCsvEdgeOptions) C.TgStatus) C.TgStatus {
	var cSrc, cDst, cWeight, cNodesPath, cNodeCol, cCacheDir *C.char
	if opts.SrcCol != "" {
		cSrc = C.CString(opts.SrcCol)
		defer C.free(unsafe.Pointer(cSrc))
	}
	if opts.DstCol != "" {
		cDst = C.CString(opts.DstCol)
		defer C.free(unsafe.Pointer(cDst))
	}
	if opts.WeightCol != "" {
		cWeight = C.CString(opts.WeightCol)
		defer C.free(unsafe.Pointer(cWeight))
	}
	if opts.NodesCSVPath != "" {
		cNodesPath = C.CString(opts.NodesCSVPath)
		defer C.free(unsafe.Pointer(cNodesPath))
	}
	if opts.NodeCol != "" {
		cNodeCol = C.CString(opts.NodeCol)
		defer C.free(unsafe.Pointer(cNodeCol))
	}
	if opts.CacheDir != "" {
		cCacheDir = C.CString(opts.CacheDir)
		defer C.free(unsafe.Pointer(cCacheDir))
	}
	cOpts := C.TgCsvEdgeOptions{
		has_header:       C.bool(opts.HasHeader),
		delimiter:        C.uint8_t(opts.Delimiter),
		directed:         C.bool(opts.Directed),
		src_col:          cSrc,
		dst_col:          cDst,
		weight_col:       cWeight,
		nodes_csv_path:   cNodesPath,
		node_col:         cNodeCol,
		nodes_has_header: C.bool(opts.NodesHasHeader),
		chunk_nodes:      C.size_t(opts.ChunkNodes),
		cache_dir:        cCacheDir,
	}
	return fn(&cOpts)
}

func cgoImportCSVWithOptions(csvPath string, opts CSVEdgeOptions) (*Graph, error) {
	cPath := C.CString(csvPath)
	defer C.free(unsafe.Pointer(cPath))
	var outG *C.TgGraph
	st := withCgoCSVEdgeOptions(opts, func(cOpts *C.TgCsvEdgeOptions) C.TgStatus {
		return C.tg_import_csv_ex(cPath, cOpts, &outG)
	})
	if st != C.TG_STATUS_OK {
		return nil, lastErr()
	}
	return wrapGraph(outG), nil
}

func cgoScanCSV(csvPath string, opts CSVEdgeOptions) (*Graph, error) {
	cPath := C.CString(csvPath)
	defer C.free(unsafe.Pointer(cPath))
	var outG *C.TgGraph
	st := withCgoCSVEdgeOptions(opts, func(cOpts *C.TgCsvEdgeOptions) C.TgStatus {
		return C.tg_scan_csv(cPath, cOpts, &outG)
	})
	if st != C.TG_STATUS_OK {
		return nil, lastErr()
	}
	return wrapGraph(outG), nil
}

func cgoImportGraphAr(rootDir string) (*Graph, error) {
	cDir := C.CString(rootDir)
	defer C.free(unsafe.Pointer(cDir))
	var outG *C.TgGraph
	st := C.tg_import_graphar(cDir, &outG)
	if st != C.TG_STATUS_OK {
		return nil, lastErr()
	}
	return wrapGraph(outG), nil
}

func cgoScanGraphAr(rootDir string) (*Graph, error) {
	cDir := C.CString(rootDir)
	defer C.free(unsafe.Pointer(cDir))
	var outG *C.TgGraph
	st := C.tg_scan_graphar(cDir, &outG)
	if st != C.TG_STATUS_OK {
		return nil, lastErr()
	}
	return wrapGraph(outG), nil
}

func cgoEncodeFeaturesCSR(numNodes int, indptr []int64, indices []uint32, weightedIdf bool) (*FeatureSet, error) {
	var idxPtr *C.uint32_t
	if len(indices) > 0 {
		idxPtr = (*C.uint32_t)(unsafe.Pointer(&indices[0]))
	}
	var outFeat *C.TgFeatureSet
	st := C.tg_encode_features_csr(
		C.size_t(numNodes),
		(*C.int64_t)(unsafe.Pointer(&indptr[0])),
		C.size_t(len(indptr)),
		idxPtr,
		C.size_t(len(indices)),
		C.bool(weightedIdf),
		&outFeat,
	)
	if st != C.TG_STATUS_OK {
		return nil, lastErr()
	}
	var nNodes, nFeats C.size_t
	_ = C.tg_features_dimensions(outFeat, &nNodes, &nFeats)
	return &FeatureSet{
		rawPtr:   uintptr(unsafe.Pointer(outFeat)),
		Nodes:    int(nNodes),
		Features: int(nFeats),
		release: func() {
			C.tg_features_free(outFeat)
		},
	}, nil
}

func cgoLoadVectors(flatData []float32, dim int) (*VectorSet, error) {
	var dataPtr *C.float
	if len(flatData) > 0 {
		dataPtr = (*C.float)(unsafe.Pointer(&flatData[0]))
	}
	var outVec *C.TgVectorSet
	st := C.tg_load_vectors(dataPtr, C.size_t(len(flatData)), C.size_t(dim), &outVec)
	if st != C.TG_STATUS_OK {
		return nil, lastErr()
	}
	return &VectorSet{
		rawPtr: uintptr(unsafe.Pointer(outVec)),
		Nodes:  len(flatData) / dim,
		Dim:    dim,
		release: func() {
			C.tg_vectors_free(outVec)
		},
	}, nil
}

func cgoBuildJaccard(featPtr uintptr, opts BuildOptions) (*Graph, error) {
	var cOut *C.char
	if opts.OutDir != "" {
		cOut = C.CString(opts.OutDir)
		defer C.free(unsafe.Pointer(cOut))
	}
	var outG *C.TgGraph
	st := C.tg_build_jaccard(
		(*C.TgFeatureSet)(unsafe.Pointer(featPtr)),
		C.size_t(opts.TopK),
		C.float(opts.Threshold),
		cOut,
		C.TgEngine(opts.Engine),
		&outG,
	)
	if st != C.TG_STATUS_OK {
		return nil, lastErr()
	}
	return wrapGraph(outG), nil
}

func cgoBuildMinHash(featPtr uintptr, opts BuildOptions) (*Graph, error) {
	var cOut *C.char
	if opts.OutDir != "" {
		cOut = C.CString(opts.OutDir)
		defer C.free(unsafe.Pointer(cOut))
	}
	var outG *C.TgGraph
	st := C.tg_build_minhash(
		(*C.TgFeatureSet)(unsafe.Pointer(featPtr)),
		C.size_t(opts.TopK),
		C.float(opts.Threshold),
		cOut,
		C.TgEngine(opts.Engine),
		&outG,
	)
	if st != C.TG_STATUS_OK {
		return nil, lastErr()
	}
	return wrapGraph(outG), nil
}

func cgoBuildCosineKNN(vecPtr uintptr, opts BuildOptions) (*Graph, error) {
	var cOut *C.char
	if opts.OutDir != "" {
		cOut = C.CString(opts.OutDir)
		defer C.free(unsafe.Pointer(cOut))
	}
	var outG *C.TgGraph
	st := C.tg_build_cosine_knn(
		(*C.TgVectorSet)(unsafe.Pointer(vecPtr)),
		C.size_t(opts.TopK),
		C.float(opts.Threshold),
		cOut,
		C.TgEngine(opts.Engine),
		&outG,
	)
	if st != C.TG_STATUS_OK {
		return nil, lastErr()
	}
	return wrapGraph(outG), nil
}

func cgoGraphPageRank(gPtr uintptr, alpha float32, maxIters uint32, tolL1 float32, engine Engine) ([]float32, error) {
	var buf C.TgF32Buffer
	st := C.tg_graph_pagerank((*C.TgGraph)(unsafe.Pointer(gPtr)), C.float(alpha), C.uint32_t(maxIters), C.float(tolL1), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, lastErr()
	}
	defer C.tg_f32_buffer_free(buf)
	out := make([]float32, int(buf.len))
	if buf.len > 0 {
		copy(out, unsafe.Slice((*float32)(unsafe.Pointer(buf.data)), int(buf.len)))
	}
	return out, nil
}

func cgoGraphWCC(gPtr uintptr, engine Engine) ([]uint32, error) {
	var buf C.TgU32Buffer
	st := C.tg_graph_wcc((*C.TgGraph)(unsafe.Pointer(gPtr)), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, lastErr()
	}
	defer C.tg_u32_buffer_free(buf)
	out := make([]uint32, int(buf.len))
	if buf.len > 0 {
		copy(out, unsafe.Slice((*uint32)(unsafe.Pointer(buf.data)), int(buf.len)))
	}
	return out, nil
}

func cgoGraphLeiden(gPtr uintptr, resolution float32, engine Engine) ([]uint32, float64, error) {
	var buf C.TgU32Buffer
	var numComm C.size_t
	var mod C.double
	st := C.tg_graph_leiden((*C.TgGraph)(unsafe.Pointer(gPtr)), C.float(resolution), C.TgEngine(engine), &buf, &numComm, &mod)
	if st != C.TG_STATUS_OK {
		return nil, 0, lastErr()
	}
	defer C.tg_u32_buffer_free(buf)
	out := make([]uint32, int(buf.len))
	if buf.len > 0 {
		copy(out, unsafe.Slice((*uint32)(unsafe.Pointer(buf.data)), int(buf.len)))
	}
	return out, float64(mod), nil
}

func cgoGraphSubgraph(gPtr uintptr, seeds []uint32, hops int) (*Graph, error) {
	var seedPtr *C.uint32_t
	if len(seeds) > 0 {
		seedPtr = (*C.uint32_t)(unsafe.Pointer(&seeds[0]))
	}
	var outSub *C.TgGraph
	st := C.tg_graph_subgraph((*C.TgGraph)(unsafe.Pointer(gPtr)), seedPtr, C.size_t(len(seeds)), C.size_t(hops), &outSub)
	if st != C.TG_STATUS_OK {
		return nil, lastErr()
	}
	return wrapGraph(outSub), nil
}
