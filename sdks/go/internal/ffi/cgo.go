//go:build tidegraph_cgo

package ffi

// The C header ships inside this package (`include/tidegraph.h`, kept byte-identical to root
// `include/tidegraph.h` by `scripts/check_abi.py` and `scripts/release.py`). The shared library
// `libtidegraph_ffi` is resolved via standard linker flags (`CGO_LDFLAGS`) and runtime loader paths.

/*
#cgo CFLAGS: -I${SRCDIR}/include
#cgo LDFLAGS: -ltidegraph_ffi
#include <stdint.h>
#include <stdlib.h>
#include "tidegraph.h"
*/
import "C"

import (
	"fmt"
	"unsafe"
)

func statusErr(st C.TgStatus) error {
	message := C.GoString(C.tg_last_error_message())
	if message == "" {
		message = "native call failed without a message"
	}
	return &StatusFailure{Code: int(st), Message: message}
}

func takeF32(buf C.TgF32Buffer) []float32 {
	out := make([]float32, int(buf.len))
	if buf.len > 0 {
		copy(out, unsafe.Slice((*float32)(unsafe.Pointer(buf.data)), int(buf.len)))
	}
	C.tg_f32_buffer_free(buf)
	return out
}

func takeU32(buf C.TgU32Buffer) []uint32 {
	out := make([]uint32, int(buf.len))
	if buf.len > 0 {
		copy(out, unsafe.Slice((*uint32)(unsafe.Pointer(buf.data)), int(buf.len)))
	}
	C.tg_u32_buffer_free(buf)
	return out
}

func takeU64(buf C.TgU64Buffer) []uint64 {
	out := make([]uint64, int(buf.len))
	if buf.len > 0 {
		copy(out, unsafe.Slice((*uint64)(unsafe.Pointer(buf.data)), int(buf.len)))
	}
	C.tg_u64_buffer_free(buf)
	return out
}

func takeBytes(buf C.TgByteBuffer) []byte {
	out := make([]byte, int(buf.len))
	if buf.len > 0 {
		copy(out, unsafe.Slice((*byte)(unsafe.Pointer(buf.data)), int(buf.len)))
	}
	C.tg_byte_buffer_free(buf)
	return out
}

func bytesPtr(values []byte) *C.uint8_t {
	if len(values) == 0 {
		return nil
	}
	return (*C.uint8_t)(unsafe.Pointer(&values[0]))
}

func seedsPtr(values []uint32) *C.uint32_t {
	if len(values) == 0 {
		return nil
	}
	return (*C.uint32_t)(unsafe.Pointer(&values[0]))
}

func graphPtr(ptr unsafe.Pointer) *C.TgGraph { return (*C.TgGraph)(ptr) }

func wrapGraph(outG *C.TgGraph) GraphRaw {
	var nNodes, nEdges C.size_t
	var dir, diskScanned C.bool
	var dens C.double
	_ = C.tg_graph_stats(outG, &nNodes, &nEdges, &dir, &dens)
	_ = C.tg_graph_is_disk_scanned(outG, &diskScanned)
	return GraphRaw{
		Ptr:         unsafe.Pointer(outG),
		Nodes:       int(nNodes),
		Edges:       int(nEdges),
		Directed:    bool(dir),
		DiskScanned: bool(diskScanned),
		Density:     float64(dens),
		Release: func() {
			C.tg_graph_free(outG)
		},
	}
}

func wrapFeatureSet(out *C.TgFeatureSet) FeatureSetRaw {
	var nodes, features C.size_t
	_ = C.tg_features_dimensions(out, &nodes, &features)
	return FeatureSetRaw{
		Ptr:      unsafe.Pointer(out),
		Nodes:    int(nodes),
		Features: int(features),
		Release: func() {
			C.tg_features_free(out)
		},
	}
}

func Version() (string, error) {
	raw := C.tg_version_string()
	if raw == nil {
		return "", ErrNotEnabled
	}
	return C.GoString(raw), nil
}

func SetEngine(engine int) error {
	st := C.tg_set_engine(C.TgEngine(engine))
	if st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func SetEngineName(name string) error {
	cName := C.CString(name)
	defer C.free(unsafe.Pointer(cName))
	st := C.tg_set_engine_name(cName)
	if st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func CurrentEngineName() (string, error) {
	var raw *C.char
	st := C.tg_current_engine_name(&raw)
	if st != C.TG_STATUS_OK {
		return "", statusErr(st)
	}
	defer C.tg_string_free(raw)
	if raw == nil {
		return "", nil
	}
	return C.GoString(raw), nil
}

func ListBackendsJSON() (string, error) {
	var raw *C.char
	st := C.tg_list_backends_json(&raw)
	if st != C.TG_STATUS_OK {
		return "", statusErr(st)
	}
	defer C.tg_string_free(raw)
	if raw == nil {
		return "[]", nil
	}
	return C.GoString(raw), nil
}

func ConnectCluster(peers []string, clusterName string) error {
	if len(peers) == 0 {
		return ErrInvalidConfig
	}
	cPeers := make([]*C.char, len(peers))
	for i, p := range peers {
		cPeers[i] = C.CString(p)
		defer C.free(unsafe.Pointer(cPeers[i]))
	}
	var cCluster *C.char
	if clusterName != "" {
		cCluster = C.CString(clusterName)
		defer C.free(unsafe.Pointer(cCluster))
	}
	st := C.tg_connect_cluster(&cPeers[0], C.size_t(len(cPeers)), cCluster)
	if st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func ResetEngine() error {
	C.tg_reset_engine()
	return nil
}

func ImportCSV(csvPath string, hasHeader bool, delimiter byte, directed bool) (GraphRaw, error) {
	cPath := C.CString(csvPath)
	defer C.free(unsafe.Pointer(cPath))
	var outG *C.TgGraph
	st := C.tg_import_csv(cPath, C.bool(hasHeader), C.uint8_t(delimiter), C.bool(directed), &outG)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(outG), nil
}

func withCSVEdgeOptions(opts CSVEdgeOpts, fn func(*C.TgCsvEdgeOptions) C.TgStatus) C.TgStatus {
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

func ImportCSVWithOptions(csvPath string, opts CSVEdgeOpts) (GraphRaw, error) {
	cPath := C.CString(csvPath)
	defer C.free(unsafe.Pointer(cPath))
	var outG *C.TgGraph
	st := withCSVEdgeOptions(opts, func(cOpts *C.TgCsvEdgeOptions) C.TgStatus {
		return C.tg_import_csv_ex(cPath, cOpts, &outG)
	})
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(outG), nil
}

func ScanCSV(csvPath string, opts CSVEdgeOpts) (GraphRaw, error) {
	cPath := C.CString(csvPath)
	defer C.free(unsafe.Pointer(cPath))
	var outG *C.TgGraph
	st := withCSVEdgeOptions(opts, func(cOpts *C.TgCsvEdgeOptions) C.TgStatus {
		return C.tg_scan_csv(cPath, cOpts, &outG)
	})
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(outG), nil
}

func ImportGraphAr(rootDir string) (GraphRaw, error) {
	cDir := C.CString(rootDir)
	defer C.free(unsafe.Pointer(cDir))
	var outG *C.TgGraph
	st := C.tg_import_graphar(cDir, &outG)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(outG), nil
}

func ScanGraphAr(rootDir string) (GraphRaw, error) {
	cDir := C.CString(rootDir)
	defer C.free(unsafe.Pointer(cDir))
	var outG *C.TgGraph
	st := C.tg_scan_graphar(cDir, &outG)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(outG), nil
}

func ImportEdges(edges []EdgeItem, directed bool, numNodes int) (GraphRaw, error) {
	count := len(edges)
	src := make([]C.uint32_t, count)
	dst := make([]C.uint32_t, count)
	weights := make([]C.float, count)
	for i, edge := range edges {
		src[i] = C.uint32_t(edge.Src)
		dst[i] = C.uint32_t(edge.Dst)
		weights[i] = C.float(edge.Weight)
	}
	var srcPtr, dstPtr *C.uint32_t
	var weightPtr *C.float
	if count > 0 {
		srcPtr = &src[0]
		dstPtr = &dst[0]
		weightPtr = &weights[0]
	}
	var out *C.TgGraph
	st := C.tg_import_edges(C.size_t(numNodes), srcPtr, dstPtr, weightPtr, C.size_t(count), C.bool(directed), &out)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(out), nil
}

func ImportTemporalEdges(edges []TemporalEdgeItem, directed bool, numNodes int) (GraphRaw, error) {
	count := len(edges)
	src := make([]C.uint32_t, count)
	dst := make([]C.uint32_t, count)
	weights := make([]C.float, count)
	timestamps := make([]C.int64_t, count)
	for i, e := range edges {
		src[i] = C.uint32_t(e.Src)
		dst[i] = C.uint32_t(e.Dst)
		weights[i] = C.float(e.Weight)
		timestamps[i] = C.int64_t(e.TimestampMs)
	}
	var srcPtr, dstPtr *C.uint32_t
	var wtPtr *C.float
	var tsPtr *C.int64_t
	if count > 0 {
		srcPtr = &src[0]
		dstPtr = &dst[0]
		wtPtr = &weights[0]
		tsPtr = &timestamps[0]
	}
	var out *C.TgGraph
	st := C.tg_import_temporal_edges(C.size_t(numNodes), srcPtr, dstPtr, wtPtr, tsPtr, C.size_t(count), C.bool(directed), &out)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(out), nil
}

func ImportCSR(numNodes int, indptr []int64, indices []uint32, weights []float32) (GraphRaw, error) {
	var indptrPtr *C.int64_t
	var indicesPtr *C.uint32_t
	var weightsPtr *C.float
	if len(indptr) > 0 {
		indptrPtr = (*C.int64_t)(unsafe.Pointer(&indptr[0]))
	}
	if len(indices) > 0 {
		indicesPtr = (*C.uint32_t)(unsafe.Pointer(&indices[0]))
	}
	if len(weights) > 0 {
		weightsPtr = (*C.float)(unsafe.Pointer(&weights[0]))
	}
	var out *C.TgGraph
	st := C.tg_import_csr(C.size_t(numNodes), indptrPtr, C.size_t(len(indptr)), indicesPtr, weightsPtr, C.size_t(len(indices)), &out)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(out), nil
}

func ImportIPCMmap(path string) (GraphRaw, error) {
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	var out *C.TgGraph
	st := C.tg_import_ipc_mmap(cPath, &out)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(out), nil
}

func ScanIPC(path string, chunkNodes int) (GraphRaw, error) {
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	var out *C.TgGraph
	st := C.tg_scan_ipc(cPath, C.size_t(chunkNodes), &out)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(out), nil
}

func withPGEdgeOptions(opts PGEdgeOpts, fn func(*C.TgPgEdgeOptions) C.TgStatus) C.TgStatus {
	var cNodesQuery, cCacheDir *C.char
	if opts.NodesQuery != "" {
		cNodesQuery = C.CString(opts.NodesQuery)
		defer C.free(unsafe.Pointer(cNodesQuery))
	}
	if opts.CacheDir != "" {
		cCacheDir = C.CString(opts.CacheDir)
		defer C.free(unsafe.Pointer(cCacheDir))
	}
	var hint C.size_t
	if opts.NumNodesHint > 0 {
		hint = C.size_t(opts.NumNodesHint)
	}
	var chunk C.size_t
	if opts.ChunkNodes > 0 {
		chunk = C.size_t(opts.ChunkNodes)
	}
	cOpts := C.TgPgEdgeOptions{
		directed:        C.bool(opts.Directed),
		direct_node_ids: C.bool(opts.DirectNodeIDs),
		num_nodes_hint:  hint,
		nodes_query:     cNodesQuery,
		chunk_nodes:     chunk,
		cache_dir:       cCacheDir,
	}
	return fn(&cOpts)
}

func ImportPG(dsn, query string, directed bool) (GraphRaw, error) {
	cDSN := C.CString(dsn)
	defer C.free(unsafe.Pointer(cDSN))
	cQuery := C.CString(query)
	defer C.free(unsafe.Pointer(cQuery))
	var outG *C.TgGraph
	st := C.tg_import_pg(cDSN, cQuery, C.bool(directed), &outG)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(outG), nil
}

func ImportPGWithOptions(dsn, query string, opts PGEdgeOpts) (GraphRaw, error) {
	cDSN := C.CString(dsn)
	defer C.free(unsafe.Pointer(cDSN))
	cQuery := C.CString(query)
	defer C.free(unsafe.Pointer(cQuery))
	var outG *C.TgGraph
	st := withPGEdgeOptions(opts, func(cOpts *C.TgPgEdgeOptions) C.TgStatus {
		return C.tg_import_pg_ex(cDSN, cQuery, cOpts, &outG)
	})
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(outG), nil
}

func ScanPG(dsn, query string, opts PGEdgeOpts) (GraphRaw, error) {
	cDSN := C.CString(dsn)
	defer C.free(unsafe.Pointer(cDSN))
	cQuery := C.CString(query)
	defer C.free(unsafe.Pointer(cQuery))
	var outG *C.TgGraph
	st := withPGEdgeOptions(opts, func(cOpts *C.TgPgEdgeOptions) C.TgStatus {
		return C.tg_scan_pg(cDSN, cQuery, cOpts, &outG)
	})
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(outG), nil
}

func EncodeFeaturesCSR(numNodes int, indptr []int64, indices []uint32, weightedIdf bool) (FeatureSetRaw, error) {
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
		return FeatureSetRaw{}, statusErr(st)
	}
	return wrapFeatureSet(outFeat), nil
}

func withFeatureOptions(opts FeatureCSVOpts, fn func(*C.TgCsvFeatureOptions) C.TgStatus) C.TgStatus {
	var nodeCol, featuresCol, cacheDir *C.char
	if opts.NodeCol != "" {
		nodeCol = C.CString(opts.NodeCol)
		defer C.free(unsafe.Pointer(nodeCol))
	}
	if opts.FeaturesCol != "" {
		featuresCol = C.CString(opts.FeaturesCol)
		defer C.free(unsafe.Pointer(featuresCol))
	}
	if opts.CacheDir != "" {
		cacheDir = C.CString(opts.CacheDir)
		defer C.free(unsafe.Pointer(cacheDir))
	}
	cOpts := C.TgCsvFeatureOptions{
		has_header:   C.bool(opts.HasHeader),
		delimiter:    C.uint8_t(opts.Delimiter),
		item_sep:     C.uint8_t(opts.ItemSep),
		weighted_idf: C.bool(opts.WeightedIDF),
		node_col:     nodeCol,
		features_col: featuresCol,
		tile_nodes:   C.size_t(opts.TileNodes),
		cache_dir:    cacheDir,
	}
	return fn(&cOpts)
}

func LoadFeaturesCSV(path string, opts FeatureCSVOpts) (FeatureSetRaw, error) {
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	var out *C.TgFeatureSet
	st := withFeatureOptions(opts, func(cOpts *C.TgCsvFeatureOptions) C.TgStatus {
		return C.tg_load_features_csv_ex(cPath, cOpts, &out)
	})
	if st != C.TG_STATUS_OK {
		return FeatureSetRaw{}, statusErr(st)
	}
	return wrapFeatureSet(out), nil
}

func ScanFeaturesCSV(path string, opts FeatureCSVOpts) (FeatureSetRaw, error) {
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	var out *C.TgFeatureSet
	st := withFeatureOptions(opts, func(cOpts *C.TgCsvFeatureOptions) C.TgStatus {
		return C.tg_scan_features_csv(cPath, cOpts, &out)
	})
	if st != C.TG_STATUS_OK {
		return FeatureSetRaw{}, statusErr(st)
	}
	return wrapFeatureSet(out), nil
}

func LoadFeaturesParquet(path, nodeCol, featuresCol string, weightedIDF bool) (FeatureSetRaw, error) {
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	cNode := C.CString(nodeCol)
	defer C.free(unsafe.Pointer(cNode))
	cFeatures := C.CString(featuresCol)
	defer C.free(unsafe.Pointer(cFeatures))
	var out *C.TgFeatureSet
	st := C.tg_load_features_parquet(cPath, cNode, cFeatures, C.bool(weightedIDF), &out)
	if st != C.TG_STATUS_OK {
		return FeatureSetRaw{}, statusErr(st)
	}
	return wrapFeatureSet(out), nil
}

func FeaturesDimensions(ptr unsafe.Pointer) (int, int, error) {
	var nodes, features C.size_t
	st := C.tg_features_dimensions((*C.TgFeatureSet)(ptr), &nodes, &features)
	if st != C.TG_STATUS_OK {
		return 0, 0, statusErr(st)
	}
	return int(nodes), int(features), nil
}

func FeaturesIsDiskScanned(ptr unsafe.Pointer) (bool, error) {
	var disk C.bool
	st := C.tg_features_is_disk_scanned((*C.TgFeatureSet)(ptr), &disk)
	if st != C.TG_STATUS_OK {
		return false, statusErr(st)
	}
	return bool(disk), nil
}

func FeaturesImplicitPPR(ptr unsafe.Pointer, seeds []uint32, alpha float32, maxIters uint32, tol float32, engine int) ([]float32, []float32, error) {
	seed := seedsPtr(seeds)
	var nodeScores, featureScores C.TgF32Buffer
	st := C.tg_features_implicit_ppr((*C.TgFeatureSet)(ptr), seed, C.size_t(len(seeds)), C.float(alpha), C.uint32_t(maxIters), C.float(tol), C.TgEngine(engine), &nodeScores, &featureScores)
	if st != C.TG_STATUS_OK {
		return nil, nil, statusErr(st)
	}
	return takeF32(nodeScores), takeF32(featureScores), nil
}

func BuildJaccard(featPtr unsafe.Pointer, opts BuildOpts) (GraphRaw, error) {
	var cOut *C.char
	if opts.OutDir != "" {
		cOut = C.CString(opts.OutDir)
		defer C.free(unsafe.Pointer(cOut))
	}
	var outG *C.TgGraph
	st := C.tg_build_jaccard(
		(*C.TgFeatureSet)(featPtr),
		C.size_t(opts.TopK),
		C.float(opts.Threshold),
		cOut,
		C.TgEngine(opts.Engine),
		&outG,
	)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(outG), nil
}

func BuildMinHash(featPtr unsafe.Pointer, opts BuildOpts) (GraphRaw, error) {
	var cOut *C.char
	if opts.OutDir != "" {
		cOut = C.CString(opts.OutDir)
		defer C.free(unsafe.Pointer(cOut))
	}
	var outG *C.TgGraph
	st := C.tg_build_minhash(
		(*C.TgFeatureSet)(featPtr),
		C.size_t(opts.TopK),
		C.float(opts.Threshold),
		cOut,
		C.TgEngine(opts.Engine),
		&outG,
	)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(outG), nil
}

func LoadVectors(flatData []float32, dim int) (VectorSetRaw, error) {
	var dataPtr *C.float
	if len(flatData) > 0 {
		dataPtr = (*C.float)(unsafe.Pointer(&flatData[0]))
	}
	var outVec *C.TgVectorSet
	st := C.tg_load_vectors(dataPtr, C.size_t(len(flatData)), C.size_t(dim), &outVec)
	if st != C.TG_STATUS_OK {
		return VectorSetRaw{}, statusErr(st)
	}
	return VectorSetRaw{
		Ptr:   unsafe.Pointer(outVec),
		Nodes: len(flatData) / dim,
		Dim:   dim,
		Release: func() {
			C.tg_vectors_free(outVec)
		},
	}, nil
}

func LoadVectorsPG(dsn, query string) (VectorSetRaw, error) {
	cDSN := C.CString(dsn)
	defer C.free(unsafe.Pointer(cDSN))
	cQuery := C.CString(query)
	defer C.free(unsafe.Pointer(cQuery))
	var outVec *C.TgVectorSet
	var nNodes, dim C.size_t
	st := C.tg_load_vectors_pg(cDSN, cQuery, &outVec, &nNodes, &dim)
	if st != C.TG_STATUS_OK {
		return VectorSetRaw{}, statusErr(st)
	}
	return VectorSetRaw{
		Ptr:   unsafe.Pointer(outVec),
		Nodes: int(nNodes),
		Dim:   int(dim),
		Release: func() {
			C.tg_vectors_free(outVec)
		},
	}, nil
}

func BuildCosineKNN(vecPtr unsafe.Pointer, opts BuildOpts) (GraphRaw, error) {
	var cOut *C.char
	if opts.OutDir != "" {
		cOut = C.CString(opts.OutDir)
		defer C.free(unsafe.Pointer(cOut))
	}
	var outG *C.TgGraph
	st := C.tg_build_cosine_knn(
		(*C.TgVectorSet)(vecPtr),
		C.size_t(opts.TopK),
		C.float(opts.Threshold),
		cOut,
		C.TgEngine(opts.Engine),
		&outG,
	)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(outG), nil
}

func BuildCosineKNNF16(vecPtr unsafe.Pointer, opts BuildOpts) (GraphRaw, error) {
	var cOut *C.char
	if opts.OutDir != "" {
		cOut = C.CString(opts.OutDir)
		defer C.free(unsafe.Pointer(cOut))
	}
	var outG *C.TgGraph
	st := C.tg_build_cosine_knn_f16(
		(*C.TgVectorSet)(vecPtr),
		C.size_t(opts.TopK),
		C.float(opts.Threshold),
		cOut,
		C.TgEngine(opts.Engine),
		&outG,
	)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(outG), nil
}

func GraphRefreshStats(ptr unsafe.Pointer) (int, int, bool, float64, error) {
	var n, e C.size_t
	var dir C.bool
	var dens C.double
	st := C.tg_graph_stats(graphPtr(ptr), &n, &e, &dir, &dens)
	if st != C.TG_STATUS_OK {
		return 0, 0, false, 0, statusErr(st)
	}
	return int(n), int(e), bool(dir), float64(dens), nil
}

func GraphDegree(ptr unsafe.Pointer, node uint32) (uint32, error) {
	var degree C.uint32_t
	st := C.tg_graph_degree(graphPtr(ptr), C.size_t(node), &degree)
	if st != C.TG_STATUS_OK {
		return 0, statusErr(st)
	}
	return uint32(degree), nil
}

func GraphEdgeWeight(ptr unsafe.Pointer, src, dst uint32) (float32, bool, error) {
	var exists C.bool
	var weight C.float
	st := C.tg_graph_has_edge(graphPtr(ptr), C.size_t(src), C.size_t(dst), &exists, &weight)
	if st != C.TG_STATUS_OK {
		return 0, false, statusErr(st)
	}
	return float32(weight), bool(exists), nil
}

func GraphNeighbors(ptr unsafe.Pointer, node uint32) ([]uint32, []float32, error) {
	var ids C.TgU32Buffer
	var weights C.TgF32Buffer
	st := C.tg_graph_neighbors(graphPtr(ptr), C.size_t(node), &ids, &weights)
	if st != C.TG_STATUS_OK {
		return nil, nil, statusErr(st)
	}
	return takeU32(ids), takeF32(weights), nil
}

func GraphDegreeHistogram(ptr unsafe.Pointer) ([]uint64, error) {
	var buf C.TgU64Buffer
	st := C.tg_graph_degree_histogram(graphPtr(ptr), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeU64(buf), nil
}

func rawCSR(ptr unsafe.Pointer) (int64, int64, *C.int64_t, *C.uint32_t, *C.float, error) {
	var nodes, edges C.size_t
	var indptr *C.int64_t
	var indices *C.uint32_t
	var weights *C.float
	st := C.tg_graph_as_raw_csr(graphPtr(ptr), &nodes, &edges, &indptr, &indices, &weights)
	if st != C.TG_STATUS_OK {
		return 0, 0, nil, nil, nil, statusErr(st)
	}
	return int64(nodes), int64(edges), indptr, indices, weights, nil
}

func GraphIndPtr(ptr unsafe.Pointer) ([]int64, error) {
	nodes, _, indptr, _, _, err := rawCSR(ptr)
	if err != nil {
		return nil, err
	}
	out := make([]int64, nodes+1)
	copy(out, unsafe.Slice((*int64)(unsafe.Pointer(indptr)), nodes+1))
	return out, nil
}

func GraphIndices(ptr unsafe.Pointer) ([]uint32, error) {
	_, edges, _, indices, _, err := rawCSR(ptr)
	if err != nil {
		return nil, err
	}
	out := make([]uint32, edges)
	copy(out, unsafe.Slice((*uint32)(unsafe.Pointer(indices)), edges))
	return out, nil
}

func GraphWeights(ptr unsafe.Pointer) ([]float32, error) {
	_, edges, _, _, weights, err := rawCSR(ptr)
	if err != nil {
		return nil, err
	}
	out := make([]float32, edges)
	copy(out, unsafe.Slice((*float32)(unsafe.Pointer(weights)), edges))
	return out, nil
}

func GraphNodeNames(ptr unsafe.Pointer) ([]string, error) {
	var names **C.char
	var count C.size_t
	st := C.tg_graph_node_names(graphPtr(ptr), &names, &count)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	if names == nil || count == 0 {
		return nil, nil
	}
	defer C.tg_node_names_free(names, count)
	out := make([]string, int(count))
	slice := unsafe.Slice(names, int(count))
	for i := 0; i < int(count); i++ {
		out[i] = C.GoString(slice[i])
	}
	return out, nil
}

func GraphSubgraph(ptr unsafe.Pointer, seeds []uint32, hops int) (GraphRaw, error) {
	seedPtr := seedsPtr(seeds)
	var outSub *C.TgGraph
	st := C.tg_graph_subgraph(graphPtr(ptr), seedPtr, C.size_t(len(seeds)), C.size_t(hops), &outSub)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(outSub), nil
}

func GraphTranspose(ptr unsafe.Pointer) (GraphRaw, error) {
	var out *C.TgGraph
	st := C.tg_graph_transpose(graphPtr(ptr), &out)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(out), nil
}

func GraphInducedSubgraph(ptr unsafe.Pointer, nodes []uint32) (GraphRaw, error) {
	seed := seedsPtr(nodes)
	var out *C.TgGraph
	st := C.tg_graph_induced_subgraph(graphPtr(ptr), seed, C.size_t(len(nodes)), &out)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(out), nil
}

func GraphFilterEdges(ptr unsafe.Pointer, minWeight float32) (GraphRaw, error) {
	var out *C.TgGraph
	st := C.tg_graph_filter_edges(graphPtr(ptr), C.float(minWeight), &out)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(out), nil
}

func GraphFilterTimeWindow(ptr unsafe.Pointer, minTsMs, maxTsMs int64) (GraphRaw, error) {
	var out *C.TgGraph
	st := C.tg_graph_filter_time_window(graphPtr(ptr), C.int64_t(minTsMs), C.int64_t(maxTsMs), &out)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(out), nil
}

func GraphAddEdges(ptr unsafe.Pointer, edges []EdgeItem) error {
	count := len(edges)
	src := make([]C.uint32_t, count)
	dst := make([]C.uint32_t, count)
	weights := make([]C.float, count)
	for i, e := range edges {
		src[i] = C.uint32_t(e.Src)
		dst[i] = C.uint32_t(e.Dst)
		weights[i] = C.float(e.Weight)
	}
	var srcPtr, dstPtr *C.uint32_t
	var wtPtr *C.float
	if count > 0 {
		srcPtr = &src[0]
		dstPtr = &dst[0]
		wtPtr = &weights[0]
	}
	st := C.tg_graph_add_edges(graphPtr(ptr), srcPtr, dstPtr, wtPtr, C.size_t(count))
	if st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func GraphAddTemporalEdges(ptr unsafe.Pointer, edges []TemporalEdgeItem) error {
	count := len(edges)
	src := make([]C.uint32_t, count)
	dst := make([]C.uint32_t, count)
	weights := make([]C.float, count)
	timestamps := make([]C.int64_t, count)
	for i, e := range edges {
		src[i] = C.uint32_t(e.Src)
		dst[i] = C.uint32_t(e.Dst)
		weights[i] = C.float(e.Weight)
		timestamps[i] = C.int64_t(e.TimestampMs)
	}
	var srcPtr, dstPtr *C.uint32_t
	var wtPtr *C.float
	var tsPtr *C.int64_t
	if count > 0 {
		srcPtr = &src[0]
		dstPtr = &dst[0]
		wtPtr = &weights[0]
		tsPtr = &timestamps[0]
	}
	st := C.tg_graph_add_temporal_edges(graphPtr(ptr), srcPtr, dstPtr, wtPtr, tsPtr, C.size_t(count))
	if st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func GraphRemoveEdges(ptr unsafe.Pointer, edges []EdgeItem) error {
	count := len(edges)
	src := make([]C.uint32_t, count)
	dst := make([]C.uint32_t, count)
	for i, e := range edges {
		src[i] = C.uint32_t(e.Src)
		dst[i] = C.uint32_t(e.Dst)
	}
	var srcPtr, dstPtr *C.uint32_t
	if count > 0 {
		srcPtr = &src[0]
		dstPtr = &dst[0]
	}
	st := C.tg_graph_remove_edges(graphPtr(ptr), srcPtr, dstPtr, C.size_t(count))
	if st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func GraphCompact(ptr unsafe.Pointer) error {
	st := C.tg_graph_compact(graphPtr(ptr))
	if st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func GraphPendingDeltaEdges(ptr unsafe.Pointer) (int, error) {
	var pending C.size_t
	st := C.tg_graph_pending_delta_edges(graphPtr(ptr), &pending)
	if st != C.TG_STATUS_OK {
		return 0, statusErr(st)
	}
	return int(pending), nil
}

func GraphCompactToIPC(ptr unsafe.Pointer, ipcPath string) error {
	cPath := C.CString(ipcPath)
	defer C.free(unsafe.Pointer(cPath))
	st := C.tg_graph_compact_to_ipc(graphPtr(ptr), cPath)
	if st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func GraphExportCSV(ptr unsafe.Pointer, path string, maxEdges int) error {
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	st := C.tg_export_csv(graphPtr(ptr), cPath, C.size_t(maxEdges))
	if st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func GraphExportGraphAr(ptr unsafe.Pointer, dir string, chunkNodes int) error {
	cDir := C.CString(dir)
	defer C.free(unsafe.Pointer(cDir))
	st := C.tg_export_graphar(graphPtr(ptr), cDir, C.size_t(chunkNodes))
	if st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func GraphExportIPC(ptr unsafe.Pointer, path string) error {
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	st := C.tg_export_ipc(graphPtr(ptr), cPath)
	if st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func ExportPG(ptr unsafe.Pointer, dsn, table string) (int, error) {
	cDSN := C.CString(dsn)
	defer C.free(unsafe.Pointer(cDSN))
	cTable := C.CString(table)
	defer C.free(unsafe.Pointer(cTable))
	var rows C.size_t
	st := C.tg_export_pg(graphPtr(ptr), cDSN, cTable, &rows)
	if st != C.TG_STATUS_OK {
		return 0, statusErr(st)
	}
	return int(rows), nil
}

func ExportNodeScoresPG(ptr unsafe.Pointer, dsn, table string, scores []float32) (int, error) {
	cDSN := C.CString(dsn)
	defer C.free(unsafe.Pointer(cDSN))
	cTable := C.CString(table)
	defer C.free(unsafe.Pointer(cTable))
	var scoresPtr *C.float
	if len(scores) > 0 {
		scoresPtr = (*C.float)(unsafe.Pointer(&scores[0]))
	}
	var rows C.size_t
	st := C.tg_export_node_scores_pg(graphPtr(ptr), cDSN, cTable, scoresPtr, C.size_t(len(scores)), &rows)
	if st != C.TG_STATUS_OK {
		return 0, statusErr(st)
	}
	return int(rows), nil
}

func ExportNodeLabelsPG(ptr unsafe.Pointer, dsn, table string, labels []uint32) (int, error) {
	cDSN := C.CString(dsn)
	defer C.free(unsafe.Pointer(cDSN))
	cTable := C.CString(table)
	defer C.free(unsafe.Pointer(cTable))
	var labelsPtr *C.uint32_t
	if len(labels) > 0 {
		labelsPtr = (*C.uint32_t)(unsafe.Pointer(&labels[0]))
	}
	var rows C.size_t
	st := C.tg_export_node_labels_pg(graphPtr(ptr), cDSN, cTable, labelsPtr, C.size_t(len(labels)), &rows)
	if st != C.TG_STATUS_OK {
		return 0, statusErr(st)
	}
	return int(rows), nil
}

func ExportHTML(ptr unsafe.Pointer, htmlPath string, numNodes int, opts HTMLExportOpts) error {
	if (len(opts.CoordsX) == 0) != (len(opts.CoordsY) == 0) {
		return fmt.Errorf("tidegraph: both CoordsX and CoordsY must be provided together")
	}
	if (len(opts.CoordsX) > 0 && (len(opts.CoordsX) != numNodes || len(opts.CoordsY) != numNodes)) ||
		(len(opts.Communities) > 0 && len(opts.Communities) != numNodes) ||
		(len(opts.NodeScores) > 0 && len(opts.NodeScores) != numNodes) {
		return fmt.Errorf("tidegraph: HTMLExportOptions slices must match graph node count (%d)", numNodes)
	}
	cPath := C.CString(htmlPath)
	defer C.free(unsafe.Pointer(cPath))
	var cxPtr, cyPtr, scPtr *C.float
	var cmPtr *C.uint32_t
	if len(opts.CoordsX) > 0 {
		cxPtr = (*C.float)(unsafe.Pointer(&opts.CoordsX[0]))
		cyPtr = (*C.float)(unsafe.Pointer(&opts.CoordsY[0]))
	}
	if len(opts.Communities) > 0 {
		cmPtr = (*C.uint32_t)(unsafe.Pointer(&opts.Communities[0]))
	}
	if len(opts.NodeScores) > 0 {
		scPtr = (*C.float)(unsafe.Pointer(&opts.NodeScores[0]))
	}
	st := C.tg_export_html(
		graphPtr(ptr),
		cPath,
		C.size_t(opts.MaxNodes),
		C.size_t(opts.MaxEdges),
		cxPtr,
		cyPtr,
		cmPtr,
		scPtr,
		C.size_t(numNodes),
	)
	if st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func GraphLayoutForceAtlas2(ptr unsafe.Pointer, iterations uint32, communities []uint32) ([]float32, []float32, error) {
	var outX, outY C.TgF32Buffer
	var cmPtr *C.uint32_t
	if len(communities) > 0 {
		cmPtr = (*C.uint32_t)(unsafe.Pointer(&communities[0]))
	}
	st := C.tg_graph_layout_forceatlas2(
		graphPtr(ptr),
		C.uint32_t(iterations),
		cmPtr,
		C.size_t(len(communities)),
		&outX,
		&outY,
	)
	if st != C.TG_STATUS_OK {
		return nil, nil, statusErr(st)
	}
	return takeF32(outX), takeF32(outY), nil
}

func GraphPageRank(ptr unsafe.Pointer, alpha float32, maxIters uint32, tolL1 float32, engine int) ([]float32, error) {
	var buf C.TgF32Buffer
	st := C.tg_graph_pagerank(graphPtr(ptr), C.float(alpha), C.uint32_t(maxIters), C.float(tolL1), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeF32(buf), nil
}

func GraphPPR(ptr unsafe.Pointer, seeds []uint32, alpha float32, maxIters uint32, tol float32, engine int) ([]float32, error) {
	seed := seedsPtr(seeds)
	var buf C.TgF32Buffer
	st := C.tg_graph_ppr(graphPtr(ptr), seed, C.size_t(len(seeds)), C.float(alpha), C.uint32_t(maxIters), C.float(tol), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeF32(buf), nil
}

func GraphHITS(ptr unsafe.Pointer, maxIters uint32, tol float32, engine int) ([]float32, []float32, error) {
	var hubs, authorities C.TgF32Buffer
	st := C.tg_graph_hits(graphPtr(ptr), C.uint32_t(maxIters), C.float(tol), C.TgEngine(engine), &hubs, &authorities)
	if st != C.TG_STATUS_OK {
		return nil, nil, statusErr(st)
	}
	return takeF32(hubs), takeF32(authorities), nil
}

func GraphDegreeCentrality(ptr unsafe.Pointer, weighted bool, engine int) ([]float32, error) {
	var buf C.TgF32Buffer
	st := C.tg_graph_degree_centrality(graphPtr(ptr), C.bool(weighted), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeF32(buf), nil
}

func GraphEigenvectorCentrality(ptr unsafe.Pointer, maxIters uint32, tol float32, engine int) ([]float32, error) {
	var buf C.TgF32Buffer
	st := C.tg_graph_eigenvector_centrality(graphPtr(ptr), C.uint32_t(maxIters), C.float(tol), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeF32(buf), nil
}

func GraphKatzCentrality(ptr unsafe.Pointer, alpha, beta float32, maxIters uint32, tol float32, engine int) ([]float32, error) {
	var buf C.TgF32Buffer
	st := C.tg_graph_katz_centrality(graphPtr(ptr), C.float(alpha), C.float(beta), C.uint32_t(maxIters), C.float(tol), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeF32(buf), nil
}

func GraphBetweenness(ptr unsafe.Pointer, kSamples int, normalized bool, engine int) ([]float32, error) {
	var buf C.TgF32Buffer
	st := C.tg_graph_betweenness_centrality(graphPtr(ptr), C.size_t(kSamples), C.bool(normalized), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeF32(buf), nil
}

func GraphCloseness(ptr unsafe.Pointer, kSamples int, engine int) ([]float32, error) {
	var buf C.TgF32Buffer
	st := C.tg_graph_closeness_centrality(graphPtr(ptr), C.size_t(kSamples), C.bool(false), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeF32(buf), nil
}

func GraphHarmonic(ptr unsafe.Pointer, kSamples int, engine int) ([]float32, error) {
	var buf C.TgF32Buffer
	st := C.tg_graph_harmonic_centrality(graphPtr(ptr), C.size_t(kSamples), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeF32(buf), nil
}

func GraphBFS(ptr unsafe.Pointer, source uint32, engine int) ([]uint32, error) {
	var buf C.TgU32Buffer
	st := C.tg_graph_bfs(graphPtr(ptr), C.uint32_t(source), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeU32(buf), nil
}

func GraphSSSP(ptr unsafe.Pointer, source uint32, delta float32, engine int) ([]float32, error) {
	var buf C.TgF32Buffer
	st := C.tg_graph_sssp(graphPtr(ptr), C.uint32_t(source), C.float(delta), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeF32(buf), nil
}

func GraphAStar(ptr unsafe.Pointer, source, target uint32, engine int) (AStarResultRaw, error) {
	var found C.bool
	var distance C.float
	var path C.TgU32Buffer
	st := C.tg_graph_astar(graphPtr(ptr), C.uint32_t(source), C.uint32_t(target), C.TgEngine(engine), &found, &distance, &path)
	if st != C.TG_STATUS_OK {
		return AStarResultRaw{}, statusErr(st)
	}
	return AStarResultRaw{Found: bool(found), Distance: float32(distance), Path: takeU32(path)}, nil
}

func GraphWCC(ptr unsafe.Pointer, engine int) ([]uint32, error) {
	var buf C.TgU32Buffer
	st := C.tg_graph_wcc(graphPtr(ptr), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeU32(buf), nil
}

func GraphSCC(ptr unsafe.Pointer, engine int) ([]uint32, error) {
	var buf C.TgU32Buffer
	st := C.tg_graph_scc(graphPtr(ptr), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeU32(buf), nil
}

func GraphToposort(ptr unsafe.Pointer, engine int) ([]uint32, error) {
	var buf C.TgU32Buffer
	st := C.tg_graph_toposort(graphPtr(ptr), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeU32(buf), nil
}

func GraphLeiden(ptr unsafe.Pointer, resolution float32, engine int) ([]uint32, float64, error) {
	var buf C.TgU32Buffer
	var numComm C.size_t
	var mod C.double
	st := C.tg_graph_leiden(graphPtr(ptr), C.float(resolution), C.TgEngine(engine), &buf, &numComm, &mod)
	if st != C.TG_STATUS_OK {
		return nil, 0, statusErr(st)
	}
	return takeU32(buf), float64(mod), nil
}

func GraphLouvain(ptr unsafe.Pointer, resolution float32, engine int) ([]uint32, float64, error) {
	var labels C.TgU32Buffer
	var communities C.size_t
	var modularity C.double
	st := C.tg_graph_louvain(graphPtr(ptr), C.float(resolution), C.TgEngine(engine), &labels, &communities, &modularity)
	if st != C.TG_STATUS_OK {
		return nil, 0, statusErr(st)
	}
	return takeU32(labels), float64(modularity), nil
}

func GraphLPA(ptr unsafe.Pointer, maxIters uint32, engine int) ([]uint32, int, error) {
	var labels C.TgU32Buffer
	var communities C.size_t
	st := C.tg_graph_lpa(graphPtr(ptr), C.uint32_t(maxIters), C.TgEngine(engine), &labels, &communities)
	if st != C.TG_STATUS_OK {
		return nil, 0, statusErr(st)
	}
	return takeU32(labels), int(communities), nil
}

func GraphKCore(ptr unsafe.Pointer, engine int) ([]uint32, error) {
	var buf C.TgU32Buffer
	st := C.tg_graph_k_core(graphPtr(ptr), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeU32(buf), nil
}

func GraphTriangles(ptr unsafe.Pointer, engine int) (TriangleStatsRaw, error) {
	var total C.uint64_t
	var perNode C.TgU64Buffer
	var clustering C.TgF32Buffer
	st := C.tg_graph_triangles(graphPtr(ptr), C.TgEngine(engine), &total, &perNode, &clustering)
	if st != C.TG_STATUS_OK {
		return TriangleStatsRaw{}, statusErr(st)
	}
	return TriangleStatsRaw{
		Total:           uint64(total),
		PerNode:         takeU64(perNode),
		LocalClustering: takeF32(clustering),
	}, nil
}

func GraphClusteringCoefficient(ptr unsafe.Pointer, engine int) ([]float32, error) {
	var buf C.TgF32Buffer
	st := C.tg_graph_clustering_coefficient(graphPtr(ptr), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeF32(buf), nil
}

func GraphMST(ptr unsafe.Pointer, engine int) ([]EdgeItem, error) {
	var src, dst C.TgU32Buffer
	var weights C.TgF32Buffer
	st := C.tg_graph_mst(graphPtr(ptr), C.TgEngine(engine), &src, &dst, &weights)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	srcValues := takeU32(src)
	dstValues := takeU32(dst)
	weightValues := takeF32(weights)
	edges := make([]EdgeItem, len(srcValues))
	for i := range srcValues {
		edges[i] = EdgeItem{Src: srcValues[i], Dst: dstValues[i], Weight: weightValues[i]}
	}
	return edges, nil
}

func GraphArticulationPoints(ptr unsafe.Pointer, engine int) ([]uint32, error) {
	var buf C.TgU32Buffer
	st := C.tg_graph_articulation_points(graphPtr(ptr), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeU32(buf), nil
}

func GraphBridges(ptr unsafe.Pointer, engine int) ([]EdgeItem, error) {
	var src, dst C.TgU32Buffer
	st := C.tg_graph_bridges(graphPtr(ptr), C.TgEngine(engine), &src, &dst)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	srcValues := takeU32(src)
	dstValues := takeU32(dst)
	edges := make([]EdgeItem, len(srcValues))
	for i := range srcValues {
		edges[i] = EdgeItem{Src: srcValues[i], Dst: dstValues[i], Weight: 1}
	}
	return edges, nil
}

func GraphBellmanFord(ptr unsafe.Pointer, source uint32, engine int) (BellmanFordResultRaw, error) {
	var hasNeg C.bool
	var dists C.TgF32Buffer
	var preds C.TgU32Buffer
	st := C.tg_graph_bellman_ford(graphPtr(ptr), C.uint32_t(source), C.TgEngine(engine), &hasNeg, &dists, &preds)
	if st != C.TG_STATUS_OK {
		return BellmanFordResultRaw{}, statusErr(st)
	}
	return BellmanFordResultRaw{
		HasNegativeCycle: bool(hasNeg),
		Distances:        takeF32(dists),
		Predecessors:     takeU32(preds),
	}, nil
}

func GraphKShortestPaths(ptr unsafe.Pointer, source, target uint32, k int, engine int) ([]ShortestPathRaw, error) {
	if k < 0 {
		return nil, ErrInvalidConfig
	}
	var dists C.TgF32Buffer
	var offsets, nodes C.TgU32Buffer
	st := C.tg_graph_k_shortest_paths(
		graphPtr(ptr),
		C.uint32_t(source),
		C.uint32_t(target),
		C.size_t(k),
		C.TgEngine(engine),
		&dists,
		&offsets,
		&nodes,
	)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	distVals := takeF32(dists)
	offVals := takeU32(offsets)
	nodeVals := takeU32(nodes)
	out := make([]ShortestPathRaw, len(distVals))
	for i, d := range distVals {
		s := offVals[i]
		e := offVals[i+1]
		seg := make([]uint32, e-s)
		copy(seg, nodeVals[s:e])
		out[i] = ShortestPathRaw{Distance: d, Nodes: seg}
	}
	return out, nil
}

func GraphFindCycle(ptr unsafe.Pointer, hasSource bool, source uint32, engine int) ([]uint32, bool, error) {
	var hasCycle C.bool
	var cyc C.TgU32Buffer
	st := C.tg_graph_find_cycle(graphPtr(ptr), C.bool(hasSource), C.uint32_t(source), C.TgEngine(engine), &hasCycle, &cyc)
	if st != C.TG_STATUS_OK {
		return nil, false, statusErr(st)
	}
	return takeU32(cyc), bool(hasCycle), nil
}

func GraphMaxFlow(ptr unsafe.Pointer, source, sink uint32, engine int) (MaxFlowResultRaw, error) {
	var flow C.double
	var part C.TgByteBuffer
	st := C.tg_graph_max_flow(graphPtr(ptr), C.uint32_t(source), C.uint32_t(sink), C.TgEngine(engine), &flow, &part)
	if st != C.TG_STATUS_OK {
		return MaxFlowResultRaw{}, statusErr(st)
	}
	rawBytes := takeBytes(part)
	bools := make([]bool, len(rawBytes))
	for i, b := range rawBytes {
		bools[i] = b != 0
	}
	return MaxFlowResultRaw{MaxFlow: float64(flow), SourcePartition: bools}, nil
}

func GraphKTruss(ptr unsafe.Pointer, engine int) (KTrussResultRaw, error) {
	var maxTruss C.uint32_t
	var src, dst, truss C.TgU32Buffer
	st := C.tg_graph_k_truss(graphPtr(ptr), C.TgEngine(engine), &maxTruss, &src, &dst, &truss)
	if st != C.TG_STATUS_OK {
		return KTrussResultRaw{}, statusErr(st)
	}
	sv := takeU32(src)
	dv := takeU32(dst)
	tv := takeU32(truss)
	edges := make([]TrussEdgeRaw, len(sv))
	for i := range sv {
		edges[i] = TrussEdgeRaw{Src: sv[i], Dst: dv[i], Trussness: tv[i]}
	}
	return KTrussResultRaw{MaxTruss: uint32(maxTruss), Edges: edges}, nil
}

func GraphGreedyColoring(ptr unsafe.Pointer, engine int) (ColoringResultRaw, error) {
	var numColors C.uint32_t
	var colors C.TgU32Buffer
	st := C.tg_graph_greedy_coloring(graphPtr(ptr), C.TgEngine(engine), &numColors, &colors)
	if st != C.TG_STATUS_OK {
		return ColoringResultRaw{}, statusErr(st)
	}
	return ColoringResultRaw{NumColors: uint32(numColors), Colors: takeU32(colors)}, nil
}

func GraphLinkPrediction(ptr unsafe.Pointer, srcIDs, dstIDs []uint32, metric int, engine int) ([]float32, error) {
	if len(srcIDs) != len(dstIDs) {
		return nil, ErrInvalidConfig
	}
	var srcPtr, dstPtr *C.uint32_t
	if len(srcIDs) > 0 {
		srcPtr = (*C.uint32_t)(unsafe.Pointer(&srcIDs[0]))
		dstPtr = (*C.uint32_t)(unsafe.Pointer(&dstIDs[0]))
	}
	var scores C.TgF32Buffer
	st := C.tg_graph_link_prediction(
		graphPtr(ptr),
		srcPtr,
		dstPtr,
		C.size_t(len(srcIDs)),
		C.TgLinkPredictionMetric(metric),
		C.TgEngine(engine),
		&scores,
	)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeF32(scores), nil
}

func GraphMaxWeightMatching(ptr unsafe.Pointer, maxCardinality bool, engine int) (MatchingResultRaw, error) {
	var total C.double
	var src, dst C.TgU32Buffer
	var weights C.TgF32Buffer
	st := C.tg_graph_max_weight_matching(graphPtr(ptr), C.bool(maxCardinality), C.TgEngine(engine), &total, &src, &dst, &weights)
	if st != C.TG_STATUS_OK {
		return MatchingResultRaw{}, statusErr(st)
	}
	sv := takeU32(src)
	dv := takeU32(dst)
	wv := takeF32(weights)
	pairs := make([]EdgeItem, len(sv))
	for i := range sv {
		pairs[i] = EdgeItem{Src: sv[i], Dst: dv[i], Weight: wv[i]}
	}
	return MatchingResultRaw{TotalWeight: float64(total), Pairs: pairs}, nil
}

func GraphSteinerTree(ptr unsafe.Pointer, terminals []uint32, engine int) ([]EdgeItem, error) {
	var termPtr *C.uint32_t
	if len(terminals) > 0 {
		termPtr = (*C.uint32_t)(unsafe.Pointer(&terminals[0]))
	}
	var src, dst C.TgU32Buffer
	var weights C.TgF32Buffer
	st := C.tg_graph_steiner_tree(graphPtr(ptr), termPtr, C.size_t(len(terminals)), C.TgEngine(engine), &src, &dst, &weights)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	sv := takeU32(src)
	dv := takeU32(dst)
	wv := takeF32(weights)
	edges := make([]EdgeItem, len(sv))
	for i := range sv {
		edges[i] = EdgeItem{Src: sv[i], Dst: dv[i], Weight: wv[i]}
	}
	return edges, nil
}

func BuildFromKernelJSON(nodesJSON, specJSON string, engine int) (GraphRaw, error) {
	cNodes := C.CString(nodesJSON)
	defer C.free(unsafe.Pointer(cNodes))
	cSpec := C.CString(specJSON)
	defer C.free(unsafe.Pointer(cSpec))
	var out *C.TgGraph
	st := C.tg_build_from_kernel_json(cNodes, cSpec, C.TgEngine(engine), &out)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(out), nil
}

func GraphMapEdgesKernelJSON(ptr unsafe.Pointer, nodesJSON, specJSON string) (GraphRaw, error) {
	var cNodes *C.char
	if nodesJSON != "" {
		cNodes = C.CString(nodesJSON)
		defer C.free(unsafe.Pointer(cNodes))
	}
	cSpec := C.CString(specJSON)
	defer C.free(unsafe.Pointer(cSpec))
	var out *C.TgGraph
	st := C.tg_graph_map_edges_kernel_json(graphPtr(ptr), cNodes, cSpec, &out)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(out), nil
}

func GraphPropagateJSON(ptr unsafe.Pointer, specJSON string, engine int) (*PropagateResultRaw, error) {
	cSpec := C.CString(specJSON)
	defer C.free(unsafe.Pointer(cSpec))
	var outStates C.TgF32Buffer
	var outCh C.size_t
	var outIters C.uint32_t
	var outRes C.float
	st := C.tg_graph_propagate_json(
		graphPtr(ptr),
		cSpec,
		C.TgEngine(engine),
		&outStates,
		&outCh,
		&outIters,
		&outRes,
	)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return &PropagateResultRaw{
		States:     takeF32(outStates),
		Channels:   int(outCh),
		Iterations: uint32(outIters),
		ResidualL1: float32(outRes),
	}, nil
}

func NewImplicitGraph(numNodes, dim int, queryFactors, keyFactors []float32, featureMapJSON string) (ImplicitGraphRaw, error) {
	var qPtr, kPtr *C.float
	if len(queryFactors) > 0 {
		qPtr = (*C.float)(unsafe.Pointer(&queryFactors[0]))
	}
	if len(keyFactors) > 0 {
		kPtr = (*C.float)(unsafe.Pointer(&keyFactors[0]))
	}
	var cFm *C.char
	if featureMapJSON != "" {
		cFm = C.CString(featureMapJSON)
		defer C.free(unsafe.Pointer(cFm))
	}
	var out *C.TgImplicitGraph
	st := C.tg_implicit_graph_create(
		C.size_t(numNodes),
		C.size_t(dim),
		qPtr,
		C.size_t(len(queryFactors)),
		kPtr,
		C.size_t(len(keyFactors)),
		cFm,
		&out,
	)
	if st != C.TG_STATUS_OK {
		return ImplicitGraphRaw{}, statusErr(st)
	}
	raw := unsafe.Pointer(out)
	return ImplicitGraphRaw{
		Ptr: raw,
		Release: func() {
			C.tg_implicit_graph_free((*C.TgImplicitGraph)(raw))
		},
		Nodes: numNodes,
		Dim:   dim,
	}, nil
}

func ImplicitGraphPageRank(ptr unsafe.Pointer, seeds []uint32, alpha float32, maxIters uint32, tolL1 float32) ([]float32, error) {
	var sPtr *C.uint32_t
	if len(seeds) > 0 {
		sPtr = (*C.uint32_t)(unsafe.Pointer(&seeds[0]))
	}
	var outScores C.TgF32Buffer
	st := C.tg_implicit_graph_pagerank(
		(*C.TgImplicitGraph)(ptr),
		sPtr,
		C.size_t(len(seeds)),
		C.float(alpha),
		C.uint32_t(maxIters),
		C.float(tolL1),
		&outScores,
	)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeF32(outScores), nil
}

func ImplicitGraphHITS(ptr unsafe.Pointer, maxIters uint32, tol float32) ([]float32, []float32, error) {
	var h, a C.TgF32Buffer
	st := C.tg_implicit_graph_hits((*C.TgImplicitGraph)(ptr), C.uint32_t(maxIters), C.float(tol), &h, &a)
	if st != C.TG_STATUS_OK {
		return nil, nil, statusErr(st)
	}
	return takeF32(h), takeF32(a), nil
}

func ImplicitGraphMaterializeTopK(ptr unsafe.Pointer, topK int, thresholdTau float32) (GraphRaw, error) {
	var out *C.TgGraph
	st := C.tg_implicit_graph_materialize_topk((*C.TgImplicitGraph)(ptr), C.size_t(topK), C.float(thresholdTau), &out)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(out), nil
}

func HasPostgresBackend() bool {
	return bool(C.tg_has_postgres_backend())
}

func HasRedbBackend() bool {
	return bool(C.tg_has_redb_backend())
}

func HasObjectStoreBackend() bool {
	return bool(C.tg_has_object_store_backend())
}

func ImportGraphArURI(uri string) (GraphRaw, error) {
	cURI := C.CString(uri)
	defer C.free(unsafe.Pointer(cURI))
	var out *C.TgGraph
	st := C.tg_import_graphar_uri(cURI, &out)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(out), nil
}

func ImportTypedEdges(edges []TypedEdgeItem, nodeTypes []uint16, directed bool, numNodes int) (GraphRaw, error) {
	count := len(edges)
	src := make([]C.uint32_t, count)
	dst := make([]C.uint32_t, count)
	weights := make([]C.float, count)
	edgeTypes := make([]C.uint16_t, count)
	edgeSeqs := make([]C.int64_t, count)
	for i, e := range edges {
		src[i] = C.uint32_t(e.Src)
		dst[i] = C.uint32_t(e.Dst)
		weights[i] = C.float(e.Weight)
		edgeTypes[i] = C.uint16_t(e.EdgeType)
		edgeSeqs[i] = C.int64_t(e.EdgeSeqID)
	}
	var srcPtr, dstPtr *C.uint32_t
	var wtPtr *C.float
	var etPtr *C.uint16_t
	var seqPtr *C.int64_t
	if count > 0 {
		srcPtr = &src[0]
		dstPtr = &dst[0]
		wtPtr = &weights[0]
		etPtr = &edgeTypes[0]
		seqPtr = &edgeSeqs[0]
	}
	var ntPtr *C.uint16_t
	if len(nodeTypes) > 0 {
		cNts := make([]C.uint16_t, len(nodeTypes))
		for i, nt := range nodeTypes {
			cNts[i] = C.uint16_t(nt)
		}
		ntPtr = &cNts[0]
	}
	var out *C.TgGraph
	st := C.tg_import_typed_edges(
		C.size_t(numNodes),
		srcPtr,
		dstPtr,
		wtPtr,
		etPtr,
		seqPtr,
		C.size_t(count),
		ntPtr,
		C.size_t(len(nodeTypes)),
		C.bool(directed),
		&out,
	)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(out), nil
}

func GraphAddTypedEdges(ptr unsafe.Pointer, edges []TypedEdgeItem) error {
	count := len(edges)
	if count == 0 {
		return nil
	}
	src := make([]C.uint32_t, count)
	dst := make([]C.uint32_t, count)
	weights := make([]C.float, count)
	edgeTypes := make([]C.uint16_t, count)
	edgeSeqs := make([]C.int64_t, count)
	for i, e := range edges {
		src[i] = C.uint32_t(e.Src)
		dst[i] = C.uint32_t(e.Dst)
		weights[i] = C.float(e.Weight)
		edgeTypes[i] = C.uint16_t(e.EdgeType)
		edgeSeqs[i] = C.int64_t(e.EdgeSeqID)
	}
	st := C.tg_graph_add_typed_edges(
		graphPtr(ptr),
		&src[0],
		&dst[0],
		&weights[0],
		&edgeTypes[0],
		&edgeSeqs[0],
		C.size_t(count),
	)
	if st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func GraphSetNodeTypes(ptr unsafe.Pointer, items []NodeTypeItem) error {
	count := len(items)
	if count == 0 {
		return nil
	}
	ids := make([]C.uint32_t, count)
	nts := make([]C.uint16_t, count)
	for i, it := range items {
		ids[i] = C.uint32_t(it.NodeID)
		nts[i] = C.uint16_t(it.NodeType)
	}
	st := C.tg_graph_set_node_types(graphPtr(ptr), &ids[0], &nts[0], C.size_t(count))
	if st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func GraphContextSubgraphJSON(ptr unsafe.Pointer, optsJSON string) (string, GraphRaw, error) {
	cOpts := C.CString(optsJSON)
	defer C.free(unsafe.Pointer(cOpts))
	var rawJSON *C.char
	var outSub *C.TgGraph
	st := C.tg_graph_context_subgraph_json(graphPtr(ptr), cOpts, &rawJSON, &outSub)
	if st != C.TG_STATUS_OK {
		return "", GraphRaw{}, statusErr(st)
	}
	defer C.tg_string_free(rawJSON)
	resJSON := ""
	if rawJSON != nil {
		resJSON = C.GoString(rawJSON)
	}
	return resJSON, wrapGraph(outSub), nil
}

func GraphCausalSubgraphJSON(ptr unsafe.Pointer, optsJSON string) (string, GraphRaw, error) {
	cOpts := C.CString(optsJSON)
	defer C.free(unsafe.Pointer(cOpts))
	var rawJSON *C.char
	var outSub *C.TgGraph
	st := C.tg_graph_causal_subgraph_json(graphPtr(ptr), cOpts, &rawJSON, &outSub)
	if st != C.TG_STATUS_OK {
		return "", GraphRaw{}, statusErr(st)
	}
	defer C.tg_string_free(rawJSON)
	resJSON := ""
	if rawJSON != nil {
		resJSON = C.GoString(rawJSON)
	}
	return resJSON, wrapGraph(outSub), nil
}

func EncodeRoaring(nodes []uint32) ([]byte, error) {
	var buf C.TgByteBuffer
	st := C.tg_encode_roaring(seedsPtr(nodes), C.size_t(len(nodes)), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeBytes(buf), nil
}

func DecodeRoaring(roaringBytes []byte) ([]uint32, error) {
	if len(roaringBytes) == 0 {
		return nil, ErrInvalidConfig
	}
	var buf C.TgU32Buffer
	st := C.tg_decode_roaring(bytesPtr(roaringBytes), C.size_t(len(roaringBytes)), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeU32(buf), nil
}

func GraphFilterNodesRoaring(ptr unsafe.Pointer, roaringBytes []byte) (GraphRaw, error) {
	var out *C.TgGraph
	st := C.tg_graph_filter_nodes_roaring(graphPtr(ptr), bytesPtr(roaringBytes), C.size_t(len(roaringBytes)), &out)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(out), nil
}

func GraphSubgraphRoaring(ptr unsafe.Pointer, seeds []uint32, hops int, roaringBytes []byte) (GraphRaw, error) {
	var out *C.TgGraph
	st := C.tg_graph_subgraph_roaring(
		graphPtr(ptr),
		seedsPtr(seeds),
		C.size_t(len(seeds)),
		C.size_t(hops),
		bytesPtr(roaringBytes),
		C.size_t(len(roaringBytes)),
		&out,
	)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(out), nil
}

func GraphBFSRoaring(ptr unsafe.Pointer, source uint32, roaringBytes []byte) ([]uint32, error) {
	var buf C.TgU32Buffer
	st := C.tg_graph_bfs_roaring(
		graphPtr(ptr),
		C.uint32_t(source),
		bytesPtr(roaringBytes),
		C.size_t(len(roaringBytes)),
		&buf,
	)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeU32(buf), nil
}

func GraphPageRankRoaring(ptr unsafe.Pointer, alpha float32, maxIters uint32, tolL1 float32, roaringBytes []byte) ([]float32, error) {
	var buf C.TgF32Buffer
	st := C.tg_graph_pagerank_roaring(
		graphPtr(ptr),
		C.float(alpha),
		C.uint32_t(maxIters),
		C.float(tolL1),
		bytesPtr(roaringBytes),
		C.size_t(len(roaringBytes)),
		&buf,
	)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeF32(buf), nil
}

func GraphPPRRoaring(ptr unsafe.Pointer, seeds []uint32, alpha float32, maxIters uint32, tolL1 float32, roaringBytes []byte) ([]float32, error) {
	var buf C.TgF32Buffer
	st := C.tg_graph_ppr_roaring(
		graphPtr(ptr),
		seedsPtr(seeds),
		C.size_t(len(seeds)),
		C.float(alpha),
		C.uint32_t(maxIters),
		C.float(tolL1),
		bytesPtr(roaringBytes),
		C.size_t(len(roaringBytes)),
		&buf,
	)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeF32(buf), nil
}

func GraphLeidenRoaring(ptr unsafe.Pointer, resolution float32, roaringBytes []byte) ([]uint32, float64, error) {
	var buf C.TgU32Buffer
	var numComm C.size_t
	var mod C.double
	st := C.tg_graph_leiden_roaring(
		graphPtr(ptr),
		C.float(resolution),
		bytesPtr(roaringBytes),
		C.size_t(len(roaringBytes)),
		&buf,
		&numComm,
		&mod,
	)
	if st != C.TG_STATUS_OK {
		return nil, 0, statusErr(st)
	}
	return takeU32(buf), float64(mod), nil
}

func metaStorePtr(ptr unsafe.Pointer) *C.TgMetaStore {
	return (*C.TgMetaStore)(ptr)
}

func MetaStoreOpen(dbPath string) (MetaStoreRaw, error) {
	cPath := C.CString(dbPath)
	defer C.free(unsafe.Pointer(cPath))
	var out *C.TgMetaStore
	st := C.tg_meta_store_open(cPath, &out)
	if st != C.TG_STATUS_OK {
		return MetaStoreRaw{}, statusErr(st)
	}
	raw := unsafe.Pointer(out)
	return MetaStoreRaw{
		Ptr: raw,
		Release: func() {
			C.tg_meta_store_free((*C.TgMetaStore)(raw))
		},
	}, nil
}

func MetaInternNodes(ptr unsafe.Pointer, keys []string) ([]uint32, error) {
	cPtrs := make([]*C.char, len(keys))
	for i, k := range keys {
		cs := C.CString(k)
		cPtrs[i] = cs
		defer C.free(unsafe.Pointer(cs))
	}
	var keysPtr **C.char
	if len(cPtrs) > 0 {
		keysPtr = &cPtrs[0]
	}
	var buf C.TgU32Buffer
	st := C.tg_meta_intern_nodes(metaStorePtr(ptr), keysPtr, C.size_t(len(cPtrs)), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeU32(buf), nil
}

func MetaLookupID(ptr unsafe.Pointer, key string) (uint32, bool, error) {
	ck := C.CString(key)
	defer C.free(unsafe.Pointer(ck))
	var found C.bool
	var id C.uint32_t
	st := C.tg_meta_lookup_id(metaStorePtr(ptr), ck, &found, &id)
	if st != C.TG_STATUS_OK {
		return 0, false, statusErr(st)
	}
	return uint32(id), bool(found), nil
}

func MetaLookupKey(ptr unsafe.Pointer, nodeID uint32) (string, bool, error) {
	var found C.bool
	var rawKey *C.char
	st := C.tg_meta_lookup_key(metaStorePtr(ptr), C.uint32_t(nodeID), &found, &rawKey)
	if st != C.TG_STATUS_OK {
		return "", false, statusErr(st)
	}
	if !bool(found) || rawKey == nil {
		return "", false, nil
	}
	defer C.tg_string_free(rawKey)
	return C.GoString(rawKey), true, nil
}

func MetaNumNodes(ptr unsafe.Pointer) (uint32, error) {
	var count C.uint32_t
	st := C.tg_meta_num_nodes(metaStorePtr(ptr), &count)
	if st != C.TG_STATUS_OK {
		return 0, statusErr(st)
	}
	return uint32(count), nil
}

func MetaSetWatermark(ptr unsafe.Pointer, graphName string, lastSeqID int64, snapshotPath string) error {
	cName := C.CString(graphName)
	defer C.free(unsafe.Pointer(cName))
	var cSnap *C.char
	if snapshotPath != "" {
		cSnap = C.CString(snapshotPath)
		defer C.free(unsafe.Pointer(cSnap))
	}
	st := C.tg_meta_set_watermark(metaStorePtr(ptr), cName, C.int64_t(lastSeqID), cSnap)
	if st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func MetaGetWatermarkJSON(ptr unsafe.Pointer, graphName string) (string, bool, error) {
	cName := C.CString(graphName)
	defer C.free(unsafe.Pointer(cName))
	var rawJSON *C.char
	st := C.tg_meta_get_watermark_json(metaStorePtr(ptr), cName, &rawJSON)
	if st != C.TG_STATUS_OK {
		return "", false, statusErr(st)
	}
	if rawJSON == nil {
		return "", false, nil
	}
	defer C.tg_string_free(rawJSON)
	return C.GoString(rawJSON), true, nil
}

func MetaInternSpaceNodes(ptr unsafe.Pointer, spaceID string, keys []string) ([]uint32, error) {
	cSpace := C.CString(spaceID)
	defer C.free(unsafe.Pointer(cSpace))
	cPtrs := make([]*C.char, len(keys))
	for i, k := range keys {
		cs := C.CString(k)
		cPtrs[i] = cs
		defer C.free(unsafe.Pointer(cs))
	}
	var keysPtr **C.char
	if len(cPtrs) > 0 {
		keysPtr = &cPtrs[0]
	}
	var buf C.TgU32Buffer
	st := C.tg_meta_intern_space_nodes(metaStorePtr(ptr), cSpace, keysPtr, C.size_t(len(cPtrs)), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeU32(buf), nil
}

func MetaResolveSpaceNodes(ptr unsafe.Pointer, spaceID string, ids []uint32) ([]string, error) {
	cSpace := C.CString(spaceID)
	defer C.free(unsafe.Pointer(cSpace))
	var idsPtr *C.uint32_t
	if len(ids) > 0 {
		idsPtr = (*C.uint32_t)(unsafe.Pointer(&ids[0]))
	}
	var rawKeys **C.char
	var count C.size_t
	st := C.tg_meta_resolve_space_nodes(metaStorePtr(ptr), cSpace, idsPtr, C.size_t(len(ids)), &rawKeys, &count)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	if rawKeys == nil || count == 0 {
		return []string{}, nil
	}
	defer C.tg_node_names_free(rawKeys, count)
	ptrs := unsafe.Slice(rawKeys, int(count))
	out := make([]string, int(count))
	for i, p := range ptrs {
		if p != nil {
			out[i] = C.GoString(p)
		}
	}
	return out, nil
}

func ImportArrowBatch(batchArray, batchSchema unsafe.Pointer, opts ArrowEdgeOpts) (GraphRaw, error) {
	if batchArray == nil || batchSchema == nil {
		return GraphRaw{}, ErrInvalidConfig
	}
	srcCol := opts.SrcCol
	if srcCol == "" {
		srcCol = "src"
	}
	dstCol := opts.DstCol
	if dstCol == "" {
		dstCol = "dst"
	}
	cSrc := C.CString(srcCol)
	defer C.free(unsafe.Pointer(cSrc))
	cDst := C.CString(dstCol)
	defer C.free(unsafe.Pointer(cDst))
	var cWeight, cTs *C.char
	if opts.WeightCol != "" {
		cWeight = C.CString(opts.WeightCol)
		defer C.free(unsafe.Pointer(cWeight))
	}
	if opts.TimestampCol != "" {
		cTs = C.CString(opts.TimestampCol)
		defer C.free(unsafe.Pointer(cTs))
	}
	var out *C.TgGraph
	st := C.tg_import_arrow_batch(
		(*C.struct_ArrowArray)(batchArray),
		(*C.struct_ArrowSchema)(batchSchema),
		cSrc,
		cDst,
		cWeight,
		cTs,
		C.bool(opts.Directed),
		&out,
	)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(out), nil
}

func GraphExportArrowCSR(ptr unsafe.Pointer, out ArrowCSROut) error {
	st := C.tg_graph_export_arrow_csr(
		graphPtr(ptr),
		(*C.struct_ArrowArray)(out.IndptrArray),
		(*C.struct_ArrowSchema)(out.IndptrSchema),
		(*C.struct_ArrowArray)(out.IndicesArray),
		(*C.struct_ArrowSchema)(out.IndicesSchema),
		(*C.struct_ArrowArray)(out.WeightsArray),
		(*C.struct_ArrowSchema)(out.WeightsSchema),
	)
	if st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func GraphERGMFitJSON(ptr unsafe.Pointer, optsJSON string, engine int) (string, error) {
	cOpts := C.CString(optsJSON)
	defer C.free(unsafe.Pointer(cOpts))
	var rawOut *C.char
	st := C.tg_graph_ergm_fit_json(graphPtr(ptr), cOpts, C.TgEngine(engine), &rawOut)
	if st != C.TG_STATUS_OK {
		return "", statusErr(st)
	}
	if rawOut == nil {
		return "{}", nil
	}
	defer C.tg_string_free(rawOut)
	return C.GoString(rawOut), nil
}

func GraphERGMSimulateJSON(ptr unsafe.Pointer, optsJSON string, engine int) (GraphRaw, error) {
	cOpts := C.CString(optsJSON)
	defer C.free(unsafe.Pointer(cOpts))
	var out *C.TgGraph
	st := C.tg_graph_ergm_simulate_json(graphPtr(ptr), cOpts, C.TgEngine(engine), &out)
	if st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(out), nil
}

func GraphERGMGofJSON(ptr unsafe.Pointer, optsJSON string, engine int) (string, error) {
	cOpts := C.CString(optsJSON)
	defer C.free(unsafe.Pointer(cOpts))
	var rawOut *C.char
	st := C.tg_graph_ergm_gof_json(graphPtr(ptr), cOpts, C.TgEngine(engine), &rawOut)
	if st != C.TG_STATUS_OK {
		return "", statusErr(st)
	}
	if rawOut == nil {
		return "{}", nil
	}
	defer C.tg_string_free(rawOut)
	return C.GoString(rawOut), nil
}
