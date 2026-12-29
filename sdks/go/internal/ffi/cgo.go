//go:build tidegraph_cgo

package ffi

// The C header ships inside this package (`include/tidegraph.h`, kept byte-identical to root
// `include/tidegraph.h` by `scripts/check_abi.py` and `scripts/release.py`).
// The loader and linker both need the native library. MinGW can pick the
// MSVC static .lib in Cargo's output directory unless given the DLL name.

/*
#cgo CFLAGS: -I${SRCDIR}/include
#cgo !windows LDFLAGS: -ltidegraph_ffi
#cgo windows LDFLAGS: -l:tidegraph_ffi.dll
#include <stdint.h>
#include <stdlib.h>
#include "tidegraph.h"

#include "arrow_batch.h"
static const void* tg_mst_column(struct ArrowArray* array, int col) {
    return array->children[col]->buffers[1];
}
*/
import "C"

import (
	"fmt"
	"runtime"
	"strings"
	"unsafe"
)

func statusErr(st C.TgStatus) error {
	message := C.GoString(C.tg_last_error_message())
	if message == "" {
		message = "native call failed without a message"
	}
	return &StatusFailure{Code: int(st), Message: message}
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
	var cMode, cTimestamp *C.char
	if opts.Mode != "" {
		cMode = C.CString(opts.Mode)
		defer C.free(unsafe.Pointer(cMode))
	}
	if opts.TimestampCol != "" {
		cTimestamp = C.CString(opts.TimestampCol)
		defer C.free(unsafe.Pointer(cTimestamp))
	}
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
		version: C.TG_IMPORT_OPTIONS_VERSION, struct_size: C.sizeof_TgCsvEdgeOptions,
		mode: cMode, timestamp_col: cTimestamp,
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

func PreflightCSV(csvPath string, opts CSVEdgeOpts) (string, error) {
	cPath := C.CString(csvPath)
	defer C.free(unsafe.Pointer(cPath))
	var out *C.char
	st := withCSVEdgeOptions(opts, func(cOpts *C.TgCsvEdgeOptions) C.TgStatus {
		return C.tg_preflight_csv_json(cPath, cOpts, &out)
	})
	if st != C.TG_STATUS_OK {
		return "", statusErr(st)
	}
	defer C.tg_string_free(out)
	return C.GoString(out), nil
}

func withCatalogOptions(path string, opts CatalogOptions, fn func(*C.char, *C.TgCatalogOptions) C.TgStatus) error {
	if opts.ChunkNodes < 0 || strings.IndexByte(opts.Mode, 0) >= 0 || strings.IndexByte(path, 0) >= 0 {
		return fmt.Errorf("invalid catalog options or path")
	}
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	options := C.TgCatalogOptions{
		version: C.TG_IMPORT_OPTIONS_VERSION, struct_size: C.sizeof_TgCatalogOptions, chunk_nodes: C.size_t(opts.ChunkNodes)}
	if opts.Mode != "" {
		options.mode = C.CString(opts.Mode)
		defer C.free(unsafe.Pointer(options.mode))
	}
	if opts.HostLimitBytes != nil {
		options.flags |= C.TG_IMPORT_HOST_LIMIT
		options.host_limit_bytes = C.size_t(*opts.HostLimitBytes)
		if uint64(options.host_limit_bytes) != *opts.HostLimitBytes {
			return fmt.Errorf("host limit exceeds address space")
		}
	}
	if st := fn(cPath, &options); st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func PreflightCatalogJSON(path, format string, opts CatalogOptions) (string, error) {
	if strings.IndexByte(format, 0) >= 0 {
		return "", fmt.Errorf("invalid catalog format")
	}
	cFormat := C.CString(format)
	defer C.free(unsafe.Pointer(cFormat))
	var out *C.char
	err := withCatalogOptions(path, opts, func(p *C.char, o *C.TgCatalogOptions) C.TgStatus {
		return C.tg_preflight_catalog_json(p, cFormat, o, &out)
	})
	if err != nil {
		return "", err
	}
	defer C.tg_string_free(out)
	return C.GoString(out), nil
}

func ImportGraphAr(path string, opts CatalogOptions) (GraphRaw, error) {
	var out *C.TgGraph
	err := withCatalogOptions(path, opts, func(p *C.char, o *C.TgCatalogOptions) C.TgStatus {
		return C.tg_import_graphar(p, o, &out)
	})
	if err != nil {
		return GraphRaw{}, err
	}
	return wrapGraph(out), nil
}

func ImportIPC(path string, opts CatalogOptions) (GraphRaw, error) {
	var out *C.TgGraph
	err := withCatalogOptions(path, opts, func(p *C.char, o *C.TgCatalogOptions) C.TgStatus {
		return C.tg_import_ipc(p, o, &out)
	})
	if err != nil {
		return GraphRaw{}, err
	}
	return wrapGraph(out), nil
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

func withPGEdgeOptions(dsn, query string, opts PGEdgeOpts, fn func(*C.char, *C.char, *C.TgPgEdgeOptions) C.TgStatus) error {
	for _, field := range []string{dsn, query, opts.Mode, opts.CacheDir, opts.NodesQuery} {
		if strings.IndexByte(field, 0) != -1 {
			return fmt.Errorf("PostgreSQL option contains a NUL byte")
		}
	}
	if opts.NumNodesHint < 0 || opts.ChunkNodes < 0 {
		return fmt.Errorf("negative PostgreSQL node count")
	}
	cOpts := C.TgPgEdgeOptions{
		version: C.TG_IMPORT_OPTIONS_VERSION, struct_size: C.sizeof_TgPgEdgeOptions,
		directed: C.bool(opts.Directed), direct_node_ids: C.bool(opts.DirectNodeIDs),
		num_nodes_hint: C.size_t(opts.NumNodesHint), chunk_nodes: C.size_t(opts.ChunkNodes),
	}
	if opts.HostLimitBytes != nil {
		cOpts.flags |= C.TG_IMPORT_HOST_LIMIT
		cOpts.host_limit_bytes = C.size_t(*opts.HostLimitBytes)
		if uint64(cOpts.host_limit_bytes) != *opts.HostLimitBytes {
			return fmt.Errorf("host limit overflows size_t")
		}
	}
	if opts.ScratchLimitBytes != nil {
		cOpts.flags |= C.TG_IMPORT_SCRATCH_LIMIT
		cOpts.scratch_limit_bytes = C.size_t(*opts.ScratchLimitBytes)
		if uint64(cOpts.scratch_limit_bytes) != *opts.ScratchLimitBytes {
			return fmt.Errorf("scratch limit overflows size_t")
		}
	}
	if opts.NodesQuery != "" {
		cOpts.nodes_query = C.CString(opts.NodesQuery)
		defer C.free(unsafe.Pointer(cOpts.nodes_query))
	}
	if opts.CacheDir != "" {
		cOpts.cache_dir = C.CString(opts.CacheDir)
		defer C.free(unsafe.Pointer(cOpts.cache_dir))
	}
	if opts.Mode != "" {
		cOpts.mode = C.CString(opts.Mode)
		defer C.free(unsafe.Pointer(cOpts.mode))
	}
	cDSN := C.CString(dsn)
	defer C.free(unsafe.Pointer(cDSN))
	cQuery := C.CString(query)
	defer C.free(unsafe.Pointer(cQuery))
	if st := fn(cDSN, cQuery, &cOpts); st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func ImportPG(dsn, query string, directed bool) (GraphRaw, error) {
	return ImportPGWithOptions(dsn, query, PGEdgeOpts{Directed: directed})
}

func ImportPGWithOptions(dsn, query string, opts PGEdgeOpts) (GraphRaw, error) {
	var outG *C.TgGraph
	err := withPGEdgeOptions(dsn, query, opts, func(d, q *C.char, o *C.TgPgEdgeOptions) C.TgStatus {
		return C.tg_import_pg_ex(d, q, o, &outG)
	})
	if err != nil {
		return GraphRaw{}, err
	}
	return wrapGraph(outG), nil
}

func PreflightPG(dsn, query string, opts PGEdgeOpts, explainTimeoutMs uint32) (string, error) {
	var raw *C.char
	err := withPGEdgeOptions(dsn, query, opts, func(d, q *C.char, o *C.TgPgEdgeOptions) C.TgStatus {
		return C.tg_preflight_pg_json(d, q, o, C.uint32_t(explainTimeoutMs), &raw)
	})
	if err != nil {
		return "", err
	}
	defer C.tg_string_free(raw)
	return C.GoString(raw), nil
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

func loadFeatures(path string, opts FeatureLoadOpts, fn func(*C.char, *C.TgFeatureLoadOptions, **C.TgFeatureSet) C.TgStatus) (FeatureSetRaw, error) {
	if opts.TileNodes < 0 {
		return FeatureSetRaw{}, fmt.Errorf("negative tile size")
	}
	for _, value := range []string{path, opts.Mode, opts.CacheDir, opts.NodeCol, opts.FeaturesCol} {
		if strings.IndexByte(value, 0) >= 0 {
			return FeatureSetRaw{}, fmt.Errorf("embedded NUL in feature options")
		}
	}
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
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
	cOpts := C.TgFeatureLoadOptions{
		version: C.TG_IMPORT_OPTIONS_VERSION, struct_size: C.sizeof_TgFeatureLoadOptions,
		has_header:   C.bool(opts.HasHeader),
		delimiter:    C.uint8_t(opts.Delimiter),
		item_sep:     C.uint8_t(opts.ItemSep),
		weighted_idf: C.bool(opts.WeightedIDF),
		node_col:     nodeCol,
		features_col: featuresCol,
		tile_nodes:   C.size_t(opts.TileNodes),
		cache_dir:    cacheDir,
	}

	if opts.Mode != "" {
		cOpts.mode = C.CString(opts.Mode)
		defer C.free(unsafe.Pointer(cOpts.mode))
	}
	if opts.HostLimitBytes != nil {
		cOpts.flags |= C.TG_IMPORT_HOST_LIMIT
		cOpts.host_limit_bytes = C.size_t(*opts.HostLimitBytes)
		if uint64(cOpts.host_limit_bytes) != *opts.HostLimitBytes {
			return FeatureSetRaw{}, fmt.Errorf("feature host limit exceeds size_t")
		}
	}
	var out *C.TgFeatureSet
	if st := fn(cPath, &cOpts, &out); st != C.TG_STATUS_OK {
		return FeatureSetRaw{}, statusErr(st)
	}
	return wrapFeatureSet(out), nil
}

func LoadFeaturesCSV(path string, opts FeatureLoadOpts) (FeatureSetRaw, error) {
	return loadFeatures(path, opts, func(p *C.char, o *C.TgFeatureLoadOptions, f **C.TgFeatureSet) C.TgStatus {
		return C.tg_load_features_csv(p, o, f)
	})
}

func LoadFeaturesParquet(path string, opts FeatureLoadOpts) (FeatureSetRaw, error) {
	return loadFeatures(path, opts, func(p *C.char, o *C.TgFeatureLoadOptions, f **C.TgFeatureSet) C.TgStatus {
		return C.tg_load_features_parquet(p, o, f)
	})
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
	var nodeScores, featureScores nativeColumn[float32]
	st := C.tg_features_implicit_ppr((*C.TgFeatureSet)(ptr), seed, C.size_t(len(seeds)), C.float(alpha), C.uint32_t(maxIters), C.float(tol), C.TgEngine(engine), &nodeScores.array, &nodeScores.schema, &featureScores.array, &featureScores.schema)
	if st != C.TG_STATUS_OK {
		return nil, nil, statusErr(st)
	}
	defer nodeScores.release()
	defer featureScores.release()
	nodeScoresCopy, columnErr := nodeScores.copyValues()
	if columnErr != nil {
		return nil, nil, columnErr
	}
	featureScoresCopy, columnErr := featureScores.copyValues()
	if columnErr != nil {
		return nil, nil, columnErr
	}
	return nodeScoresCopy, featureScoresCopy, nil
}

func withBuildOptions(opts BuildOpts, fn func(*C.TgBuildOptions, **C.TgGraph) C.TgStatus) (GraphRaw, error) {
	if strings.IndexByte(opts.OutDir, 0) >= 0 || strings.IndexByte(opts.WorkDir, 0) >= 0 || strings.IndexByte(opts.Neighbors, 0) >= 0 {
		return GraphRaw{}, fmt.Errorf("embedded NUL in build options")
	}
	o := C.TgBuildOptions{
		version: C.TG_BUILD_OPTIONS_VERSION, struct_size: C.sizeof_TgBuildOptions,
		top_k: C.size_t(opts.TopK), threshold_tau: C.float(opts.Threshold), tile_nodes: C.size_t(opts.TileNodes),
	}
	if opts.ReturnDiskScanned {
		o.flags |= C.TG_BUILD_DISK_OUTPUT
	}
	if opts.Neighbors != "" {
		o.neighbors = C.CString(opts.Neighbors)
		defer C.free(unsafe.Pointer(o.neighbors))
	}
	if opts.WorkDir != "" {
		o.work_dir = C.CString(opts.WorkDir)
		defer C.free(unsafe.Pointer(o.work_dir))
	}
	if opts.OutDir != "" {
		o.out_dir = C.CString(opts.OutDir)
		defer C.free(unsafe.Pointer(o.out_dir))
	}
	var out *C.TgGraph
	if st := fn(&o, &out); st != C.TG_STATUS_OK {
		return GraphRaw{}, statusErr(st)
	}
	return wrapGraph(out), nil
}

func BuildJaccard(ptr unsafe.Pointer, opts BuildOpts) (GraphRaw, error) {
	return withBuildOptions(opts, func(o *C.TgBuildOptions, out **C.TgGraph) C.TgStatus {
		return C.tg_build_jaccard((*C.TgFeatureSet)(ptr), o, C.TgEngine(opts.Engine), out)
	})
}

func BuildMinHash(ptr unsafe.Pointer, opts BuildOpts) (GraphRaw, error) {
	return withBuildOptions(opts, func(o *C.TgBuildOptions, out **C.TgGraph) C.TgStatus {
		return C.tg_build_minhash((*C.TgFeatureSet)(ptr), o, C.TgEngine(opts.Engine), out)
	})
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

func BuildCosineKNN(ptr unsafe.Pointer, opts BuildOpts) (GraphRaw, error) {
	return withBuildOptions(opts, func(o *C.TgBuildOptions, out **C.TgGraph) C.TgStatus {
		return C.tg_build_cosine_knn((*C.TgVectorSet)(ptr), o, C.TgEngine(opts.Engine), out)
	})
}

func BuildCosineKNNF16(ptr unsafe.Pointer, opts BuildOpts) (GraphRaw, error) {
	return withBuildOptions(opts, func(o *C.TgBuildOptions, out **C.TgGraph) C.TgStatus {
		return C.tg_build_cosine_knn_f16((*C.TgVectorSet)(ptr), o, C.TgEngine(opts.Engine), out)
	})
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

func GraphEdgeCounts(ptr unsafe.Pointer) (int, int, int, error) {
	var entries, logical, loops C.size_t
	st := C.tg_graph_edge_counts(graphPtr(ptr), &entries, &logical, &loops)
	if st != C.TG_STATUS_OK {
		return 0, 0, 0, statusErr(st)
	}
	return int(entries), int(logical), int(loops), nil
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
	var ids nativeColumn[uint32]
	var weights nativeColumn[float32]
	st := C.tg_graph_neighbors(graphPtr(ptr), C.size_t(node), &ids.array, &ids.schema, &weights.array, &weights.schema)
	if st != C.TG_STATUS_OK {
		return nil, nil, statusErr(st)
	}
	defer ids.release()
	defer weights.release()
	idsCopy, columnErr := ids.copyValues()
	if columnErr != nil {
		return nil, nil, columnErr
	}
	weightsCopy, columnErr := weights.copyValues()
	if columnErr != nil {
		return nil, nil, columnErr
	}
	return idsCopy, weightsCopy, nil
}

func GraphDegreeHistogram(ptr unsafe.Pointer) ([]uint64, error) {
	var buf nativeColumn[uint64]
	st := C.tg_graph_degree_histogram(graphPtr(ptr), &buf.array, &buf.schema)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	defer buf.release()
	return buf.copyValues()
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
	var outX, outY nativeColumn[float32]
	var cmPtr *C.uint32_t
	if len(communities) > 0 {
		cmPtr = (*C.uint32_t)(unsafe.Pointer(&communities[0]))
	}
	st := C.tg_graph_layout_forceatlas2(
		graphPtr(ptr),
		C.uint32_t(iterations),
		cmPtr,
		C.size_t(len(communities)),
		&outX.array, &outX.schema,
		&outY.array, &outY.schema,
	)
	if st != C.TG_STATUS_OK {
		return nil, nil, statusErr(st)
	}
	defer outX.release()
	defer outY.release()
	outXCopy, columnErr := outX.copyValues()
	if columnErr != nil {
		return nil, nil, columnErr
	}
	outYCopy, columnErr := outY.copyValues()
	if columnErr != nil {
		return nil, nil, columnErr
	}
	return outXCopy, outYCopy, nil
}

func GraphPageRank(ptr unsafe.Pointer, alpha float32, maxIters uint32, tolL1 float32, engine int) ([]float32, error) {
	var scores C.struct_ArrowArray
	var schema C.struct_ArrowSchema
	st := C.tg_graph_pagerank(graphPtr(ptr), C.float(alpha), C.uint32_t(maxIters), C.float(tolL1), C.TgEngine(engine), &scores, &schema)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeScores(&scores, &schema)
}

func GraphPPR(ptr unsafe.Pointer, seeds []uint32, alpha float32, maxIters uint32, tol float32, engine int) ([]float32, error) {
	seed := seedsPtr(seeds)
	var scores C.struct_ArrowArray
	var schema C.struct_ArrowSchema
	st := C.tg_graph_ppr(graphPtr(ptr), seed, C.size_t(len(seeds)), C.float(alpha), C.uint32_t(maxIters), C.float(tol), C.TgEngine(engine), &scores, &schema)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeScores(&scores, &schema)
}

func GraphHITS(ptr unsafe.Pointer, maxIters uint32, tol float32, engine int) ([]float32, []float32, error) {
	var h, a C.struct_ArrowArray
	var hs, aschema C.struct_ArrowSchema
	st := C.tg_graph_hits(graphPtr(ptr), C.uint32_t(maxIters), C.float(tol), C.TgEngine(engine), &h, &hs, &a, &aschema)
	if st != C.TG_STATUS_OK {
		return nil, nil, statusErr(st)
	}
	return takeHits(&h, &hs, &a, &aschema)
}

func GraphDegreeCentrality(ptr unsafe.Pointer, weighted bool, engine int) ([]float32, error) {
	var buf nativeColumn[float32]
	st := C.tg_graph_degree_centrality(graphPtr(ptr), C.bool(weighted), C.TgEngine(engine), &buf.array, &buf.schema)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	defer buf.release()
	return buf.copyValues()
}

func GraphEigenvectorCentrality(ptr unsafe.Pointer, maxIters uint32, tol float32, engine int) ([]float32, error) {
	var scores C.struct_ArrowArray
	var schema C.struct_ArrowSchema
	st := C.tg_graph_eigenvector_centrality(graphPtr(ptr), C.uint32_t(maxIters), C.float(tol), C.TgEngine(engine), &scores, &schema)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeScores(&scores, &schema)
}

func GraphKatzCentrality(ptr unsafe.Pointer, alpha, beta float32, maxIters uint32, tol float32, engine int) ([]float32, error) {
	var scores C.struct_ArrowArray
	var schema C.struct_ArrowSchema
	st := C.tg_graph_katz_centrality(graphPtr(ptr), C.float(alpha), C.float(beta), C.uint32_t(maxIters), C.float(tol), C.TgEngine(engine), &scores, &schema)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeScores(&scores, &schema)
}

func GraphBetweenness(ptr unsafe.Pointer, kSamples int, normalized bool, engine int) ([]float32, error) {
	var buf nativeColumn[float32]
	st := C.tg_graph_betweenness_centrality(graphPtr(ptr), C.size_t(kSamples), C.bool(normalized), C.TgEngine(engine), &buf.array, &buf.schema)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	defer buf.release()
	return buf.copyValues()
}

func GraphCloseness(ptr unsafe.Pointer, kSamples int, engine int) ([]float32, error) {
	var buf nativeColumn[float32]
	st := C.tg_graph_closeness_centrality(graphPtr(ptr), C.size_t(kSamples), C.bool(false), C.TgEngine(engine), &buf.array, &buf.schema)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	defer buf.release()
	return buf.copyValues()
}

func GraphHarmonic(ptr unsafe.Pointer, kSamples int, engine int) ([]float32, error) {
	var buf nativeColumn[float32]
	st := C.tg_graph_harmonic_centrality(graphPtr(ptr), C.size_t(kSamples), C.TgEngine(engine), &buf.array, &buf.schema)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	defer buf.release()
	return buf.copyValues()
}

func GraphBFS(ptr unsafe.Pointer, source uint32, engine int) ([]uint32, error) {
	var buf nativeColumn[uint32]
	st := C.tg_graph_bfs(graphPtr(ptr), C.uint32_t(source), C.TgEngine(engine), &buf.array, &buf.schema)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	defer buf.release()
	return buf.copyValues()
}

func GraphSSSP(ptr unsafe.Pointer, source uint32, delta float32, engine int) ([]float32, error) {
	var buf nativeColumn[float32]
	st := C.tg_graph_sssp(graphPtr(ptr), C.uint32_t(source), C.float(delta), C.TgEngine(engine), &buf.array, &buf.schema)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	defer buf.release()
	return buf.copyValues()
}

func GraphAStar(ptr unsafe.Pointer, source, target uint32, engine int) (AStarResultRaw, error) {
	var found C.bool
	var distance C.float
	var path nativeColumn[uint32]
	st := C.tg_graph_astar(graphPtr(ptr), C.uint32_t(source), C.uint32_t(target), C.TgEngine(engine), &found, &distance, &path.array, &path.schema)
	if st != C.TG_STATUS_OK {
		return AStarResultRaw{}, statusErr(st)
	}
	defer path.release()
	pathCopy, columnErr := path.copyValues()
	if columnErr != nil {
		return AStarResultRaw{}, columnErr
	}
	return AStarResultRaw{Found: bool(found), Distance: float32(distance), Path: pathCopy}, nil
}

func GraphWCC(ptr unsafe.Pointer, engine int) ([]uint32, error) {
	var buf nativeColumn[uint32]
	st := C.tg_graph_wcc(graphPtr(ptr), C.TgEngine(engine), &buf.array, &buf.schema)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	defer buf.release()
	return buf.copyValues()
}

func GraphSCC(ptr unsafe.Pointer, engine int) ([]uint32, error) {
	var buf nativeColumn[uint32]
	st := C.tg_graph_scc(graphPtr(ptr), C.TgEngine(engine), &buf.array, &buf.schema)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	defer buf.release()
	return buf.copyValues()
}

func GraphToposort(ptr unsafe.Pointer, engine int) ([]uint32, error) {
	var buf nativeColumn[uint32]
	st := C.tg_graph_toposort(graphPtr(ptr), C.TgEngine(engine), &buf.array, &buf.schema)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	defer buf.release()
	return buf.copyValues()
}

func GraphLeiden(ptr unsafe.Pointer, resolution float32, engine int) ([]uint32, float64, error) {
	var buf nativeColumn[uint32]
	var numComm C.size_t
	var mod C.double
	st := C.tg_graph_leiden(graphPtr(ptr), C.float(resolution), C.TgEngine(engine), &buf.array, &buf.schema, &numComm, &mod)
	if st != C.TG_STATUS_OK {
		return nil, 0, statusErr(st)
	}
	defer buf.release()
	bufCopy, columnErr := buf.copyValues()
	if columnErr != nil {
		return nil, 0, columnErr
	}
	return bufCopy, float64(mod), nil
}

func GraphLouvain(ptr unsafe.Pointer, resolution float32, engine int) ([]uint32, float64, error) {
	var labels nativeColumn[uint32]
	var communities C.size_t
	var modularity C.double
	st := C.tg_graph_louvain(graphPtr(ptr), C.float(resolution), C.TgEngine(engine), &labels.array, &labels.schema, &communities, &modularity)
	if st != C.TG_STATUS_OK {
		return nil, 0, statusErr(st)
	}
	defer labels.release()
	labelsCopy, columnErr := labels.copyValues()
	if columnErr != nil {
		return nil, 0, columnErr
	}
	return labelsCopy, float64(modularity), nil
}

func GraphLPA(ptr unsafe.Pointer, maxIters uint32, engine int) ([]uint32, int, error) {
	var labels nativeColumn[uint32]
	var communities C.size_t
	st := C.tg_graph_lpa(graphPtr(ptr), C.uint32_t(maxIters), C.TgEngine(engine), &labels.array, &labels.schema, &communities)
	if st != C.TG_STATUS_OK {
		return nil, 0, statusErr(st)
	}
	defer labels.release()
	labelsCopy, columnErr := labels.copyValues()
	if columnErr != nil {
		return nil, 0, columnErr
	}
	return labelsCopy, int(communities), nil
}

func GraphKCore(ptr unsafe.Pointer, engine int) ([]uint32, error) {
	var buf nativeColumn[uint32]
	st := C.tg_graph_k_core(graphPtr(ptr), C.TgEngine(engine), &buf.array, &buf.schema)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	defer buf.release()
	return buf.copyValues()
}

func GraphTriangles(ptr unsafe.Pointer, engine int) (TriangleStatsRaw, error) {
	var total C.uint64_t
	var perNode nativeColumn[uint64]
	var clustering nativeColumn[float32]
	st := C.tg_graph_triangles(graphPtr(ptr), C.TgEngine(engine), &total, &perNode.array, &perNode.schema, &clustering.array, &clustering.schema)
	if st != C.TG_STATUS_OK {
		return TriangleStatsRaw{}, statusErr(st)
	}
	defer perNode.release()
	defer clustering.release()
	perNodeCopy, columnErr := perNode.copyValues()
	if columnErr != nil {
		return TriangleStatsRaw{}, columnErr
	}
	clusteringCopy, columnErr := clustering.copyValues()
	if columnErr != nil {
		return TriangleStatsRaw{}, columnErr
	}
	return TriangleStatsRaw{
		Total:           uint64(total),
		PerNode:         perNodeCopy,
		LocalClustering: clusteringCopy,
	}, nil
}

func GraphClusteringCoefficient(ptr unsafe.Pointer, engine int) ([]float32, error) {
	var buf nativeColumn[float32]
	st := C.tg_graph_clustering_coefficient(graphPtr(ptr), C.TgEngine(engine), &buf.array, &buf.schema)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	defer buf.release()
	return buf.copyValues()
}

func mstAlgorithm(algorithm string) (*C.char, error) {
	if algorithm == "" {
		return nil, nil
	}
	if strings.IndexByte(algorithm, 0) >= 0 {
		return nil, fmt.Errorf("invalid NUL in MST algorithm")
	}
	return C.CString(algorithm), nil
}

func GraphExplainMST(ptr unsafe.Pointer, engine int, algorithm string) (string, error) {
	name, err := mstAlgorithm(algorithm)
	if err != nil {
		return "", err
	}
	defer C.free(unsafe.Pointer(name))
	var raw *C.char
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	st := C.tg_graph_explain_mst_json(graphPtr(ptr), C.TgEngine(engine), name, &raw)
	if st != C.TG_STATUS_OK {
		return "", statusErr(st)
	}
	defer C.tg_string_free(raw)
	return C.GoString(raw), nil
}

func GraphMST(ptr unsafe.Pointer, engine int, algorithm string, report *string) ([]EdgeItem, error) {
	name, err := mstAlgorithm(algorithm)
	if err != nil {
		return nil, err
	}
	defer C.free(unsafe.Pointer(name))
	var array C.struct_ArrowArray
	var schema C.struct_ArrowSchema
	var raw *C.char
	var output **C.char
	if report != nil {
		output = &raw
	}
	// The native error string belongs to the calling thread.
	runtime.LockOSThread()
	st := C.tg_graph_mst_run(graphPtr(ptr), C.TgEngine(engine), name, &array, &schema, output)
	if st != C.TG_STATUS_OK {
		defer runtime.UnlockOSThread()
		return nil, statusErr(st)
	}
	runtime.UnlockOSThread()
	defer C.tg_release_batch(&array, &schema)
	if report != nil {
		defer C.tg_string_free(raw)
		*report = C.GoString(raw)
	}
	n := int(array.length)
	if array.n_children != 3 || n < 0 || C.int64_t(n) != array.length {
		return nil, fmt.Errorf("invalid MST Arrow batch")
	}
	edges := make([]EdgeItem, n)
	if n == 0 {
		return edges, nil
	}
	src := unsafe.Slice((*uint32)(C.tg_mst_column(&array, 0)), n)
	dst := unsafe.Slice((*uint32)(C.tg_mst_column(&array, 1)), n)
	weights := unsafe.Slice((*float32)(C.tg_mst_column(&array, 2)), n)
	for i := range edges {
		edges[i] = EdgeItem{Src: src[i], Dst: dst[i], Weight: weights[i]}
	}
	return edges, nil
}

func GraphArticulationPoints(ptr unsafe.Pointer, engine int) ([]uint32, error) {
	var buf nativeColumn[uint32]
	st := C.tg_graph_articulation_points(graphPtr(ptr), C.TgEngine(engine), &buf.array, &buf.schema)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	defer buf.release()
	return buf.copyValues()
}

func GraphBridges(ptr unsafe.Pointer, engine int) ([]EdgeItem, error) {
	var src, dst nativeColumn[uint32]
	st := C.tg_graph_bridges(graphPtr(ptr), C.TgEngine(engine), &src.array, &src.schema, &dst.array, &dst.schema)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	defer src.release()
	defer dst.release()
	srcValues, columnErr := src.values()
	if columnErr != nil {
		return nil, columnErr
	}
	dstValues, columnErr := dst.values()
	if columnErr != nil {
		return nil, columnErr
	}
	if len(srcValues) != len(dstValues) {
		return nil, fmt.Errorf("inconsistent bridge columns")
	}
	edges := make([]EdgeItem, len(srcValues))
	for i := range srcValues {
		edges[i] = EdgeItem{Src: srcValues[i], Dst: dstValues[i], Weight: 1}
	}
	return edges, nil
}

func GraphBellmanFord(ptr unsafe.Pointer, source uint32, engine int) (BellmanFordResultRaw, error) {
	var hasNeg C.bool
	var dists nativeColumn[float32]
	var preds nativeColumn[uint32]
	st := C.tg_graph_bellman_ford(graphPtr(ptr), C.uint32_t(source), C.TgEngine(engine), &hasNeg, &dists.array, &dists.schema, &preds.array, &preds.schema)
	if st != C.TG_STATUS_OK {
		return BellmanFordResultRaw{}, statusErr(st)
	}
	defer dists.release()
	defer preds.release()
	distsCopy, columnErr := dists.copyValues()
	if columnErr != nil {
		return BellmanFordResultRaw{}, columnErr
	}
	predsCopy, columnErr := preds.copyValues()
	if columnErr != nil {
		return BellmanFordResultRaw{}, columnErr
	}
	return BellmanFordResultRaw{
		HasNegativeCycle: bool(hasNeg),
		Distances:        distsCopy,
		Predecessors:     predsCopy,
	}, nil
}

func GraphKShortestPaths(ptr unsafe.Pointer, source, target uint32, k int, engine int) ([]ShortestPathRaw, error) {
	if k < 0 {
		return nil, ErrInvalidConfig
	}
	var dists nativeColumn[float32]
	var offsets, nodes nativeColumn[uint32]
	st := C.tg_graph_k_shortest_paths(
		graphPtr(ptr),
		C.uint32_t(source),
		C.uint32_t(target),
		C.size_t(k),
		C.TgEngine(engine),
		&dists.array, &dists.schema,
		&offsets.array, &offsets.schema,
		&nodes.array, &nodes.schema,
	)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	defer dists.release()
	defer offsets.release()
	defer nodes.release()
	distVals, columnErr := dists.values()
	if columnErr != nil {
		return nil, columnErr
	}
	offVals, columnErr := offsets.values()
	if columnErr != nil {
		return nil, columnErr
	}
	nodeVals, columnErr := nodes.values()
	if columnErr != nil {
		return nil, columnErr
	}
	if len(offVals) != len(distVals)+1 || offVals[0] != 0 || uint64(offVals[len(distVals)]) != uint64(len(nodeVals)) {
		return nil, fmt.Errorf("inconsistent path columns")
	}
	out := make([]ShortestPathRaw, len(distVals))
	for i, d := range distVals {
		s := offVals[i]
		e := offVals[i+1]
		if e < s || uint64(e) > uint64(len(nodeVals)) {
			return nil, fmt.Errorf("invalid path range")
		}
		seg := make([]uint32, e-s)
		copy(seg, nodeVals[s:e])
		out[i] = ShortestPathRaw{Distance: d, Nodes: seg}
	}
	return out, nil
}

func GraphFindCycle(ptr unsafe.Pointer, hasSource bool, source uint32, engine int) ([]uint32, bool, error) {
	var hasCycle C.bool
	var cyc nativeColumn[uint32]
	st := C.tg_graph_find_cycle(graphPtr(ptr), C.bool(hasSource), C.uint32_t(source), C.TgEngine(engine), &hasCycle, &cyc.array, &cyc.schema)
	if st != C.TG_STATUS_OK {
		return nil, false, statusErr(st)
	}
	defer cyc.release()
	cycCopy, columnErr := cyc.copyValues()
	if columnErr != nil {
		return nil, false, columnErr
	}
	return cycCopy, bool(hasCycle), nil
}

func GraphMaxFlow(ptr unsafe.Pointer, source, sink uint32, engine int) (MaxFlowResultRaw, error) {
	var flow C.double
	var part nativeColumn[byte]
	st := C.tg_graph_max_flow(graphPtr(ptr), C.uint32_t(source), C.uint32_t(sink), C.TgEngine(engine), &flow, &part.array, &part.schema)
	if st != C.TG_STATUS_OK {
		return MaxFlowResultRaw{}, statusErr(st)
	}
	defer part.release()
	rawBytes, columnErr := part.values()
	if columnErr != nil {
		return MaxFlowResultRaw{}, columnErr
	}
	bools := make([]bool, len(rawBytes))
	for i, b := range rawBytes {
		bools[i] = b != 0
	}
	return MaxFlowResultRaw{MaxFlow: float64(flow), SourcePartition: bools}, nil
}

func GraphKTruss(ptr unsafe.Pointer, engine int) (KTrussResultRaw, error) {
	var maxTruss C.uint32_t
	var src, dst, truss nativeColumn[uint32]
	st := C.tg_graph_k_truss(graphPtr(ptr), C.TgEngine(engine), &maxTruss, &src.array, &src.schema, &dst.array, &dst.schema, &truss.array, &truss.schema)
	if st != C.TG_STATUS_OK {
		return KTrussResultRaw{}, statusErr(st)
	}
	defer src.release()
	defer dst.release()
	defer truss.release()
	sv, columnErr := src.values()
	if columnErr != nil {
		return KTrussResultRaw{}, columnErr
	}
	dv, columnErr := dst.values()
	if columnErr != nil {
		return KTrussResultRaw{}, columnErr
	}
	tv, columnErr := truss.values()
	if columnErr != nil {
		return KTrussResultRaw{}, columnErr
	}
	if len(sv) != len(dv) || len(sv) != len(tv) {
		return KTrussResultRaw{}, fmt.Errorf("inconsistent edge columns")
	}
	edges := make([]TrussEdgeRaw, len(sv))
	for i := range sv {
		edges[i] = TrussEdgeRaw{Src: sv[i], Dst: dv[i], Trussness: tv[i]}
	}
	return KTrussResultRaw{MaxTruss: uint32(maxTruss), Edges: edges}, nil
}

func GraphGreedyColoring(ptr unsafe.Pointer, engine int) (ColoringResultRaw, error) {
	var numColors C.uint32_t
	var colors nativeColumn[uint32]
	st := C.tg_graph_greedy_coloring(graphPtr(ptr), C.TgEngine(engine), &numColors, &colors.array, &colors.schema)
	if st != C.TG_STATUS_OK {
		return ColoringResultRaw{}, statusErr(st)
	}
	defer colors.release()
	colorsCopy, columnErr := colors.copyValues()
	if columnErr != nil {
		return ColoringResultRaw{}, columnErr
	}
	return ColoringResultRaw{NumColors: uint32(numColors), Colors: colorsCopy}, nil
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
	var scores nativeColumn[float32]
	st := C.tg_graph_link_prediction(
		graphPtr(ptr),
		srcPtr,
		dstPtr,
		C.size_t(len(srcIDs)),
		C.TgLinkPredictionMetric(metric),
		C.TgEngine(engine),
		&scores.array, &scores.schema,
	)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	defer scores.release()
	return scores.copyValues()
}

func GraphMaxWeightMatching(ptr unsafe.Pointer, maxCardinality bool, engine int) (MatchingResultRaw, error) {
	var total C.double
	var src, dst nativeColumn[uint32]
	var weights nativeColumn[float32]
	st := C.tg_graph_max_weight_matching(graphPtr(ptr), C.bool(maxCardinality), C.TgEngine(engine), &total, &src.array, &src.schema, &dst.array, &dst.schema, &weights.array, &weights.schema)
	if st != C.TG_STATUS_OK {
		return MatchingResultRaw{}, statusErr(st)
	}
	defer src.release()
	defer dst.release()
	defer weights.release()
	sv, columnErr := src.values()
	if columnErr != nil {
		return MatchingResultRaw{}, columnErr
	}
	dv, columnErr := dst.values()
	if columnErr != nil {
		return MatchingResultRaw{}, columnErr
	}
	wv, columnErr := weights.values()
	if columnErr != nil {
		return MatchingResultRaw{}, columnErr
	}
	if len(sv) != len(dv) || len(sv) != len(wv) {
		return MatchingResultRaw{}, fmt.Errorf("inconsistent edge columns")
	}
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
	var src, dst nativeColumn[uint32]
	var weights nativeColumn[float32]
	st := C.tg_graph_steiner_tree(graphPtr(ptr), termPtr, C.size_t(len(terminals)), C.TgEngine(engine), &src.array, &src.schema, &dst.array, &dst.schema, &weights.array, &weights.schema)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	defer src.release()
	defer dst.release()
	defer weights.release()
	sv, columnErr := src.values()
	if columnErr != nil {
		return nil, columnErr
	}
	dv, columnErr := dst.values()
	if columnErr != nil {
		return nil, columnErr
	}
	wv, columnErr := weights.values()
	if columnErr != nil {
		return nil, columnErr
	}
	if len(sv) != len(dv) || len(sv) != len(wv) {
		return nil, fmt.Errorf("inconsistent edge columns")
	}
	edges := make([]EdgeItem, len(sv))
	for i := range sv {
		edges[i] = EdgeItem{Src: sv[i], Dst: dv[i], Weight: wv[i]}
	}
	return edges, nil
}

func BuildFromKernelJSON(nodesJSON, specJSON string, engine int, outDir, workDir string) (GraphRaw, error) {
	for _, value := range []string{nodesJSON, specJSON, outDir, workDir} {
		if strings.IndexByte(value, 0) >= 0 {
			return GraphRaw{}, fmt.Errorf("embedded NUL in rule input or path")
		}
	}
	cNodes := C.CString(nodesJSON)
	defer C.free(unsafe.Pointer(cNodes))
	cSpec := C.CString(specJSON)
	defer C.free(unsafe.Pointer(cSpec))
	var out *C.TgGraph
	cOutput := C.CString(outDir)
	defer C.free(unsafe.Pointer(cOutput))
	cWork := C.CString(workDir)
	defer C.free(unsafe.Pointer(cWork))
	st := C.tg_build_edges_json(cNodes, cSpec, C.TgEngine(engine), cOutput, cWork, &out)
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
	var outStates nativeColumn[float32]
	var outCh C.size_t
	var outIters C.uint32_t
	var outRes C.float
	st := C.tg_graph_propagate_json(
		graphPtr(ptr),
		cSpec,
		C.TgEngine(engine),
		&outStates.array, &outStates.schema,
		&outCh,
		&outIters,
		&outRes,
	)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	defer outStates.release()
	outStatesCopy, columnErr := outStates.copyValues()
	if columnErr != nil {
		return nil, columnErr
	}
	return &PropagateResultRaw{
		States:     outStatesCopy,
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
	var scores C.struct_ArrowArray
	var schema C.struct_ArrowSchema
	st := C.tg_implicit_graph_pagerank(
		(*C.TgImplicitGraph)(ptr),
		sPtr,
		C.size_t(len(seeds)),
		C.float(alpha),
		C.uint32_t(maxIters),
		C.float(tolL1),
		&scores, &schema,
	)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeScores(&scores, &schema)
}

func ImplicitGraphHITS(ptr unsafe.Pointer, maxIters uint32, tol float32) ([]float32, []float32, error) {
	var h, a C.struct_ArrowArray
	var hs, aschema C.struct_ArrowSchema
	st := C.tg_implicit_graph_hits((*C.TgImplicitGraph)(ptr), C.uint32_t(maxIters), C.float(tol), &h, &hs, &a, &aschema)
	if st != C.TG_STATUS_OK {
		return nil, nil, statusErr(st)
	}
	return takeHits(&h, &hs, &a, &aschema)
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
	var buf nativeColumn[uint32]
	st := C.tg_decode_roaring(bytesPtr(roaringBytes), C.size_t(len(roaringBytes)), &buf.array, &buf.schema)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	defer buf.release()
	return buf.copyValues()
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
	var buf nativeColumn[uint32]
	st := C.tg_graph_bfs_roaring(
		graphPtr(ptr),
		C.uint32_t(source),
		bytesPtr(roaringBytes),
		C.size_t(len(roaringBytes)),
		&buf.array, &buf.schema,
	)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	defer buf.release()
	return buf.copyValues()
}

func GraphPageRankRoaring(ptr unsafe.Pointer, alpha float32, maxIters uint32, tolL1 float32, roaringBytes []byte) ([]float32, error) {
	var scores C.struct_ArrowArray
	var schema C.struct_ArrowSchema
	st := C.tg_graph_pagerank_roaring(
		graphPtr(ptr),
		C.float(alpha),
		C.uint32_t(maxIters),
		C.float(tolL1),
		bytesPtr(roaringBytes),
		C.size_t(len(roaringBytes)),
		&scores, &schema,
	)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeScores(&scores, &schema)
}

func GraphPPRRoaring(ptr unsafe.Pointer, seeds []uint32, alpha float32, maxIters uint32, tolL1 float32, roaringBytes []byte) ([]float32, error) {
	var scores C.struct_ArrowArray
	var schema C.struct_ArrowSchema
	st := C.tg_graph_ppr_roaring(
		graphPtr(ptr),
		seedsPtr(seeds),
		C.size_t(len(seeds)),
		C.float(alpha),
		C.uint32_t(maxIters),
		C.float(tolL1),
		bytesPtr(roaringBytes),
		C.size_t(len(roaringBytes)),
		&scores, &schema,
	)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeScores(&scores, &schema)
}

func GraphLeidenRoaring(ptr unsafe.Pointer, resolution float32, roaringBytes []byte) ([]uint32, float64, error) {
	var buf nativeColumn[uint32]
	var numComm C.size_t
	var mod C.double
	st := C.tg_graph_leiden_roaring(
		graphPtr(ptr),
		C.float(resolution),
		bytesPtr(roaringBytes),
		C.size_t(len(roaringBytes)),
		&buf.array, &buf.schema,
		&numComm,
		&mod,
	)
	if st != C.TG_STATUS_OK {
		return nil, 0, statusErr(st)
	}
	defer buf.release()
	bufCopy, columnErr := buf.copyValues()
	if columnErr != nil {
		return nil, 0, columnErr
	}
	return bufCopy, float64(mod), nil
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
	var buf nativeColumn[uint32]
	st := C.tg_meta_intern_nodes(metaStorePtr(ptr), keysPtr, C.size_t(len(cPtrs)), &buf.array, &buf.schema)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	defer buf.release()
	return buf.copyValues()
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
	var buf nativeColumn[uint32]
	st := C.tg_meta_intern_space_nodes(metaStorePtr(ptr), cSpace, keysPtr, C.size_t(len(cPtrs)), &buf.array, &buf.schema)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	defer buf.release()
	return buf.copyValues()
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

func withArrowOptions(opts ArrowEdgeOpts, call func(*C.TgArrowEdgeOptions) C.TgStatus) error {
	if opts.ChunkNodes < 0 || opts.NumNodesHint < 0 {
		return ErrInvalidConfig
	}
	o := C.TgArrowEdgeOptions{
		version: C.TG_IMPORT_OPTIONS_VERSION, struct_size: C.sizeof_TgArrowEdgeOptions,
		directed: C.bool(opts.Directed), retain_extra_properties: C.bool(opts.RetainExtraProperties == nil || *opts.RetainExtraProperties),
		chunk_nodes: C.size_t(opts.ChunkNodes), num_nodes_hint: C.size_t(opts.NumNodesHint),
	}
	for _, item := range []struct {
		v      string
		target **C.char
	}{
		{opts.SrcCol, &o.src_col}, {opts.DstCol, &o.dst_col}, {opts.WeightCol, &o.weight_col},
		{opts.TimestampCol, &o.timestamp_col}, {opts.EdgeTypeCol, &o.edge_type_col},
		{opts.EdgeSeqIDCol, &o.edge_seq_id_col}, {opts.CacheDir, &o.cache_dir}, {opts.Mode, &o.mode},
	} {
		if strings.IndexByte(item.v, 0) >= 0 {
			return ErrInvalidConfig
		}
		if item.v != "" {
			*item.target = C.CString(item.v)
			defer C.free(unsafe.Pointer(*item.target))
		}
	}
	if opts.HostLimitBytes != nil {
		o.flags |= C.TG_IMPORT_HOST_LIMIT
		o.host_limit_bytes = C.size_t(*opts.HostLimitBytes)
		if uint64(o.host_limit_bytes) != *opts.HostLimitBytes {
			return ErrInvalidConfig
		}
	}
	if opts.ScratchLimitBytes != nil {
		o.flags |= C.TG_IMPORT_SCRATCH_LIMIT
		o.scratch_limit_bytes = C.size_t(*opts.ScratchLimitBytes)
		if uint64(o.scratch_limit_bytes) != *opts.ScratchLimitBytes {
			return ErrInvalidConfig
		}
	}
	if st := call(&o); st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func ImportArrowBatch(batchArray, batchSchema unsafe.Pointer, opts ArrowEdgeOpts) (GraphRaw, error) {
	if batchArray == nil || batchSchema == nil {
		return GraphRaw{}, ErrInvalidConfig
	}
	var out *C.TgGraph
	err := withArrowOptions(opts, func(o *C.TgArrowEdgeOptions) C.TgStatus {
		return C.tg_import_arrow_batch((*C.struct_ArrowArray)(batchArray), (*C.struct_ArrowSchema)(batchSchema), o, &out)
	})
	if err != nil {
		return GraphRaw{}, err
	}
	return wrapGraph(out), nil
}

func ImportArrowStream(stream unsafe.Pointer, opts ArrowEdgeOpts) (GraphRaw, error) {
	if stream == nil {
		return GraphRaw{}, ErrInvalidConfig
	}
	var out *C.TgGraph
	err := withArrowOptions(opts, func(o *C.TgArrowEdgeOptions) C.TgStatus {
		return C.tg_import_arrow_stream((*C.struct_ArrowArrayStream)(stream), o, &out)
	})
	if err != nil {
		return GraphRaw{}, err
	}
	return wrapGraph(out), nil
}

func PreflightArrowJSON(batchArray, batchSchema unsafe.Pointer, opts ArrowEdgeOpts) (string, error) {
	if batchArray == nil || batchSchema == nil {
		return "", ErrInvalidConfig
	}
	var out *C.char
	err := withArrowOptions(opts, func(o *C.TgArrowEdgeOptions) C.TgStatus {
		return C.tg_preflight_arrow_json((*C.struct_ArrowArray)(batchArray), (*C.struct_ArrowSchema)(batchSchema), o, &out)
	})
	if err != nil {
		return "", err
	}
	defer C.tg_string_free(out)
	return C.GoString(out), nil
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
