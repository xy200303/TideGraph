//go:build tidegraph_cgo && cgo

package ffi

/*
#cgo CFLAGS: -I${SRCDIR}/include
#cgo !windows LDFLAGS: -ltidegraph_ffi
#cgo windows LDFLAGS: -l:tidegraph_ffi.dll
#include <stdlib.h>
#include <stdint.h>
#include "arrow_batch.h"
*/
import "C"

import (
	"fmt"
	"strings"
	"unsafe"
)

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

func preflightArgs(targets []PreflightTarget) (*C.char, *C.char, func(), error) {
	var t PreflightTarget
	if len(targets) > 1 {
		return nil, nil, nil, ErrInvalidConfig
	}
	if len(targets) == 1 {
		t = targets[0]
	}
	if strings.IndexByte(t.Operator, 0) >= 0 || strings.IndexByte(t.Algorithm, 0) >= 0 {
		return nil, nil, nil, ErrInvalidConfig
	}
	if len(targets) == 0 {
		return nil, nil, func() {}, nil
	}
	op, alg := C.CString(t.Operator), C.CString(t.Algorithm)
	return op, alg, func() { C.free(unsafe.Pointer(op)); C.free(unsafe.Pointer(alg)) }, nil
}

func PreflightCSV(csvPath string, opts CSVEdgeOpts, targets ...PreflightTarget) (string, error) {
	op, alg, release, invalid := preflightArgs(targets)
	if invalid != nil {
		return "", invalid
	}
	defer release()
	cPath := C.CString(csvPath)
	defer C.free(unsafe.Pointer(cPath))
	var out *C.char
	st := withCSVEdgeOptions(opts, func(cOpts *C.TgCsvEdgeOptions) C.TgStatus {
		return C.tg_preflight_csv_for_json(cPath, cOpts, op, alg, &out)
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

func PreflightCatalogJSON(path, format string, opts CatalogOptions, targets ...PreflightTarget) (string, error) {
	op, alg, release, invalid := preflightArgs(targets)
	if invalid != nil {
		return "", invalid
	}
	defer release()
	if strings.IndexByte(format, 0) >= 0 {
		return "", fmt.Errorf("invalid catalog format")
	}
	cFormat := C.CString(format)
	defer C.free(unsafe.Pointer(cFormat))
	var out *C.char
	err := withCatalogOptions(path, opts, func(p *C.char, o *C.TgCatalogOptions) C.TgStatus {
		return C.tg_preflight_catalog_for_json(p, cFormat, o, op, alg, &out)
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

func PreflightPG(dsn, query string, opts PGEdgeOpts, explainTimeoutMs uint32, targets ...PreflightTarget) (string, error) {
	op, alg, release, invalid := preflightArgs(targets)
	if invalid != nil {
		return "", invalid
	}
	defer release()
	var raw *C.char
	err := withPGEdgeOptions(dsn, query, opts, func(d, q *C.char, o *C.TgPgEdgeOptions) C.TgStatus {
		return C.tg_preflight_pg_for_json(d, q, o, C.uint32_t(explainTimeoutMs), op, alg, &raw)
	})
	if err != nil {
		return "", err
	}
	defer C.tg_string_free(raw)
	return C.GoString(raw), nil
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
