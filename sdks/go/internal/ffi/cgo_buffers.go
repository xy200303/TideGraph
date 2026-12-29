//go:build tidegraph_cgo && cgo

package ffi

/*
#include <stdlib.h>
#include <stdint.h>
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
	"fmt"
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
