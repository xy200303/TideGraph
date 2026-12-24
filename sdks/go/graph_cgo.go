//go:build tidegraph_cgo

package tidegraph

/*
#include <stdlib.h>
#include "tidegraph.h"
*/
import "C"

import (
	"fmt"
	"runtime"
	"unsafe"
)

func statusErr(st C.TgStatus) *StatusError {
	message := C.GoString(C.tg_last_error_message())
	if message == "" {
		message = "native call failed without a message"
	}
	return &StatusError{Status: Status(st), Message: message}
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

func seedsPtr(values []uint32) *C.uint32_t {
	if len(values) == 0 {
		return nil
	}
	return (*C.uint32_t)(unsafe.Pointer(&values[0]))
}

func graphPtr(ptr unsafe.Pointer) *C.TgGraph { return (*C.TgGraph)(ptr) }

func wrapFeatureSet(out *C.TgFeatureSet) *FeatureSet {
	var nodes, features C.size_t
	_ = C.tg_features_dimensions(out, &nodes, &features)
	wrapped := &FeatureSet{
		rawPtr:   unsafe.Pointer(out),
		Nodes:    int(nodes),
		Features: int(features),
		release: func() {
			C.tg_features_free(out)
		},
	}
	runtime.SetFinalizer(wrapped, func(value *FeatureSet) { _ = value.Close() })
	return wrapped
}

func cgoGraphDegree(ptr unsafe.Pointer, node uint32) (uint32, error) {
	var degree C.uint32_t
	st := C.tg_graph_degree(graphPtr(ptr), C.size_t(node), &degree)
	if st != C.TG_STATUS_OK {
		return 0, statusErr(st)
	}
	return uint32(degree), nil
}

func cgoGraphEdgeWeight(ptr unsafe.Pointer, src, dst uint32) (float32, bool, error) {
	var exists C.bool
	var weight C.float
	st := C.tg_graph_has_edge(graphPtr(ptr), C.size_t(src), C.size_t(dst), &exists, &weight)
	if st != C.TG_STATUS_OK {
		return 0, false, statusErr(st)
	}
	return float32(weight), bool(exists), nil
}

func cgoGraphNeighbors(ptr unsafe.Pointer, node uint32) ([]uint32, []float32, error) {
	var ids C.TgU32Buffer
	var weights C.TgF32Buffer
	st := C.tg_graph_neighbors(graphPtr(ptr), C.size_t(node), &ids, &weights)
	if st != C.TG_STATUS_OK {
		return nil, nil, statusErr(st)
	}
	return takeU32(ids), takeF32(weights), nil
}

func cgoGraphDegreeHistogram(ptr unsafe.Pointer) ([]uint64, error) {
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

func cgoGraphIndPtr(ptr unsafe.Pointer) ([]int64, error) {
	nodes, _, indptr, _, _, err := rawCSR(ptr)
	if err != nil {
		return nil, err
	}
	out := make([]int64, nodes+1)
	copy(out, unsafe.Slice((*int64)(unsafe.Pointer(indptr)), nodes+1))
	return out, nil
}

func cgoGraphIndices(ptr unsafe.Pointer) ([]uint32, error) {
	_, edges, _, indices, _, err := rawCSR(ptr)
	if err != nil {
		return nil, err
	}
	out := make([]uint32, edges)
	copy(out, unsafe.Slice((*uint32)(unsafe.Pointer(indices)), edges))
	return out, nil
}

func cgoGraphWeights(ptr unsafe.Pointer) ([]float32, error) {
	_, edges, _, _, weights, err := rawCSR(ptr)
	if err != nil {
		return nil, err
	}
	out := make([]float32, edges)
	copy(out, unsafe.Slice((*float32)(unsafe.Pointer(weights)), edges))
	return out, nil
}

func cgoGraphTranspose(ptr unsafe.Pointer) (*Graph, error) {
	var out *C.TgGraph
	st := C.tg_graph_transpose(graphPtr(ptr), &out)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return wrapGraph(out), nil
}

func cgoGraphInducedSubgraph(ptr unsafe.Pointer, nodes []uint32) (*Graph, error) {
	seed := seedsPtr(nodes)
	var out *C.TgGraph
	st := C.tg_graph_induced_subgraph(graphPtr(ptr), seed, C.size_t(len(nodes)), &out)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return wrapGraph(out), nil
}

func cgoGraphFilterEdges(ptr unsafe.Pointer, minWeight float32) (*Graph, error) {
	var out *C.TgGraph
	st := C.tg_graph_filter_edges(graphPtr(ptr), C.float(minWeight), &out)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return wrapGraph(out), nil
}

func cgoGraphNodeNames(ptr unsafe.Pointer) ([]string, error) {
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

func cgoGraphExportCSV(ptr unsafe.Pointer, path string, maxEdges int) error {
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	st := C.tg_export_csv(graphPtr(ptr), cPath, C.size_t(maxEdges))
	if st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func cgoGraphExportGraphAr(ptr unsafe.Pointer, dir string, chunkNodes int) error {
	cDir := C.CString(dir)
	defer C.free(unsafe.Pointer(cDir))
	st := C.tg_export_graphar(graphPtr(ptr), cDir, C.size_t(chunkNodes))
	if st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func cgoGraphExportIPC(ptr unsafe.Pointer, path string) error {
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	st := C.tg_export_ipc(graphPtr(ptr), cPath)
	if st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func cgoGraphDegreeCentrality(ptr unsafe.Pointer, weighted bool, engine Engine) ([]float32, error) {
	var buf C.TgF32Buffer
	st := C.tg_graph_degree_centrality(graphPtr(ptr), C.bool(weighted), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeF32(buf), nil
}

func cgoGraphEigenvectorCentrality(ptr unsafe.Pointer, maxIters uint32, tol float32, engine Engine) ([]float32, error) {
	var buf C.TgF32Buffer
	st := C.tg_graph_eigenvector_centrality(graphPtr(ptr), C.uint32_t(maxIters), C.float(tol), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeF32(buf), nil
}

func cgoGraphKatzCentrality(ptr unsafe.Pointer, alpha, beta float32, maxIters uint32, tol float32, engine Engine) ([]float32, error) {
	var buf C.TgF32Buffer
	st := C.tg_graph_katz_centrality(graphPtr(ptr), C.float(alpha), C.float(beta), C.uint32_t(maxIters), C.float(tol), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeF32(buf), nil
}

func cgoGraphPPR(ptr unsafe.Pointer, seeds []uint32, alpha float32, maxIters uint32, tol float32, engine Engine) ([]float32, error) {
	seed := seedsPtr(seeds)
	var buf C.TgF32Buffer
	st := C.tg_graph_ppr(graphPtr(ptr), seed, C.size_t(len(seeds)), C.float(alpha), C.uint32_t(maxIters), C.float(tol), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeF32(buf), nil
}

func cgoGraphHITS(ptr unsafe.Pointer, maxIters uint32, tol float32, engine Engine) ([]float32, []float32, error) {
	var hubs, authorities C.TgF32Buffer
	st := C.tg_graph_hits(graphPtr(ptr), C.uint32_t(maxIters), C.float(tol), C.TgEngine(engine), &hubs, &authorities)
	if st != C.TG_STATUS_OK {
		return nil, nil, statusErr(st)
	}
	return takeF32(hubs), takeF32(authorities), nil
}

func cgoGraphBetweenness(ptr unsafe.Pointer, kSamples int, normalized bool, engine Engine) ([]float32, error) {
	var buf C.TgF32Buffer
	st := C.tg_graph_betweenness_centrality(graphPtr(ptr), C.size_t(kSamples), C.bool(normalized), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeF32(buf), nil
}

func cgoGraphCloseness(ptr unsafe.Pointer, kSamples int, engine Engine) ([]float32, error) {
	var buf C.TgF32Buffer
	st := C.tg_graph_closeness_centrality(graphPtr(ptr), C.size_t(kSamples), C.bool(false), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeF32(buf), nil
}

func cgoGraphHarmonic(ptr unsafe.Pointer, kSamples int, engine Engine) ([]float32, error) {
	var buf C.TgF32Buffer
	st := C.tg_graph_harmonic_centrality(graphPtr(ptr), C.size_t(kSamples), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeF32(buf), nil
}

func cgoGraphBFS(ptr unsafe.Pointer, source uint32, engine Engine) ([]uint32, error) {
	var buf C.TgU32Buffer
	st := C.tg_graph_bfs(graphPtr(ptr), C.uint32_t(source), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeU32(buf), nil
}

func cgoGraphSSSP(ptr unsafe.Pointer, source uint32, delta float32, engine Engine) ([]float32, error) {
	var buf C.TgF32Buffer
	st := C.tg_graph_sssp(graphPtr(ptr), C.uint32_t(source), C.float(delta), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeF32(buf), nil
}

func cgoGraphAStar(ptr unsafe.Pointer, source, target uint32, engine Engine) (AStarResult, error) {
	var found C.bool
	var distance C.float
	var path C.TgU32Buffer
	st := C.tg_graph_astar(graphPtr(ptr), C.uint32_t(source), C.uint32_t(target), C.TgEngine(engine), &found, &distance, &path)
	if st != C.TG_STATUS_OK {
		return AStarResult{}, statusErr(st)
	}
	return AStarResult{Found: bool(found), Distance: float32(distance), Path: takeU32(path)}, nil
}

func cgoGraphSCC(ptr unsafe.Pointer, engine Engine) ([]uint32, error) {
	var buf C.TgU32Buffer
	st := C.tg_graph_scc(graphPtr(ptr), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeU32(buf), nil
}

func cgoGraphToposort(ptr unsafe.Pointer, engine Engine) ([]uint32, error) {
	var buf C.TgU32Buffer
	st := C.tg_graph_toposort(graphPtr(ptr), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeU32(buf), nil
}

func cgoGraphLouvain(ptr unsafe.Pointer, resolution float32, engine Engine) ([]uint32, float64, error) {
	var labels C.TgU32Buffer
	var communities C.size_t
	var modularity C.double
	st := C.tg_graph_louvain(graphPtr(ptr), C.float(resolution), C.TgEngine(engine), &labels, &communities, &modularity)
	if st != C.TG_STATUS_OK {
		return nil, 0, statusErr(st)
	}
	return takeU32(labels), float64(modularity), nil
}

func cgoGraphLPA(ptr unsafe.Pointer, maxIters uint32, engine Engine) ([]uint32, int, error) {
	var labels C.TgU32Buffer
	var communities C.size_t
	st := C.tg_graph_lpa(graphPtr(ptr), C.uint32_t(maxIters), C.TgEngine(engine), &labels, &communities)
	if st != C.TG_STATUS_OK {
		return nil, 0, statusErr(st)
	}
	return takeU32(labels), int(communities), nil
}

func cgoGraphKCore(ptr unsafe.Pointer, engine Engine) ([]uint32, error) {
	var buf C.TgU32Buffer
	st := C.tg_graph_k_core(graphPtr(ptr), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeU32(buf), nil
}

func cgoGraphTriangles(ptr unsafe.Pointer, engine Engine) (TriangleStats, error) {
	var total C.uint64_t
	var perNode C.TgU64Buffer
	var clustering C.TgF32Buffer
	st := C.tg_graph_triangles(graphPtr(ptr), C.TgEngine(engine), &total, &perNode, &clustering)
	if st != C.TG_STATUS_OK {
		return TriangleStats{}, statusErr(st)
	}
	return TriangleStats{
		Total:           uint64(total),
		PerNode:         takeU64(perNode),
		LocalClustering: takeF32(clustering),
	}, nil
}

func cgoGraphClusteringCoefficient(ptr unsafe.Pointer, engine Engine) ([]float32, error) {
	var buf C.TgF32Buffer
	st := C.tg_graph_clustering_coefficient(graphPtr(ptr), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeF32(buf), nil
}

func cgoGraphMST(ptr unsafe.Pointer, engine Engine) ([]Edge, error) {
	var src, dst C.TgU32Buffer
	var weights C.TgF32Buffer
	st := C.tg_graph_mst(graphPtr(ptr), C.TgEngine(engine), &src, &dst, &weights)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	srcValues := takeU32(src)
	dstValues := takeU32(dst)
	weightValues := takeF32(weights)
	edges := make([]Edge, len(srcValues))
	for i := range srcValues {
		edges[i] = Edge{Src: srcValues[i], Dst: dstValues[i], Weight: weightValues[i]}
	}
	return edges, nil
}

func cgoGraphArticulationPoints(ptr unsafe.Pointer, engine Engine) ([]uint32, error) {
	var buf C.TgU32Buffer
	st := C.tg_graph_articulation_points(graphPtr(ptr), C.TgEngine(engine), &buf)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return takeU32(buf), nil
}

func cgoGraphBridges(ptr unsafe.Pointer, engine Engine) ([]Edge, error) {
	var src, dst C.TgU32Buffer
	st := C.tg_graph_bridges(graphPtr(ptr), C.TgEngine(engine), &src, &dst)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	srcValues := takeU32(src)
	dstValues := takeU32(dst)
	edges := make([]Edge, len(srcValues))
	for i := range srcValues {
		edges[i] = Edge{Src: srcValues[i], Dst: dstValues[i], Weight: 1}
	}
	return edges, nil
}

func cgoImportEdges(edges []Edge, directed bool, numNodes int) (*Graph, error) {
	count := len(edges)
	src := make([]C.uint32_t, count)
	dst := make([]C.uint32_t, count)
	weights := make([]C.float, count)
	for i, edge := range edges {
		src[i] = C.uint32_t(edge.Src)
		dst[i] = C.uint32_t(edge.Dst)
		weights[i] = C.float(edge.Weight)
	}
	var srcPtr *C.uint32_t
	var dstPtr *C.uint32_t
	var weightPtr *C.float
	if count > 0 {
		srcPtr = &src[0]
		dstPtr = &dst[0]
		weightPtr = &weights[0]
	}
	var out *C.TgGraph
	st := C.tg_import_edges(C.size_t(numNodes), srcPtr, dstPtr, weightPtr, C.size_t(count), C.bool(directed), &out)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return wrapGraph(out), nil
}

func cgoImportCSR(numNodes int, indptr []int64, indices []uint32, weights []float32) (*Graph, error) {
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
		return nil, statusErr(st)
	}
	return wrapGraph(out), nil
}

func cgoImportIPCMmap(path string) (*Graph, error) {
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	var out *C.TgGraph
	st := C.tg_import_ipc_mmap(cPath, &out)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return wrapGraph(out), nil
}

func cgoScanIPC(path string, chunkNodes int) (*Graph, error) {
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	var out *C.TgGraph
	st := C.tg_scan_ipc(cPath, C.size_t(chunkNodes), &out)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return wrapGraph(out), nil
}

func withCgoFeatureOptions(opts FeatureCSVOptions, fn func(*C.TgCsvFeatureOptions) C.TgStatus) C.TgStatus {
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

func cgoLoadFeaturesCSV(path string, opts FeatureCSVOptions) (*FeatureSet, error) {
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	var out *C.TgFeatureSet
	st := withCgoFeatureOptions(opts, func(cOpts *C.TgCsvFeatureOptions) C.TgStatus {
		return C.tg_load_features_csv_ex(cPath, cOpts, &out)
	})
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return wrapFeatureSet(out), nil
}

func cgoScanFeaturesCSV(path string, opts FeatureCSVOptions) (*FeatureSet, error) {
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	var out *C.TgFeatureSet
	st := withCgoFeatureOptions(opts, func(cOpts *C.TgCsvFeatureOptions) C.TgStatus {
		return C.tg_scan_features_csv(cPath, cOpts, &out)
	})
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return wrapFeatureSet(out), nil
}

func cgoLoadFeaturesParquet(path, nodeCol, featuresCol string, weightedIDF bool) (*FeatureSet, error) {
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	cNode := C.CString(nodeCol)
	defer C.free(unsafe.Pointer(cNode))
	cFeatures := C.CString(featuresCol)
	defer C.free(unsafe.Pointer(cFeatures))
	var out *C.TgFeatureSet
	st := C.tg_load_features_parquet(cPath, cNode, cFeatures, C.bool(weightedIDF), &out)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return wrapFeatureSet(out), nil
}

func cgoFeaturesDimensions(ptr unsafe.Pointer) (int, int, error) {
	var nodes, features C.size_t
	st := C.tg_features_dimensions((*C.TgFeatureSet)(ptr), &nodes, &features)
	if st != C.TG_STATUS_OK {
		return 0, 0, statusErr(st)
	}
	return int(nodes), int(features), nil
}

func cgoFeaturesIsDiskScanned(ptr unsafe.Pointer) (bool, error) {
	var disk C.bool
	st := C.tg_features_is_disk_scanned((*C.TgFeatureSet)(ptr), &disk)
	if st != C.TG_STATUS_OK {
		return false, statusErr(st)
	}
	return bool(disk), nil
}

func cgoFeaturesImplicitPPR(ptr unsafe.Pointer, seeds []uint32, alpha float32, maxIters uint32, tol float32, engine Engine) ([]float32, []float32, error) {
	seed := seedsPtr(seeds)
	var nodeScores, featureScores C.TgF32Buffer
	st := C.tg_features_implicit_ppr((*C.TgFeatureSet)(ptr), seed, C.size_t(len(seeds)), C.float(alpha), C.uint32_t(maxIters), C.float(tol), C.TgEngine(engine), &nodeScores, &featureScores)
	if st != C.TG_STATUS_OK {
		return nil, nil, statusErr(st)
	}
	return takeF32(nodeScores), takeF32(featureScores), nil
}

func cgoImportTemporalEdges(edges []TemporalEdge, directed bool, numNodes int) (*Graph, error) {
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
		return nil, statusErr(st)
	}
	return wrapGraph(out), nil
}

func cgoGraphFilterTimeWindow(ptr unsafe.Pointer, minTsMs, maxTsMs int64) (*Graph, error) {
	var out *C.TgGraph
	st := C.tg_graph_filter_time_window(graphPtr(ptr), C.int64_t(minTsMs), C.int64_t(maxTsMs), &out)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return wrapGraph(out), nil
}

func cgoGraphAddEdges(ptr unsafe.Pointer, edges []Edge) error {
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

func cgoGraphAddTemporalEdges(ptr unsafe.Pointer, edges []TemporalEdge) error {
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

func cgoGraphRemoveEdges(ptr unsafe.Pointer, edges []Edge) error {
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

func cgoGraphCompact(ptr unsafe.Pointer) error {
	st := C.tg_graph_compact(graphPtr(ptr))
	if st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func cgoGraphPendingDeltaEdges(ptr unsafe.Pointer) (int, error) {
	var pending C.size_t
	st := C.tg_graph_pending_delta_edges(graphPtr(ptr), &pending)
	if st != C.TG_STATUS_OK {
		return 0, statusErr(st)
	}
	return int(pending), nil
}

func cgoGraphCompactToIPC(ptr unsafe.Pointer, ipcPath string) error {
	cPath := C.CString(ipcPath)
	defer C.free(unsafe.Pointer(cPath))
	st := C.tg_graph_compact_to_ipc(graphPtr(ptr), cPath)
	if st != C.TG_STATUS_OK {
		return statusErr(st)
	}
	return nil
}

func cgoExportPG(ptr unsafe.Pointer, dsn, table string) (int, error) {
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

func cgoExportNodeScoresPG(ptr unsafe.Pointer, dsn, table string, scores []float32) (int, error) {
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

func cgoExportNodeLabelsPG(ptr unsafe.Pointer, dsn, table string, labels []uint32) (int, error) {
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

func cgoGraphRefreshStats(ptr unsafe.Pointer) (int, int, bool, float64, error) {
	var n, e C.size_t
	var dir C.bool
	var dens C.double
	st := C.tg_graph_stats(graphPtr(ptr), &n, &e, &dir, &dens)
	if st != C.TG_STATUS_OK {
		return 0, 0, false, 0, statusErr(st)
	}
	return int(n), int(e), bool(dir), float64(dens), nil
}

func cgoBuildCosineKNNF16(vecPtr unsafe.Pointer, opts BuildOptions) (*Graph, error) {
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
		return nil, statusErr(st)
	}
	return wrapGraph(outG), nil
}

func cgoExportHTML(ptr unsafe.Pointer, htmlPath string, numNodes int, opts HTMLExportOptions) error {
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

func cgoGraphLayoutForceAtlas2(ptr unsafe.Pointer, iterations uint32, communities []uint32) ([]float32, []float32, error) {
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

func cgoBuildFromKernelJSON(nodesJSON, specJSON string, engine Engine) (*Graph, error) {
	cNodes := C.CString(nodesJSON)
	defer C.free(unsafe.Pointer(cNodes))
	cSpec := C.CString(specJSON)
	defer C.free(unsafe.Pointer(cSpec))
	var out *C.TgGraph
	st := C.tg_build_from_kernel_json(cNodes, cSpec, C.TgEngine(engine), &out)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return wrapGraph(out), nil
}

func cgoGraphMapEdgesKernelJSON(ptr unsafe.Pointer, nodesJSON, specJSON string) (*Graph, error) {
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
		return nil, statusErr(st)
	}
	return wrapGraph(out), nil
}

func cgoGraphPropagateJSON(ptr unsafe.Pointer, specJSON string, engine Engine) (*PropagateResult, error) {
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
	return &PropagateResult{
		States:     takeF32(outStates),
		Channels:   int(outCh),
		Iterations: uint32(outIters),
		ResidualL1: float32(outRes),
	}, nil
}

func cgoNewImplicitGraph(numNodes, dim int, queryFactors, keyFactors []float32, featureMapJSON string) (*ImplicitGraph, error) {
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
		return nil, statusErr(st)
	}
	raw := unsafe.Pointer(out)
	return &ImplicitGraph{
		rawPtr: raw,
		release: func() {
			C.tg_implicit_graph_free((*C.TgImplicitGraph)(raw))
		},
		Nodes: numNodes,
		Dim:   dim,
	}, nil
}

func cgoImplicitGraphPageRank(ptr unsafe.Pointer, seeds []uint32, alpha float32, maxIters uint32, tolL1 float32) ([]float32, error) {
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

func cgoImplicitGraphHITS(ptr unsafe.Pointer, maxIters uint32, tol float32) ([]float32, []float32, error) {
	var h, a C.TgF32Buffer
	st := C.tg_implicit_graph_hits((*C.TgImplicitGraph)(ptr), C.uint32_t(maxIters), C.float(tol), &h, &a)
	if st != C.TG_STATUS_OK {
		return nil, nil, statusErr(st)
	}
	return takeF32(h), takeF32(a), nil
}

func cgoImplicitGraphMaterializeTopK(ptr unsafe.Pointer, topK int, thresholdTau float32) (*Graph, error) {
	var out *C.TgGraph
	st := C.tg_implicit_graph_materialize_topk((*C.TgImplicitGraph)(ptr), C.size_t(topK), C.float(thresholdTau), &out)
	if st != C.TG_STATUS_OK {
		return nil, statusErr(st)
	}
	return wrapGraph(out), nil
}
