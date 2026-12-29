//go:build tidegraph_cgo && cgo

package ffi

/*
#include <stdlib.h>
#include <stdint.h>
#include "arrow_batch.h"

static inline const void* tg_mst_column(const struct ArrowArray* batch, int idx) {
    return batch->children[idx]->buffers[1];
}
*/
import "C"

import (
	"fmt"
	"runtime"
	"strings"
	"unsafe"
)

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
