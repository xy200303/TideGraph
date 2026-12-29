//go:build tidegraph_cgo && cgo

package ffi

/*
#include <stdlib.h>
#include <stdint.h>
#include "arrow_batch.h"
*/
import "C"

import (
	"fmt"
	"unsafe"
)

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
