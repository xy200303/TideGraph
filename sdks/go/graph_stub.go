//go:build !tidegraph_cgo

package tidegraph

import "unsafe"

// Every local call reports ErrCgoNotEnabledBuild in the default build: only the remote ring client
// is available there.

func cgoGraphDegree(_ unsafe.Pointer, _ uint32) (uint32, error) {
	return 0, ErrCgoNotEnabledBuild
}

func cgoGraphEdgeWeight(_ unsafe.Pointer, _, _ uint32) (float32, bool, error) {
	return 0, false, ErrCgoNotEnabledBuild
}

func cgoGraphNeighbors(_ unsafe.Pointer, _ uint32) ([]uint32, []float32, error) {
	return nil, nil, ErrCgoNotEnabledBuild
}

func cgoGraphDegreeHistogram(_ unsafe.Pointer) ([]uint64, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoGraphIndPtr(_ unsafe.Pointer) ([]int64, error) { return nil, ErrCgoNotEnabledBuild }

func cgoGraphIndices(_ unsafe.Pointer) ([]uint32, error) { return nil, ErrCgoNotEnabledBuild }

func cgoGraphWeights(_ unsafe.Pointer) ([]float32, error) { return nil, ErrCgoNotEnabledBuild }

func cgoGraphTranspose(_ unsafe.Pointer) (*Graph, error) { return nil, ErrCgoNotEnabledBuild }

func cgoGraphInducedSubgraph(_ unsafe.Pointer, _ []uint32) (*Graph, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoGraphFilterEdges(_ unsafe.Pointer, _ float32) (*Graph, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoGraphNodeNames(_ unsafe.Pointer) ([]string, error) { return nil, ErrCgoNotEnabledBuild }

func cgoGraphExportCSV(_ unsafe.Pointer, _ string, _ int) error { return ErrCgoNotEnabledBuild }

func cgoGraphExportGraphAr(_ unsafe.Pointer, _ string, _ int) error {
	return ErrCgoNotEnabledBuild
}

func cgoGraphExportIPC(_ unsafe.Pointer, _ string) error { return ErrCgoNotEnabledBuild }

func cgoGraphDegreeCentrality(_ unsafe.Pointer, _ bool, _ Engine) ([]float32, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoGraphEigenvectorCentrality(_ unsafe.Pointer, _ uint32, _ float32, _ Engine) ([]float32, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoGraphKatzCentrality(_ unsafe.Pointer, _, _ float32, _ uint32, _ float32, _ Engine) ([]float32, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoGraphPPR(_ unsafe.Pointer, _ []uint32, _ float32, _ uint32, _ float32, _ Engine) ([]float32, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoGraphHITS(_ unsafe.Pointer, _ uint32, _ float32, _ Engine) ([]float32, []float32, error) {
	return nil, nil, ErrCgoNotEnabledBuild
}

func cgoGraphBetweenness(_ unsafe.Pointer, _ int, _ bool, _ Engine) ([]float32, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoGraphCloseness(_ unsafe.Pointer, _ int, _ Engine) ([]float32, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoGraphHarmonic(_ unsafe.Pointer, _ int, _ Engine) ([]float32, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoGraphBFS(_ unsafe.Pointer, _ uint32, _ Engine) ([]uint32, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoGraphSSSP(_ unsafe.Pointer, _ uint32, _ float32, _ Engine) ([]float32, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoGraphAStar(_ unsafe.Pointer, _, _ uint32, _ Engine) (AStarResult, error) {
	return AStarResult{}, ErrCgoNotEnabledBuild
}

func cgoGraphSCC(_ unsafe.Pointer, _ Engine) ([]uint32, error) { return nil, ErrCgoNotEnabledBuild }

func cgoGraphToposort(_ unsafe.Pointer, _ Engine) ([]uint32, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoGraphLouvain(_ unsafe.Pointer, _ float32, _ Engine) ([]uint32, float64, error) {
	return nil, 0, ErrCgoNotEnabledBuild
}

func cgoGraphLPA(_ unsafe.Pointer, _ uint32, _ Engine) ([]uint32, int, error) {
	return nil, 0, ErrCgoNotEnabledBuild
}

func cgoGraphKCore(_ unsafe.Pointer, _ Engine) ([]uint32, error) { return nil, ErrCgoNotEnabledBuild }

func cgoGraphTriangles(_ unsafe.Pointer, _ Engine) (TriangleStats, error) {
	return TriangleStats{}, ErrCgoNotEnabledBuild
}

func cgoGraphClusteringCoefficient(_ unsafe.Pointer, _ Engine) ([]float32, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoGraphMST(_ unsafe.Pointer, _ Engine) ([]Edge, error) { return nil, ErrCgoNotEnabledBuild }

func cgoGraphArticulationPoints(_ unsafe.Pointer, _ Engine) ([]uint32, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoGraphBridges(_ unsafe.Pointer, _ Engine) ([]Edge, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoImportEdges(_ []Edge, _ bool, _ int) (*Graph, error) { return nil, ErrCgoNotEnabledBuild }

func cgoImportCSR(_ int, _ []int64, _ []uint32, _ []float32) (*Graph, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoImportIPCMmap(_ string) (*Graph, error) { return nil, ErrCgoNotEnabledBuild }

func cgoScanIPC(_ string, _ int) (*Graph, error) { return nil, ErrCgoNotEnabledBuild }

func cgoLoadFeaturesCSV(_ string, _ FeatureCSVOptions) (*FeatureSet, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoScanFeaturesCSV(_ string, _ FeatureCSVOptions) (*FeatureSet, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoLoadFeaturesParquet(_, _, _ string, _ bool) (*FeatureSet, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoFeaturesDimensions(_ unsafe.Pointer) (int, int, error) {
	return 0, 0, ErrCgoNotEnabledBuild
}

func cgoFeaturesIsDiskScanned(_ unsafe.Pointer) (bool, error) {
	return false, ErrCgoNotEnabledBuild
}

func cgoFeaturesImplicitPPR(_ unsafe.Pointer, _ []uint32, _ float32, _ uint32, _ float32, _ Engine) ([]float32, []float32, error) {
	return nil, nil, ErrCgoNotEnabledBuild
}

func cgoImportTemporalEdges(_ []TemporalEdge, _ bool, _ int) (*Graph, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoGraphFilterTimeWindow(_ unsafe.Pointer, _, _ int64) (*Graph, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoGraphAddEdges(_ unsafe.Pointer, _ []Edge) error {
	return ErrCgoNotEnabledBuild
}

func cgoGraphAddTemporalEdges(_ unsafe.Pointer, _ []TemporalEdge) error {
	return ErrCgoNotEnabledBuild
}

func cgoGraphRemoveEdges(_ unsafe.Pointer, _ []Edge) error {
	return ErrCgoNotEnabledBuild
}

func cgoGraphCompact(_ unsafe.Pointer) error {
	return ErrCgoNotEnabledBuild
}

func cgoGraphPendingDeltaEdges(_ unsafe.Pointer) (int, error) {
	return 0, ErrCgoNotEnabledBuild
}

func cgoGraphRefreshStats(_ unsafe.Pointer) (int, int, bool, float64, error) {
	return 0, 0, false, 0, ErrCgoNotEnabledBuild
}

func cgoBuildCosineKNNF16(_ unsafe.Pointer, _ BuildOptions) (*Graph, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoExportHTML(_ unsafe.Pointer, _ string, _ int, _ HTMLExportOptions) error {
	return ErrCgoNotEnabledBuild
}

func cgoGraphLayoutForceAtlas2(_ unsafe.Pointer, _ uint32, _ []uint32) ([]float32, []float32, error) {
	return nil, nil, ErrCgoNotEnabledBuild
}

func cgoBuildFromKernelJSON(_, _ string, _ Engine) (*Graph, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoGraphMapEdgesKernelJSON(_ unsafe.Pointer, _, _ string) (*Graph, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoGraphPropagateJSON(_ unsafe.Pointer, _ string, _ Engine) (*PropagateResult, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoNewImplicitGraph(_, _ int, _, _ []float32, _ string) (*ImplicitGraph, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoImplicitGraphPageRank(_ unsafe.Pointer, _ []uint32, _ float32, _ uint32, _ float32) ([]float32, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoImplicitGraphHITS(_ unsafe.Pointer, _ uint32, _ float32) ([]float32, []float32, error) {
	return nil, nil, ErrCgoNotEnabledBuild
}

func cgoImplicitGraphMaterializeTopK(_ unsafe.Pointer, _ int, _ float32) (*Graph, error) {
	return nil, ErrCgoNotEnabledBuild
}

func cgoGraphCompactToIPC(_ unsafe.Pointer, _ string) error {
	return ErrCgoNotEnabledBuild
}

func cgoExportPG(_ unsafe.Pointer, _, _ string) (int, error) {
	return 0, ErrCgoNotEnabledBuild
}

func cgoExportNodeScoresPG(_ unsafe.Pointer, _, _ string, _ []float32) (int, error) {
	return 0, ErrCgoNotEnabledBuild
}

func cgoExportNodeLabelsPG(_ unsafe.Pointer, _, _ string, _ []uint32) (int, error) {
	return 0, ErrCgoNotEnabledBuild
}
