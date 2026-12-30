//go:build !tidegraph_cgo || !cgo

package ffi

import (
	"bytes"
	"context"
	"unsafe"

	"github.com/RoaringBitmap/roaring"
)

func Version() (string, error)                  { return "", ErrNotEnabled }
func SetEngine(_ int) error                     { return ErrNotEnabled }
func SetEngineName(_ string) error              { return ErrNotEnabled }
func CurrentEngineName() (string, error)        { return "", ErrNotEnabled }
func ListBackendsJSON() (string, error)         { return "", ErrNotEnabled }
func ConnectCluster(_ []string, _ string) error { return ErrNotEnabled }
func ResetEngine() error                        { return ErrNotEnabled }
func ImportCSV(_ string, _ bool, _ byte, _ bool) (GraphRaw, error) {
	return GraphRaw{}, ErrNotEnabled
}
func ImportCSVWithOptions(_ string, _ CSVEdgeOpts) (GraphRaw, error) {
	return GraphRaw{}, ErrNotEnabled
}
func PreflightCSV(_ string, _ CSVEdgeOpts, _ ...PreflightTarget) (string, error) {
	return "", ErrNotEnabled
}
func PreflightCatalogJSON(_ string, _ string, _ CatalogOptions, _ ...PreflightTarget) (string, error) {
	return "", ErrNotEnabled
}
func ImportIPC(_ string, _ CatalogOptions) (GraphRaw, error)     { return GraphRaw{}, ErrNotEnabled }
func ImportGraphAr(_ string, _ CatalogOptions) (GraphRaw, error) { return GraphRaw{}, ErrNotEnabled }
func ImportEdges(_ []EdgeItem, _ bool, _ int) (GraphRaw, error) {
	return GraphRaw{}, ErrNotEnabled
}
func ImportTemporalEdges(_ []TemporalEdgeItem, _ bool, _ int) (GraphRaw, error) {
	return GraphRaw{}, ErrNotEnabled
}
func ImportCSR(_ int, _ []int64, _ []uint32, _ []float32) (GraphRaw, error) {
	return GraphRaw{}, ErrNotEnabled
}
func ImportPG(_, _ string, _ bool) (GraphRaw, error) { return GraphRaw{}, ErrNotEnabled }
func ImportPGWithOptions(_, _ string, _ PGEdgeOpts) (GraphRaw, error) {
	return GraphRaw{}, ErrNotEnabled
}
func PreflightPG(_, _ string, _ PGEdgeOpts, _ uint32, _ ...PreflightTarget) (string, error) {
	return "", ErrNotEnabled
}

func EncodeFeaturesCSR(_ int, _ []int64, _ []uint32, _ bool) (FeatureSetRaw, error) {
	return FeatureSetRaw{}, ErrNotEnabled
}
func LoadFeaturesCSV(_ string, _ FeatureLoadOpts) (FeatureSetRaw, error) {
	return FeatureSetRaw{}, ErrNotEnabled
}
func LoadFeaturesParquet(_ string, _ FeatureLoadOpts) (FeatureSetRaw, error) {
	return FeatureSetRaw{}, ErrNotEnabled
}
func FeaturesDimensions(_ unsafe.Pointer) (int, int, error) { return 0, 0, ErrNotEnabled }
func FeaturesIsDiskScanned(_ unsafe.Pointer) (bool, error)  { return false, ErrNotEnabled }
func FeaturesImplicitPPR(_ unsafe.Pointer, _ []uint32, _ float32, _ uint32, _ float32, _ int) ([]float32, []float32, error) {
	return nil, nil, ErrNotEnabled
}
func BuildJaccard(_ unsafe.Pointer, _ BuildOpts) (GraphRaw, error) {
	return GraphRaw{}, ErrNotEnabled
}
func BuildMinHash(_ unsafe.Pointer, _ BuildOpts) (GraphRaw, error) {
	return GraphRaw{}, ErrNotEnabled
}

func LoadVectors(_ []float32, _ int) (VectorSetRaw, error) { return VectorSetRaw{}, ErrNotEnabled }
func LoadVectorsPG(_, _ string) (VectorSetRaw, error)      { return VectorSetRaw{}, ErrNotEnabled }
func BuildCosineKNN(_ unsafe.Pointer, _ BuildOpts) (GraphRaw, error) {
	return GraphRaw{}, ErrNotEnabled
}
func BuildCosineKNNF16(_ unsafe.Pointer, _ BuildOpts) (GraphRaw, error) {
	return GraphRaw{}, ErrNotEnabled
}

func GraphRefreshStats(_ unsafe.Pointer) (int, int, bool, float64, error) {
	return 0, 0, false, 0, ErrNotEnabled
}
func GraphEdgeCounts(_ unsafe.Pointer) (int, int, int, error) { return 0, 0, 0, ErrNotEnabled }
func GraphDegree(_ unsafe.Pointer, _ uint32) (uint32, error)  { return 0, ErrNotEnabled }
func GraphEdgeWeight(_ unsafe.Pointer, _, _ uint32) (float32, bool, error) {
	return 0, false, ErrNotEnabled
}
func GraphNeighbors(_ unsafe.Pointer, _ uint32) ([]uint32, []float32, error) {
	return nil, nil, ErrNotEnabled
}
func GraphDegreeHistogram(_ unsafe.Pointer) ([]uint64, error) { return nil, ErrNotEnabled }
func GraphIndPtr(_ unsafe.Pointer) ([]int64, error)           { return nil, ErrNotEnabled }
func GraphIndices(_ unsafe.Pointer) ([]uint32, error)         { return nil, ErrNotEnabled }
func GraphWeights(_ unsafe.Pointer) ([]float32, error)        { return nil, ErrNotEnabled }
func GraphNodeNames(_ unsafe.Pointer) ([]string, error)       { return nil, ErrNotEnabled }
func GraphSubgraph(_ unsafe.Pointer, _ []uint32, _ int) (GraphRaw, error) {
	return GraphRaw{}, ErrNotEnabled
}
func GraphTranspose(_ unsafe.Pointer) (GraphRaw, error) { return GraphRaw{}, ErrNotEnabled }
func GraphInducedSubgraph(_ unsafe.Pointer, _ []uint32) (GraphRaw, error) {
	return GraphRaw{}, ErrNotEnabled
}
func GraphFilterEdges(_ unsafe.Pointer, _ float32) (GraphRaw, error) {
	return GraphRaw{}, ErrNotEnabled
}
func GraphFilterTimeWindow(_ unsafe.Pointer, _, _ int64) (GraphRaw, error) {
	return GraphRaw{}, ErrNotEnabled
}

func GraphAddEdges(_ unsafe.Pointer, _ []EdgeItem) error                   { return ErrNotEnabled }
func GraphAddTemporalEdges(_ unsafe.Pointer, _ []TemporalEdgeItem) error   { return ErrNotEnabled }
func GraphRemoveEdges(_ unsafe.Pointer, _ []EdgeItem) error                { return ErrNotEnabled }
func GraphCompact(_ unsafe.Pointer) error                                  { return ErrNotEnabled }
func GraphPendingDeltaEdges(_ unsafe.Pointer) (int, error)                 { return 0, ErrNotEnabled }
func GraphRemoveEdgesByID(_, _, _ unsafe.Pointer) error                    { return ErrNotEnabled }
func GraphCompactDisk(_ context.Context, _ unsafe.Pointer, _ string) error { return ErrNotEnabled }
func GraphCompactToIPC(_ unsafe.Pointer, _ string) error                   { return ErrNotEnabled }

func GraphExportCSV(_ unsafe.Pointer, _ string, _ int) error     { return ErrNotEnabled }
func GraphExportGraphAr(_ unsafe.Pointer, _ string, _ int) error { return ErrNotEnabled }
func GraphExportIPC(_ unsafe.Pointer, _ string) error            { return ErrNotEnabled }
func ExportPG(_ unsafe.Pointer, _, _ string) (int, error)        { return 0, ErrNotEnabled }
func ExportNodeScoresPG(_ unsafe.Pointer, _, _ string, _ []float32) (int, error) {
	return 0, ErrNotEnabled
}
func ExportNodeLabelsPG(_ unsafe.Pointer, _, _ string, _ []uint32) (int, error) {
	return 0, ErrNotEnabled
}
func ExportHTML(_ unsafe.Pointer, _ string, _ int, _ HTMLExportOpts) error { return ErrNotEnabled }
func GraphLayoutForceAtlas2(_ unsafe.Pointer, _ uint32, _ []uint32) ([]float32, []float32, error) {
	return nil, nil, ErrNotEnabled
}

func GraphPageRank(_ unsafe.Pointer, _ float32, _ uint32, _ float32, _ int) ([]float32, error) {
	return nil, ErrNotEnabled
}
func GraphPPR(_ unsafe.Pointer, _ []uint32, _ float32, _ uint32, _ float32, _ int) ([]float32, error) {
	return nil, ErrNotEnabled
}
func GraphHITS(_ unsafe.Pointer, _ uint32, _ float32, _ int) ([]float32, []float32, error) {
	return nil, nil, ErrNotEnabled
}
func GraphDegreeCentrality(_ unsafe.Pointer, _ bool, _ int) ([]float32, error) {
	return nil, ErrNotEnabled
}
func GraphEigenvectorCentrality(_ unsafe.Pointer, _ uint32, _ float32, _ int) ([]float32, error) {
	return nil, ErrNotEnabled
}
func GraphKatzCentrality(_ unsafe.Pointer, _, _ float32, _ uint32, _ float32, _ int) ([]float32, error) {
	return nil, ErrNotEnabled
}
func GraphBetweenness(_ unsafe.Pointer, _ int, _ bool, _ int) ([]float32, error) {
	return nil, ErrNotEnabled
}
func GraphCloseness(_ unsafe.Pointer, _ int, _ int) ([]float32, error) { return nil, ErrNotEnabled }
func GraphHarmonic(_ unsafe.Pointer, _ int, _ int) ([]float32, error)  { return nil, ErrNotEnabled }
func GraphBFS(_ unsafe.Pointer, _ uint32, _ int) ([]uint32, error)     { return nil, ErrNotEnabled }
func GraphSSSP(_ unsafe.Pointer, _ uint32, _ float32, _ int) ([]float32, error) {
	return nil, ErrNotEnabled
}
func GraphAStar(_ unsafe.Pointer, _, _ uint32, _ int) (AStarResultRaw, error) {
	return AStarResultRaw{}, ErrNotEnabled
}
func GraphWCC(_ unsafe.Pointer, _ int) ([]uint32, error)      { return nil, ErrNotEnabled }
func GraphSCC(_ unsafe.Pointer, _ int) ([]uint32, error)      { return nil, ErrNotEnabled }
func GraphToposort(_ unsafe.Pointer, _ int) ([]uint32, error) { return nil, ErrNotEnabled }
func GraphLeiden(_ unsafe.Pointer, _ float32, _ int) ([]uint32, float64, error) {
	return nil, 0, ErrNotEnabled
}
func GraphLouvain(_ unsafe.Pointer, _ float32, _ int) ([]uint32, float64, error) {
	return nil, 0, ErrNotEnabled
}
func GraphLPA(_ unsafe.Pointer, _ uint32, _ int) ([]uint32, int, error) {
	return nil, 0, ErrNotEnabled
}
func GraphKCore(_ unsafe.Pointer, _ int) ([]uint32, error) { return nil, ErrNotEnabled }
func GraphSBMFit(_ unsafe.Pointer, _ []uint32, _ uint32, _ string, _ int) (SBMFitResult, error) {
	return SBMFitResult{}, ErrNotEnabled
}
func GraphTriangles(_ unsafe.Pointer, _ int) (TriangleStatsRaw, error) {
	return TriangleStatsRaw{}, ErrNotEnabled
}
func GraphClusteringCoefficient(_ unsafe.Pointer, _ int) ([]float32, error) {
	return nil, ErrNotEnabled
}
func GraphExplainMST(_ unsafe.Pointer, _ int, _ string) (string, error) { return "", ErrNotEnabled }
func GraphMST(_ unsafe.Pointer, _ int, _ string, _ *string) ([]EdgeItem, error) {
	return nil, ErrNotEnabled
}
func GraphArticulationPoints(_ unsafe.Pointer, _ int) ([]uint32, error) { return nil, ErrNotEnabled }
func GraphBridges(_ unsafe.Pointer, _ int) ([]EdgeItem, error)          { return nil, ErrNotEnabled }

func BuildFromKernelJSON(_, _ string, _ int, _, _ string) (GraphRaw, error) {
	return GraphRaw{}, ErrNotEnabled
}
func GraphMapEdgesKernelJSON(_ unsafe.Pointer, _, _ string) (GraphRaw, error) {
	return GraphRaw{}, ErrNotEnabled
}
func GraphPropagateJSON(_ unsafe.Pointer, _ string, _ int) (*PropagateResultRaw, error) {
	return nil, ErrNotEnabled
}

func NewImplicitGraph(_, _ int, _, _ []float32, _ string) (ImplicitGraphRaw, error) {
	return ImplicitGraphRaw{}, ErrNotEnabled
}
func ImplicitGraphPageRank(_ unsafe.Pointer, _ []uint32, _ float32, _ uint32, _ float32) ([]float32, error) {
	return nil, ErrNotEnabled
}
func ImplicitGraphHITS(_ unsafe.Pointer, _ uint32, _ float32) ([]float32, []float32, error) {
	return nil, nil, ErrNotEnabled
}
func ImplicitGraphMaterializeTopK(_ unsafe.Pointer, _ int, _ float32) (GraphRaw, error) {
	return GraphRaw{}, ErrNotEnabled
}

func HasPostgresBackend() bool    { return false }
func HasRedbBackend() bool        { return false }
func HasObjectStoreBackend() bool { return false }

func ImportGraphArURI(_ string) (GraphRaw, error) { return GraphRaw{}, ErrNotEnabled }
func ImportTypedEdges(_ []TypedEdgeItem, _ []uint16, _ bool, _ int) (GraphRaw, error) {
	return GraphRaw{}, ErrNotEnabled
}
func GraphAddTypedEdges(_ unsafe.Pointer, _ []TypedEdgeItem) error { return ErrNotEnabled }
func GraphSetNodeTypes(_ unsafe.Pointer, _ []NodeTypeItem) error   { return ErrNotEnabled }
func GraphContextSubgraphJSON(_ unsafe.Pointer, _ string) (string, GraphRaw, error) {
	return "", GraphRaw{}, ErrNotEnabled
}
func GraphCausalSubgraphJSON(_ unsafe.Pointer, _ string) (string, GraphRaw, error) {
	return "", GraphRaw{}, ErrNotEnabled
}

func EncodeRoaring(nodes []uint32) ([]byte, error) {
	bm := roaring.BitmapOf(nodes...)
	var buf bytes.Buffer
	if _, err := bm.WriteTo(&buf); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func DecodeRoaring(roaringBytes []byte) ([]uint32, error) {
	if len(roaringBytes) == 0 {
		return nil, ErrInvalidConfig
	}
	bm := roaring.New()
	if _, err := bm.ReadFrom(bytes.NewReader(roaringBytes)); err != nil {
		return nil, err
	}
	return bm.ToArray(), nil
}

func GraphFilterNodesRoaring(_ unsafe.Pointer, _ []byte) (GraphRaw, error) {
	return GraphRaw{}, ErrNotEnabled
}
func GraphSubgraphRoaring(_ unsafe.Pointer, _ []uint32, _ int, _ []byte) (GraphRaw, error) {
	return GraphRaw{}, ErrNotEnabled
}
func GraphBFSRoaring(_ unsafe.Pointer, _ uint32, _ []byte) ([]uint32, error) {
	return nil, ErrNotEnabled
}
func GraphPageRankRoaring(_ unsafe.Pointer, _ float32, _ uint32, _ float32, _ []byte) ([]float32, error) {
	return nil, ErrNotEnabled
}
func GraphPPRRoaring(_ unsafe.Pointer, _ []uint32, _ float32, _ uint32, _ float32, _ []byte) ([]float32, error) {
	return nil, ErrNotEnabled
}
func GraphLeidenRoaring(_ unsafe.Pointer, _ float32, _ []byte) ([]uint32, float64, error) {
	return nil, 0, ErrNotEnabled
}

func MetaStoreOpen(_ string) (MetaStoreRaw, error) {
	return MetaStoreRaw{}, ErrNotEnabled
}
func MetaInternNodes(_ unsafe.Pointer, _ []string) ([]uint32, error) {
	return nil, ErrNotEnabled
}
func MetaLookupID(_ unsafe.Pointer, _ string) (uint32, bool, error) {
	return 0, false, ErrNotEnabled
}
func MetaLookupKey(_ unsafe.Pointer, _ uint32) (string, bool, error) {
	return "", false, ErrNotEnabled
}
func MetaNumNodes(_ unsafe.Pointer) (uint32, error) {
	return 0, ErrNotEnabled
}
func MetaSetWatermark(_ unsafe.Pointer, _ string, _ int64, _ string) error {
	return ErrNotEnabled
}
func MetaGetWatermarkJSON(_ unsafe.Pointer, _ string) (string, bool, error) {
	return "", false, ErrNotEnabled
}
func MetaInternSpaceNodes(_ unsafe.Pointer, _ string, _ []string) ([]uint32, error) {
	return nil, ErrNotEnabled
}
func MetaResolveSpaceNodes(_ unsafe.Pointer, _ string, _ []uint32) ([]string, error) {
	return nil, ErrNotEnabled
}

func ImportArrowStream(_ unsafe.Pointer, _ ArrowEdgeOpts) (GraphRaw, error) {
	return GraphRaw{}, ErrNotEnabled
}

func PreflightArrowJSON(_, _ unsafe.Pointer, _ ArrowEdgeOpts, _ ...PreflightTarget) (string, error) {
	return "", ErrNotEnabled
}

func ImportArrowBatch(_, _ unsafe.Pointer, _ ArrowEdgeOpts) (GraphRaw, error) {
	return GraphRaw{}, ErrNotEnabled
}

func GraphExportArrowCSR(_ unsafe.Pointer, _ ArrowCSROut) error {
	return ErrNotEnabled
}

func GraphBellmanFord(_ unsafe.Pointer, _ uint32, _ int) (BellmanFordResultRaw, error) {
	return BellmanFordResultRaw{}, ErrNotEnabled
}
func GraphKShortestPaths(_ unsafe.Pointer, _, _ uint32, _ int, _ int) ([]ShortestPathRaw, error) {
	return nil, ErrNotEnabled
}
func GraphFindCycle(_ unsafe.Pointer, _ bool, _ uint32, _ int) ([]uint32, bool, error) {
	return nil, false, ErrNotEnabled
}
func GraphMaxFlow(_ unsafe.Pointer, _, _ uint32, _ int) (MaxFlowResultRaw, error) {
	return MaxFlowResultRaw{}, ErrNotEnabled
}
func GraphKTruss(_ unsafe.Pointer, _ int) (KTrussResultRaw, error) {
	return KTrussResultRaw{}, ErrNotEnabled
}
func GraphGreedyColoring(_ unsafe.Pointer, _ int) (ColoringResultRaw, error) {
	return ColoringResultRaw{}, ErrNotEnabled
}
func GraphLinkPrediction(_ unsafe.Pointer, _, _ []uint32, _ int, _ int) ([]float32, error) {
	return nil, ErrNotEnabled
}
func GraphMaxWeightMatching(_ unsafe.Pointer, _ bool, _ int) (MatchingResultRaw, error) {
	return MatchingResultRaw{}, ErrNotEnabled
}
func GraphSteinerTree(_ unsafe.Pointer, _ []uint32, _ int) ([]EdgeItem, error) {
	return nil, ErrNotEnabled
}
func GraphERGMFitJSON(_ unsafe.Pointer, _ string, _ int) (string, error) {
	return "", ErrNotEnabled
}
func GraphERGMSimulateJSON(_ unsafe.Pointer, _ string, _ int) (GraphRaw, error) {
	return GraphRaw{}, ErrNotEnabled
}
func GraphERGMGofJSON(_ unsafe.Pointer, _ string, _ int) (string, error) {
	return "", ErrNotEnabled
}

func ExplainBFSBatches(_ unsafe.Pointer, _ uint32, _ int, _ BatchOptions) (string, error) {
	return "", ErrNotEnabled
}
func OpenBFS(_ context.Context, _ unsafe.Pointer, _ uint32, _ int, _ BatchOptions) (BatchReader[uint32], error) {
	return nil, ErrNotEnabled
}

func ExplainWCCBatches(_ unsafe.Pointer, _ int, _ BatchOptions) (string, error) {
	return "", ErrNotEnabled
}
func OpenWCC(_ context.Context, _ unsafe.Pointer, _ int, _ BatchOptions) (BatchReader[uint32], error) {
	return nil, ErrNotEnabled
}

func ExplainPageRankBatches(_ unsafe.Pointer, _ PageRankParams, _ int, _ BatchOptions) (string, error) {
	return "", ErrNotEnabled
}
func OpenPageRank(_ context.Context, _ unsafe.Pointer, _ PageRankParams, _ int, _ BatchOptions) (BatchReader[float32], error) {
	return nil, ErrNotEnabled
}
