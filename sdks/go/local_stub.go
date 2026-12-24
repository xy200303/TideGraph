//go:build !tidegraph_cgo

package tidegraph

import "unsafe"

func cgoSetEngine(_ Engine) error                  { return ErrCgoNotEnabledBuild }
func cgoSetEngineName(_ string) error              { return ErrCgoNotEnabledBuild }
func cgoCurrentEngineName() (string, error)        { return "", ErrCgoNotEnabledBuild }
func cgoListBackendsJSON() (string, error)         { return "", ErrCgoNotEnabledBuild }
func cgoConnectCluster(_ []string, _ string) error { return ErrCgoNotEnabledBuild }
func cgoResetEngine() error                        { return ErrCgoNotEnabledBuild }
func cgoImportCSV(_ string, _ bool, _ byte, _ bool) (*Graph, error) {
	return nil, ErrCgoNotEnabledBuild
}
func cgoImportCSVWithOptions(_ string, _ CSVEdgeOptions) (*Graph, error) {
	return nil, ErrCgoNotEnabledBuild
}
func cgoScanCSV(_ string, _ CSVEdgeOptions) (*Graph, error) {
	return nil, ErrCgoNotEnabledBuild
}
func cgoImportGraphAr(_ string) (*Graph, error) { return nil, ErrCgoNotEnabledBuild }
func cgoScanGraphAr(_ string) (*Graph, error)   { return nil, ErrCgoNotEnabledBuild }
func cgoEncodeFeaturesCSR(_ int, _ []int64, _ []uint32, _ bool) (*FeatureSet, error) {
	return nil, ErrCgoNotEnabledBuild
}
func cgoLoadVectors(_ []float32, _ int) (*VectorSet, error) { return nil, ErrCgoNotEnabledBuild }
func cgoImportPG(_, _ string, _ bool) (*Graph, error)       { return nil, ErrCgoNotEnabledBuild }
func cgoImportPGWithOptions(_, _ string, _ PGEdgeOptions) (*Graph, error) {
	return nil, ErrCgoNotEnabledBuild
}
func cgoScanPG(_, _ string, _ PGEdgeOptions) (*Graph, error) { return nil, ErrCgoNotEnabledBuild }
func cgoLoadVectorsPG(_, _ string) (*VectorSet, error)       { return nil, ErrCgoNotEnabledBuild }
func cgoBuildJaccard(_ unsafe.Pointer, _ BuildOptions) (*Graph, error) {
	return nil, ErrCgoNotEnabledBuild
}
func cgoBuildMinHash(_ unsafe.Pointer, _ BuildOptions) (*Graph, error) {
	return nil, ErrCgoNotEnabledBuild
}
func cgoBuildCosineKNN(_ unsafe.Pointer, _ BuildOptions) (*Graph, error) {
	return nil, ErrCgoNotEnabledBuild
}
func cgoGraphPageRank(_ unsafe.Pointer, _ float32, _ uint32, _ float32, _ Engine) ([]float32, error) {
	return nil, ErrCgoNotEnabledBuild
}
func cgoGraphWCC(_ unsafe.Pointer, _ Engine) ([]uint32, error) { return nil, ErrCgoNotEnabledBuild }
func cgoGraphLeiden(_ unsafe.Pointer, _ float32, _ Engine) ([]uint32, float64, error) {
	return nil, 0, ErrCgoNotEnabledBuild
}
func cgoGraphSubgraph(_ unsafe.Pointer, _ []uint32, _ int) (*Graph, error) {
	return nil, ErrCgoNotEnabledBuild
}
func cgoVersion() (string, error) { return "", ErrCgoNotEnabledBuild }
