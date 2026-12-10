//go:build !tidegraph_cgo

package tidegraph

func openLocalEngine(_ Config) (localEngineHandle, error) {
	return nil, ErrCgoNotEnabledBuild
}
