// Package tidegraph is the Go binding for TideGraph, a graph computing library written in Rust.
//
// The package builds in two modes.
//
// Without build tags (the default, CGO_ENABLED=0 works) only the remote cluster client is
// available: [DialCluster] connects to single-process tidegraphd workers over raw TCP. Local graph
// functions such as [ImportCSV] return [ErrCgoNotEnabledBuild].
//
// With -tags tidegraph_cgo the package calls the native library libtidegraph_ffi in-process
// through the C ABI. The C header is bundled with this module; the library itself must be
// available to the linker and the loader:
//
//	cargo build -p tg-ffi --release            # in a TideGraph checkout
//	export CGO_LDFLAGS="-L$PWD/target/release"
//	export LD_LIBRARY_PATH="$PWD/target/release"  # DYLD_LIBRARY_PATH on macOS, PATH on Windows
//	go test -tags tidegraph_cgo ./...
//
// Installing the library with the C++ SDK's CMake install step (sdks/cpp) puts it in a standard
// library directory, after which no extra flags are needed.
//
// Graph, FeatureSet and VectorSet own native memory. Call Close when done; Close is idempotent
// and methods on a closed handle return [ErrClosedHandle]. Every method takes a context and
// checks it before starting native work.
//
// Backends are chosen per call with an [Engine] value or process-wide with [SetEngine].
// Requesting [EngineGPU] when the library was built without GPU support, or for an operator
// without a GPU kernel, returns an error instead of running on the CPU.
package tidegraph
