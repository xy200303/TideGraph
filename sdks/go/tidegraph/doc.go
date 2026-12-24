// Package tidegraph is the Go SDK for TideGraph, an all-scale graph computing and information
// mining engine written in Rust.
//
// Import path:
//
//	import "github.com/xy200303/TideGraph/sdks/go/tidegraph"
//
// The package builds in two modes:
//
//   - Remote client mode (default, CGO_ENABLED=0 compatible): [DialFlight] connects to
//     `tidegraphd --flight-listen <host:port>` over the official Apache Arrow Flight gRPC
//     protocol (`DoPut` Arrow `RecordBatch` edge streaming, `DoGet` Arrow analytics &
//     `RoaringBitmap`-masked subgraph/PPR queries, and `DoAction` graph/delta lifecycle);
//     [EncodeRoaring] and [DecodeRoaring] also work in pure Go via portable 32-bit RoaringBitmap
//     serialization. [DialCluster] connects to distributed `tidegraphd` peer workers.
//     Local embedded functions such as [ImportCSV] return [ErrCgoNotEnabledBuild].
//
//   - In-process mode (-tags tidegraph_cgo): links directly against libtidegraph_ffi through the
//     127-symbol C99 ABI bundled under internal/ffi/include/tidegraph.h:
//
//     cargo build -p tg-ffi --release
//     export CGO_LDFLAGS="-L$PWD/target/release"
//     export LD_LIBRARY_PATH="$PWD/target/release"  # DYLD_LIBRARY_PATH on macOS, PATH on Windows
//     go test -tags tidegraph_cgo ./...
//
// [Graph], [FeatureSet], [VectorSet], [ImplicitGraph], [MetaStore] and [FlightClient] own native
// or network resources. Call Close when done; Close is idempotent and methods on a closed handle
// return [ErrClosedHandle].
package tidegraph

import "github.com/xy200303/TideGraph/sdks/go/internal/ffi"

// SDKVersion is the Go SDK module version synced from versions.toml ([sdks].go).
// Unlike [Version], SDKVersion is available in both remote-client (CGO_ENABLED=0) and cgo builds.
const SDKVersion = "0.4.7"

// Version reports the version of the native TideGraph library this process is linked against.
// In remote-client builds without -tags tidegraph_cgo, Version returns [ErrCgoNotEnabledBuild].
func Version() (string, error) {
	return ffi.Version()
}
