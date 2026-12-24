# TideGraph Go SDK

Go binding for [TideGraph](https://github.com/xy200303/TideGraph), a graph computing library written in Rust.

```sh
go get github.com/xy200303/TideGraph/sdks/go@latest
```

```go
import "github.com/xy200303/TideGraph/sdks/go" // package tidegraph
```

## Two build modes

| Mode | Build | What works |
| --- | --- | --- |
| Remote client | default, `CGO_ENABLED=0` is fine | `DialCluster`, `(*Cluster).PingPeers`, `(*Cluster).PingWorkersRPC`, `ConfigSnapshot`, `Close`. Local graph functions return `ErrCgoNotEnabledBuild`. |
| In-process | `-tags tidegraph_cgo` | Everything: import, scan, build, algorithms, through the native library `libtidegraph_ffi`. |

`Version()` reports the native library version in in-process builds; the remote-client build has no
native library, so it returns `ErrCgoNotEnabledBuild`. The module's own release version is the git
tag, not that string.

## Errors

Every failed native call returns a `*StatusError` carrying the C ABI status alongside the message:

```go
_, err := g.Degree(ctx, 10_000)
var statusErr *tidegraph.StatusError
if errors.As(err, &statusErr) && statusErr.Status == tidegraph.StatusInvalidArgument {
    // index out of range
}
```

Statuses: `StatusInvalidArgument`, `StatusIO`, `StatusBackendUnavailable`,
`StatusBackendUnsupported`, `StatusRuntime`, `StatusPanicCaught`. The native library keeps one
process-wide message string, so under heavy concurrency `Message` may describe another failing
call; `Status` always describes yours.

## In-process API (`-tags tidegraph_cgo`)

- Ingestion: `ImportCSV`, `ImportCSVWithOptions`, `ImportPG`, `ImportPGWithOptions`, `ImportEdges`, `ImportCSR`, `ImportGraphAr`,
  `ImportIPCMmap`, `ScanCSV`, `ScanPG`, `ScanGraphAR`, `ScanIPC`, `LoadFeaturesCSV`, `ScanFeaturesCSV`,
  `LoadFeaturesParquet`, `EncodeFeaturesCSR`, `LoadVectors`, `LoadVectorsPG`.
- Queries & incremental delta: `Degree`, `HasEdge`, `EdgeWeight`, `Neighbors`, `DegreeHistogram`, `IndPtr`, `Indices`,
  `Weights`, `Transpose`, `InducedSubgraph`, `FilterEdges`, `NodeNames`, `AddEdges`, `RemoveEdges`, `Compact`, `CompactToIPC`.
- Algorithms: `PageRank`, `PPR`, `HITS`, `DegreeCentrality`, `EigenvectorCentrality`,
  `KatzCentrality`, `BetweennessCentrality`, `ClosenessCentrality`, `HarmonicCentrality`, `BFS`,
  `SSSP`, `AStar`, `WCC`, `SCC`, `Toposort`, `MST`, `ArticulationPoints`, `Bridges`, `Leiden`,
  `Louvain`, `LPA`, `KCore`, `Triangles`, `ClusteringCoefficient`, `Subgraph`.
- Construction and export: `BuildJaccard`, `BuildMinHash`, `BuildCosineKNN`, `ExportCSV`,
  `ExportPG`, `ExportNodeScoresPG`, `ExportNodeLabelsPG`, `ExportGraphAr`, `ExportIPC`, `ExportHTML`.

`Graph`, `FeatureSet` and `VectorSet` install a finalizer, so a dropped handle still frees native
memory, but calling `Close` explicitly is still the right thing in long-running services.

## Using the native library

The C header is bundled in `include/`. The linker and the loader still need `libtidegraph_ffi`.

From a TideGraph checkout:

```sh
cargo build -p tg-ffi --release
export CGO_LDFLAGS="-L$PWD/target/release"
export LD_LIBRARY_PATH="$PWD/target/release"   # macOS: DYLD_LIBRARY_PATH, Windows: add to PATH
cd sdks/go && go test -tags tidegraph_cgo ./...
```

Or install the library once with the C++ SDK's CMake package (`sdks/cpp`), which copies it into a standard library directory. After that no environment variables are needed.

On Windows the Rust library is built with the MSVC toolchain, while cgo uses MinGW gcc. Build the library for `x86_64-pc-windows-gnu` (`cargo build -p tg-ffi --release --target x86_64-pc-windows-gnu`) so the linker can read it.

## Example

```go
ctx := context.Background()

g, err := tidegraph.ImportCSVWithOptions(ctx, "edges.csv", tidegraph.CSVEdgeOptions{
	HasHeader: true,
	SrcCol:    "from_id",
	DstCol:    "to_id",
	WeightCol: "score",
})
if err != nil {
	log.Fatal(err)
}
defer g.Close()

scores, err := g.PageRank(ctx, 0.85, 50, 1e-6, tidegraph.EngineAuto)
labels, modularity, err := g.Leiden(ctx, 1.0, tidegraph.EngineAuto)
```

More examples are in `example_test.go` and on [pkg.go.dev](https://pkg.go.dev/github.com/xy200303/TideGraph/sdks/go).

## Versions

This module lives in a subdirectory of the repository, so its tags carry a prefix:
`sdks/go/vX.Y.Z`. Until such a tag is pushed, `go get` resolves a pseudo-version from the default
branch. Release notes live in [CHANGELOG.md](../../CHANGELOG.md).

## Tests

```sh
go test -race ./...                       # remote client, no native library needed
go test -race -tags tidegraph_cgo ./...   # in-process, needs libtidegraph_ffi as above
```
