# TideGraph Go SDK

Go SDK for [TideGraph](https://github.com/xy200303/TideGraph), an all-scale graph computing and information mining engine written in Rust.

```sh
go get github.com/xy200303/TideGraph/sdks/go@latest
```

```go
import "github.com/xy200303/TideGraph/sdks/go/tidegraph"
```

## Layout

```text
sdks/go/
├── go.mod
├── tidegraph/                  # Public SDK package (`package tidegraph`)
│   ├── doc.go                  # Package overview, SDKVersion & native Version()
│   ├── client.go               # Engine routing, Roaring codecs & CSV/PG/GraphAr/URI/IPC ingestion
│   ├── graph.go                # Graph handle, queries, 26 operators, Context/Causal subgraphs & Delta
│   ├── flight.go               # Pure-Go (CGO_ENABLED=0) Apache Arrow Flight bulk stream client
│   ├── grpc_service.go         # Pure-Go (CGO_ENABLED=0) TideGraphService Protobuf gRPC space/RAG client
│   ├── meta.go                 # Embedded pure-Rust redb MVCC MetaStore wrapper
│   └── advanced.go             # FeatureSet, VectorSet, ImplicitGraph, Kernels & Arrow Flight Cluster
├── internal/
│   └── ffi/                    # Private C99 ABI cgo bindings, pure-Go stubs & tidegraph.h
└── examples/
    ├── quickstart/main.go      # In-process graph import, PageRank & Leiden
    ├── arrow_flight/main.go    # Pure-Go (CGO_ENABLED=0) Apache Arrow Flight upload & masked PPR
    └── remote_cluster/main.go  # Pure-Go (CGO_ENABLED=0) remote worker cluster ping
```

## Two build modes

| Mode | Build | What works |
| --- | --- | --- |
| Remote client | default, `CGO_ENABLED=0` is fine | Unified single-connection `Dial` / `DialFlight` (`*Client` / `*FlightClient`): strongly-typed `TideGraphService` gRPC (`Healthz`, `PingService`, `MountSpace`, `UnmountSpace`, `GetSpace`, `ListSpaces`, `HibernateSpace`, `InternSpaceNodes`, `ApplyDelta`, `SyncSpaceDelta`, `CompactSpace`, `QueryContextSubgraph`, `QueryCausalSubgraph`, `RunPGPipeline`) + Apache Arrow Flight (`PutEdges`, `PutArrowRecords`, `LoadGraph`, `MutateDelta`, `InternNodes`, `PageRank`, `PPR`, `BFS`, `Leiden`, `WCC`, `Subgraph`, `FilterNodes`), `EncodeRoaring`, `DecodeRoaring`, `DialCluster`, `(*Cluster).PingPeers`, `(*Cluster).PingWorkersRPC`, `SDKVersion`. Local embedded graph functions return `ErrCgoNotEnabledBuild`. |
| In-process | `-tags tidegraph_cgo` | Full 134-symbol C99 ABI: import (including `ImportGraphArURI` & `ImportTypedEdges`), scan, build, 26 algorithms, `ContextSubgraphJSON` & `CausalSubgraphJSON`, `*_roaring` masked operators, `OpenMetaStore` (`redb`), incremental `DeltaOverlay` and HTML/PostgreSQL export through `libtidegraph_ffi`. |

`tidegraph.SDKVersion` reports the Go SDK module version in all builds; `tidegraph.Version()` reports the linked native Rust library version in `-tags tidegraph_cgo` builds.

## Errors

Every failed native call returns a `*StatusError` carrying the C ABI status alongside the message:

```go
_, err := g.Degree(ctx, 10_000)
var statusErr *tidegraph.StatusError
if errors.As(err, &statusErr) && statusErr.Status == tidegraph.StatusInvalidArgument {
    // index out of range
}
```

Statuses: `StatusInvalidArgument`, `StatusIO`, `StatusBackendUnavailable`, `StatusBackendUnsupported`, `StatusRuntime`, `StatusPanicCaught`.

## In-process API (`-tags tidegraph_cgo`)

- Ingestion & PostgreSQL binary `COPY`: `ImportCSV`, `ImportCSVWithOptions`, `ImportPG`, `ImportPGWithOptions`, `ImportEdges`, `ImportTemporalEdges`, `ImportCSR`, `ImportArrowBatch`, `ImportGraphAr`, `ImportIPCMmap`, `ScanCSV`, `ScanPG`, `ScanPGWithOptions`, `ScanGraphAr`, `ScanIPC`, `LoadFeaturesCSV`, `ScanFeaturesCSV`, `LoadFeaturesParquet`, `EncodeFeaturesCSR`, `LoadVectors`, `LoadVectorsPG`, `HasPostgresBackend`.
- Queries & zero-base-copy incremental `DeltaOverlay`: `Degree`, `HasEdge`, `EdgeWeight`, `Neighbors`, `DegreeHistogram`, `IndPtr`, `Indices`, `Weights`, `Transpose`, `InducedSubgraph`, `FilterEdges`, `FilterTimeWindow`, `NodeNames`, `AddEdges`, `AddTemporalEdges`, `RemoveEdges`, `PendingDeltaEdges`, `Compact`, `CompactToIPC` (both top-level `tidegraph.CompactToIPC(ctx, g, path)` and `g.CompactToIPC(ctx, path)`).
- Algorithms: `PageRank`, `PPR`, `HITS`, `DegreeCentrality`, `EigenvectorCentrality`, `KatzCentrality`, `BetweennessCentrality`, `ClosenessCentrality`, `HarmonicCentrality`, `BFS`, `SSSP`, `AStar`, `WCC`, `SCC`, `Toposort`, `MST`, `ArticulationPoints`, `Bridges`, `Leiden`, `Louvain`, `LPA`, `KCore`, `Triangles`, `ClusteringCoefficient`, `Subgraph`.
- Construction, programmable kernels & export: `BuildJaccard`, `BuildMinHash`, `BuildCosineKNN`, `BuildCosineKNNF16`, `BuildPairwise`, `BuildFromKernelJSON`, `MapEdgesKernelJSON`, `PropagateJSON`, `NewImplicitGraph`, `ExportCSV`, `ExportPG`, `ExportNodeScoresPG`, `ExportNodeLabelsPG`, `ExportGraphAr`, `ExportIPC`, `ExportArrowCSR`, `ExportHTML`, `LayoutForceAtlas2` (every `Export*` is available both as a package-level function `tidegraph.Export*(ctx, g, ...)` and as a `(*Graph)` method).

`Graph`, `FeatureSet`, `VectorSet` and `ImplicitGraph` install a finalizer as a safety net, and `Close()` frees native memory immediately and idempotently.

## Using the native library

The C99 header is bundled inside `internal/ffi/include/tidegraph.h`. The linker and runtime loader still need `libtidegraph_ffi`.

From a TideGraph checkout:

```sh
cargo build -p tg-ffi --release
export CGO_LDFLAGS="-L$PWD/target/release"
export LD_LIBRARY_PATH="$PWD/target/release"   # macOS: DYLD_LIBRARY_PATH, Windows: add to PATH
cd sdks/go && go test -tags tidegraph_cgo ./...
```

Or install the library once with the C++ SDK's CMake package (`sdks/cpp`), which copies it into a standard library directory. On Windows cgo uses MinGW gcc, so build `tg-ffi` for `x86_64-pc-windows-gnu` (`cargo build -p tg-ffi --release --target x86_64-pc-windows-gnu`).

## Example

```go
package main

import (
	"context"
	"log"

	"github.com/xy200303/TideGraph/sdks/go/tidegraph"
)

func main() {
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

	_, _ = g.PageRank(ctx, 0.85, 50, 1e-6, tidegraph.EngineAuto)
	_, _, _ = g.Leiden(ctx, 1.0, tidegraph.EngineAuto)
}
```

Runnable examples live under `examples/quickstart` and `examples/remote_cluster`, with GoDoc examples in `tidegraph/example_test.go` and on [pkg.go.dev](https://pkg.go.dev/github.com/xy200303/TideGraph/sdks/go/tidegraph).

## Versions & Tests

This module lives in a subdirectory of the repository, so its tags carry a prefix (`sdks/go/vX.Y.Z`, managed centrally in `versions.toml`). Release notes live in [CHANGELOG.md](../../CHANGELOG.md).

```sh
go test -race ./...                       # remote client & package checks, no native library needed
go test -race -tags tidegraph_cgo ./...   # full in-process suite against libtidegraph_ffi
```
