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
│   ├── flight.go               # Pure-Go (CGO_ENABLED=0) Client & Apache Arrow Flight bulk stream methods
│   ├── grpc_service.go         # Pure-Go (CGO_ENABLED=0) TideGraphService Protobuf gRPC space/RAG methods
│   ├── meta.go                 # Embedded pure-Rust redb MVCC MetaStore wrapper
│   └── advanced.go             # FeatureSet, VectorSet, ImplicitGraph & Kernel builders
├── internal/
│   └── ffi/                    # Private C99 ABI cgo bindings, pure-Go stubs & tidegraph.h
└── examples/
    ├── quickstart/main.go      # In-process graph import, PageRank & Leiden (-tags tidegraph_cgo)
    └── remote_space/main.go    # Pure-Go (CGO_ENABLED=0) unified Dial, MountSpace, ContextSubgraph & Flight PPR
```

## Two build modes

| Mode | Build | What works |
| --- | --- | --- |
| Remote client | default, `CGO_ENABLED=0` is fine | Unified single-connection `Dial` (`*Client`): strongly-typed `TideGraphService` gRPC (`Healthz`, `PingService`, `MountSpace`, `UnmountSpace`, `GetSpace`, `ListSpaces`, `HibernateSpace`, `InternSpaceNodes`, `ResolveSpaceNodes`, `ApplyDelta`, `SyncSpaceDelta`, `CompactSpace`, `QueryContextSubgraph`, `QueryCausalSubgraph`, `RunPGPipeline`) + Apache Arrow Flight (`PutEdges`, `PutArrowRecords`, `PutArrowReader`, `QueryRecordReader`, `PageRank`, `PPR`, `BFS`, `SSSP`, `KCore`, `SCC`, `Betweenness`, `HITS`, `Propagate`, `Leiden`, `WCC`, `Subgraph`, `FilterNodes`), `EncodeRoaring`, `DecodeRoaring`, `SDKVersion`. Local embedded graph functions return `ErrCgoNotEnabledBuild`. |
| In-process | `-tags tidegraph_cgo` | C99 ABI bindings for import (including `ImportGraphArURI` & `ImportTypedEdges`), scan, build, 26 algorithms, `ContextSubgraphJSON` & `CausalSubgraphJSON`, `*_roaring` masked operators, `OpenMetaStore` (`redb`), incremental `DeltaOverlay` and HTML/PostgreSQL export through `libtidegraph_ffi`. |

`tidegraph.SDKVersion` reports the Go SDK module version in all builds; `tidegraph.Version()` reports the linked native Rust library version in `-tags tidegraph_cgo` builds.

## Errors

Native failures use `*StatusError` to carry the C ABI status and message. A cancelled local BFS or PageRank batch call returns the context error.

```go
_, err := g.Degree(ctx, 10_000)
var statusErr *tidegraph.StatusError
if errors.As(err, &statusErr) && statusErr.Status == tidegraph.StatusInvalidArgument {
    // index out of range
}
```

Statuses: `StatusInvalidArgument`, `StatusIO`, `StatusBackendUnavailable`, `StatusBackendUnsupported`, `StatusRuntime`, `StatusCancelled`, `StatusPanicCaught`.

## In-process API (`-tags tidegraph_cgo`)

- Ingestion & PostgreSQL binary `COPY`: `ImportCSV`, `ImportCSVWithOptions`, `ImportPG`, `ImportPGWithOptions`, `ImportEdges`, `ImportTemporalEdges`, `ImportCSR`, `ImportArrowBatch`, `ImportGraphAr`, `ImportIPC`, `PreflightCatalogJSON`, `PreflightCSV`, `PreflightPG`, `LoadFeaturesCSV`, `LoadFeaturesParquet`, `EncodeFeaturesCSR`, `LoadVectors`, `LoadVectorsPG`, `HasPostgresBackend`.
- Queries & zero-base-copy incremental `DeltaOverlay`: `Degree`, `HasEdge`, `EdgeWeight`, `Neighbors`, `DegreeHistogram`, `IndPtr`, `Indices`, `Weights`, `Transpose`, `InducedSubgraph`, `FilterEdges`, `FilterTimeWindow`, `NodeNames`, `AddEdges`, `AddTemporalEdges`, `RemoveEdges`, `PendingDeltaEdges`, `Compact`, `CompactToIPC` (both top-level `tidegraph.CompactToIPC(ctx, g, path)` and `g.CompactToIPC(ctx, path)`).
- Algorithms: `PageRank`, `ExplainPageRankBatches`, `PageRankBatches`, `PPR`, `HITS`, `DegreeCentrality`, `EigenvectorCentrality`, `KatzCentrality`, `BetweennessCentrality`, `ClosenessCentrality`, `HarmonicCentrality`, `BFS`, `ExplainBFSBatches`, `BFSBatches`, `SSSP`, `AStar`, `WCC`, `ExplainWCCBatches`, `WCCBatches`, `SCC`, `Toposort`, `MST`, `ArticulationPoints`, `Bridges`, `Leiden`, `Louvain`, `LPA`, `KCore`, `Triangles`, `ClusteringCoefficient`, `Subgraph`.
- Construction, programmable kernels & export: `BuildJaccard`, `BuildMinHash`, `BuildCosineKNN`, `BuildCosineKNNF16`, `BuildFromKernelJSON`, `MapEdgesKernelJSON`, `PropagateJSON`, `NewImplicitGraph`, `ExportCSV`, `ExportPG`, `ExportNodeScoresPG`, `ExportNodeLabelsPG`, `ExportGraphAr`, `ExportIPC`, `ExportArrowCSR`, `ExportHTML`, `LayoutForceAtlas2` (every `Export*` is available both as a package-level function `tidegraph.Export*(ctx, g, ...)` and as a `(*Graph)` method).

`Graph`, `FeatureSet`, `VectorSet` and `ImplicitGraph` install a finalizer as a safety net, and `Close()` frees native memory immediately and idempotently.

### Ordered local BFS batches

For a local graph `g` and a Go context `ctx`, the example counts reachable nodes without retaining a complete result array.

```go
host := uint64(512 << 20)
opts := tidegraph.BatchOptions{HostLimitBytes: &host}
plan, err := g.ExplainBFSBatches(ctx, 0, tidegraph.EngineCPU, opts)
if err != nil {
    return err
}
fmt.Println(plan.Storage, plan.PeakHostBytes)
var reached uint64
report, err := g.BFSBatches(ctx, 0, tidegraph.EngineCPU, opts,
    func(first int, distances []uint32) error {
        for _, d := range distances {
            if d != ^uint32(0) {
                reached++
            }
        }
        return nil
    })
if err != nil {
    return err
}
fmt.Println(reached, report.Work.ChunksRead, report.IO.Writes)
```

Limits are byte counts. The worker applies its watermark to the host limit. A nil cache limit permits adaptive reuse. A pointer to zero disables reuse. Set the scratch limit to zero to forbid spilling distance pages on a lazy graph.

The local CPU walk finishes before delivery starts. The callback borrows a read-only slice for nodes starting at `first`, with at most 1,024 entries. Copy values before retaining them. A callback error stops delivery. Cancelling the context stops the native walk at a checkpoint or stops delivery between batches. The Flight client has its own remote `BFS` operation.

### Weakly connected components

For a local CPU graph, `g.ExplainWCCBatches(ctx, tidegraph.EngineCPU, opts)` returns the selected kernel, its `BatchPlan.BackendGeneration` and the space needed for labels and read windows. Call `g.WCCBatches(ctx, tidegraph.EngineCPU, opts, visit)` with `visit func(first int, labels []uint32) error`. The slice is read-only and valid only inside the callback. Labels start at zero in order of the smallest node in each component. On success, `report.Work.Components` is the component count. A lazy graph can spill writable pages if the label column does not fit. The remote Flight `WCC` call returns a full result.

### Local PageRank batches

Use the same `BatchOptions` and context for PageRank. The local CPU kernel finishes all iterations before the first callback. The slice holds read-only final scores and expires when the callback returns.

```go
params := tidegraph.PageRankParams{Alpha: 0.85, MaxIters: 50, TolL1: 1e-6}
opts := tidegraph.BatchOptions{}
plan, err := g.ExplainPageRankBatches(ctx, params, tidegraph.EngineCPU, opts)
if err != nil {
    return err
}
fmt.Println(plan.Kernel, plan.Storage, plan.ScratchBytes)
var mass float64
report, err := g.PageRankBatches(ctx, params, tidegraph.EngineCPU, opts,
    func(first int, scores []float32) error {
        for _, value := range scores {
            mass += float64(value)
        }
        return nil
    })
if err != nil {
    return err
}
fmt.Println(mass, report.Work.Converged, report.Work.ResidualL1)
```

An iteration limit can yield a complete stream without convergence. Check `report.Work.Converged` before publishing the solution. The report separates final score paging in `IO` from temporary contributions in `Work.AccumulatorIO`. The remote Flight client has a separate `PageRank` operation.

## Using the native library

The C99 header is bundled inside `internal/ffi/include/tidegraph.h`. The linker and runtime loader still need `libtidegraph_ffi`.

On Linux and macOS, run the following from a TideGraph checkout.

```sh
cargo build --locked -p tg-ffi --release
export CGO_LDFLAGS="-L$PWD/target/release"
export LD_LIBRARY_PATH="$PWD/target/release"   # macOS: DYLD_LIBRARY_PATH
cd sdks/go && go test -tags tidegraph_cgo ./...
```

On Windows x64, the Go binding asks MinGW to link `tidegraph_ffi.dll` by name.
This allows the Rust MSVC build to keep the DLL and the static `.lib` in the same directory.
Run these commands in PowerShell from the repository root with MinGW GCC on your path.

```powershell
cargo build --locked -p tg-ffi
$lib = (Resolve-Path target/debug).Path
$env:CGO_ENABLED = "1"
$env:CGO_LDFLAGS = "`"-L$lib`""
$env:PATH = "$lib;$env:PATH"
Set-Location sdks/go
go test -race -tags tidegraph_cgo ./...
```

The C++ SDK's CMake package (`sdks/cpp`) can also install the library in a standard library directory.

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
		Mode: "auto", // 0.6 development SDK. Set "full" or "lazy" to require a loader.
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

For local embedding, `ImportArrowStream(ctx, stream, opts)` accepts a native Arrow C Stream pointer. Only call the release callback if it remains set after return. A schema-only stream may represent an empty graph with isolated nodes.

Use `client.PutArrowReader(ctx, name, opts, reader, expectedRows)` for a forward-only `array.RecordReader`. The caller owns the reader and releases it after return. Pass the input row count before undirected expansion. Include a zero-row batch for an empty graph. A failed producer or count mismatch cancels the request before transport EOF. `PutArrowRecords` accepts an existing record slice and computes its row count.

Pass `host:port` to `ClientConfig.Addr`. The client also accepts `http://`, `grpc://`, `tcp://` and `flight://` prefixes. It rejects embedded credentials, paths, queries, and `https://` or `grpcs://` endpoints before dialing. For a TLS proxy use a bare authority and supply transport credentials in `DialOpts`. The default connection uses plaintext. Provide the bearer token via `ClientConfig.Token`.

Runnable examples live under `examples/quickstart` and `examples/remote_cluster`, with GoDoc examples in `tidegraph/example_test.go` and on [pkg.go.dev](https://pkg.go.dev/github.com/xy200303/TideGraph/sdks/go/tidegraph).

## Local fixed-membership SBM

Build with `-tags tidegraph_cgo`. For a simple undirected graph with unit weights, supply a group ID in internal node order. For example, on a graph with six nodes and two known groups, run

```go
fit, err := graph.SBMFit(ctx, []uint32{0, 0, 0, 1, 1, 1}, 2, "analytic_mle", tidegraph.EngineCPU)
if err != nil {
    return err
}
between := fit.Pairs[1]
if between.HasProbability {
    fmt.Println(between.Probability)
}
```

Rows are ordered by right group ID and then left group ID. No observable dyads gives `HasProbability == false`. A valid probability of zero means the group pair has observable dyads and no edges. The native call borrows labels until it returns. Results are Go-owned. Context cancellation is checked before entering the native call. The [binding tests](tidegraph/graph_sbm_cgo_test.go) compare resident and lazy IPC inputs.

## Remote fixed-membership SBM

Use `Dial` with a business token that can read the graph space. This path supports `CGO_ENABLED=0`. With a six-node space and labels aligned to the server's internal IDs, run

```go
snapshot, err := client.SBMSnapshot(ctx, "hub_kg", 0)
if err != nil {
    return err
}
fit, err := client.SBMFit(ctx, snapshot, []uint32{0, 0, 0, 1, 1, 1}, 2, "analytic_mle", "cpu")
if err != nil {
    return err
}
fmt.Println(fit.GroupSizes, fit.ExecutionJSON)
```

The client streams at most 65,536 labels per page and returns a Go-owned result with every group pair. Recheck the label order when a snapshot becomes stale. To process records incrementally, call `client.SBMFitBatches` with the same arguments and an additional `func(arrow.Record) error`. The summary has `Pairs == nil`. A record is borrowed during the callback. To keep one, call `Retain` and later `Release`. A visitor error cancels the exchange. Commit external output only after the method succeeds. The [Flight tests](tidegraph/flight_sbm_test.go) cover stale input, authorization and multi-page output.

## Remote ERGM

`Client.ERGMFit` and `Client.ERGMGof` use the version 1 statistics contract over Flight. Build the portable selection with `EncodeRoaring`. Passing `nil` selects the whole graph. A non-nil empty slice is invalid. Supply covariates in original node ID order even when selecting a subset.

```go
mask, err := tidegraph.EncodeRoaring([]uint32{0, 1, 3})
if err != nil {
    return err
}
fit, err := client.ERGMFit(ctx, "network", tidegraph.ERGMFitOptions{
    Terms: []any{
        "edges",
        map[string]any{"term": "nodeoutcov", "values": []float64{1, 2, 40, 8}},
    },
    Method: "mple", L2Penalty: 0.1,
}, mask, "cpu")
if err != nil {
    return err
}
fmt.Println(fit.Observation.AppliedSeq, fit.NumNodes, fit.Covariance)
```

For this four-node graph the server selects values 1, 2 and 8. With `p` estimates, `Covariance[i*p+j]` gives the entry for terms i and j. Flight replies include the original population size and snapshot sequence in `Observation`. Check that the snapshot and input columns still match before interpreting a later GOF request. The local API leaves `Observation` nil. Older servers and tickets without the versioned specification must be upgraded together.

## Versions & Tests

This module lives in a subdirectory of the repository, so its tags carry a prefix (`sdks/go/vX.Y.Z`, managed centrally in `versions.toml`). Release notes live in [CHANGELOG.md](../../CHANGELOG.md).

```sh
go test -race ./...                       # remote client & package checks, no native library needed
go test -race -tags tidegraph_cgo ./...   # full in-process suite against libtidegraph_ffi
```
