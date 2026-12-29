package tidegraph_test

import (
	"context"
	"fmt"
	"log"

	"github.com/xy200303/TideGraph/sdks/go/tidegraph"
)

// Importing an edge list and running PageRank and Leiden. Requires -tags tidegraph_cgo.
func ExampleImportCSVWithOptions() {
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
	if err != nil {
		log.Fatal(err)
	}
	labels, modularity, err := g.Leiden(ctx, 1.0, tidegraph.EngineAuto)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(len(scores), len(labels), modularity)
}

// Mounting an edge list that is larger than memory and reading a 2-hop neighbourhood.
// Requires -tags tidegraph_cgo.
func ExampleImportCSVWithOptions_lazy() {
	ctx := context.Background()

	huge, err := tidegraph.ImportCSVWithOptions(ctx, "edges.csv", tidegraph.CSVEdgeOptions{
		Mode:      "lazy",
		HasHeader: true,
		SrcCol:    "src",
		DstCol:    "dst",
		CacheDir:  "./edge_cache",
	})
	if err != nil {
		log.Fatal(err)
	}
	defer huge.Close()

	local, err := huge.Subgraph(ctx, []uint32{42, 1024}, 2)
	if err != nil {
		log.Fatal(err)
	}
	defer local.Close()
	fmt.Println(local.Nodes, local.Edges)
}

// Connecting to `tidegraphd --listen` over unified single-port gRPC + Apache Arrow Flight (`CGO_ENABLED=0`).
func ExampleDial() {
	client, err := tidegraph.Dial(tidegraph.ClientConfig{
		Addr:  "127.0.0.1:7687",
		Token: "my-cluster-token",
	})
	if err != nil {
		log.Fatal(err)
	}
	defer client.Close()

	status, err := client.PingService(context.Background())
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(status.Status, status.Engine)
}
