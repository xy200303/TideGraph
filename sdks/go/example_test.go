package tidegraph_test

import (
	"context"
	"fmt"
	"log"

	tidegraph "github.com/xy200303/TideGraph/sdks/go"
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
func ExampleScanCSV() {
	ctx := context.Background()

	huge, err := tidegraph.ScanCSV(ctx, "edges.csv", tidegraph.CSVEdgeOptions{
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

// Connecting to a ring of tidegraphd workers. Works without cgo.
func ExampleDialRing() {
	ring, err := tidegraph.DialRing(tidegraph.RingConfig{
		Peers:       []string{"flight://10.0.0.1:50051", "flight://10.0.0.2:50051"},
		LocalRank:   0,
		MaxNetBwBps: 150 * 1024 * 1024,
	})
	if err != nil {
		log.Fatal(err)
	}
	defer ring.Close()

	if err := ring.PingPeers(context.Background(), 2000); err != nil {
		log.Fatal(err)
	}
}
