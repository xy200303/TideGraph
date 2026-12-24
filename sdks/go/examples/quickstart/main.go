package main

import (
	"context"
	"fmt"
	"log"

	"github.com/xy200303/TideGraph/sdks/go/tidegraph"
)

func main() {
	ctx := context.Background()
	edges := []tidegraph.Edge{
		{Src: 0, Dst: 1, Weight: 1.0},
		{Src: 1, Dst: 2, Weight: 1.0},
		{Src: 0, Dst: 2, Weight: 1.0},
		{Src: 2, Dst: 3, Weight: 1.0},
		{Src: 3, Dst: 4, Weight: 1.0},
		{Src: 4, Dst: 5, Weight: 1.0},
		{Src: 3, Dst: 5, Weight: 1.0},
	}

	g, err := tidegraph.ImportEdges(ctx, edges, false, 6)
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
	fmt.Printf("nodes=%d edges=%d modularity=%.4f pr[2]=%.4f communities=%v\n",
		g.Nodes, g.Edges, modularity, scores[2], labels)
}
