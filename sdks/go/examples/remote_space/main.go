// Pure-Go (`CGO_ENABLED=0` compatible) unified `tidegraph.Dial` example demonstrating:
// 1. Multi-tenant space lifecycle (`MountSpace`, `ApplyDelta`, Read-Your-Writes `MinRequiredSeq`),
// 2. GraphRAG `QueryContextSubgraph` and monotonic temporal `QueryCausalSubgraph`,
// 3. Portable 32-bit `EncodeRoaring` masked `PPR` over Apache Arrow Flight + `ResolveSpaceNodes`.
package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"time"

	"github.com/xy200303/TideGraph/sdks/go/tidegraph"
)

func main() {
	addr := os.Getenv("TIDEGRAPH_ADDR")
	if addr == "" {
		addr = "127.0.0.1:7687"
	}
	client, err := tidegraph.Dial(tidegraph.ClientConfig{
		Addr:  addr,
		Token: os.Getenv("TIDEGRAPH_TOKEN"),
	})
	if err != nil {
		log.Fatalf("Dial: %v", err)
	}
	defer client.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	ping, err := client.PingService(ctx)
	if err != nil {
		log.Fatalf("PingService (%s): %v", addr, err)
	}
	fmt.Printf("tidegraphd %s (engine=%s, redb=%v)\n", ping.Version, ping.Engine, ping.HasRedb)

	const spaceID = "demo:cmdb"
	mounted, err := client.MountSpace(ctx, tidegraph.MountSpaceRequest{
		SpaceID:    spaceID,
		Format:     "edges",
		Directed:   true,
		AppliedSeq: 1,
		InlineEdges: []tidegraph.DeltaEdge{
			{SrcKey: "svc:gateway", DstKey: "svc:payment", Weight: 2.0, HasTimestamp: true, TimestampMs: 1000},
			{SrcKey: "svc:payment", DstKey: "db:ledger", Weight: 3.0, HasTimestamp: true, TimestampMs: 2000},
		},
	})
	if err != nil {
		log.Fatalf("MountSpace: %v", err)
	}
	fmt.Printf("Mounted %s: nodes=%d edges=%d seq=%d\n", mounted.SpaceID, mounted.NumNodes, mounted.NumEdges, mounted.AppliedSeq)

	sub, err := client.QueryContextSubgraph(ctx, tidegraph.ContextSubgraphRequest{
		SpaceID:        spaceID,
		MinRequiredSeq: 1,
		Anchors:        []tidegraph.ContextAnchor{{ExternalID: "svc:gateway", Score: 1.0}},
		MaxNodes:       16,
		MaxEdges:       32,
	})
	if err != nil {
		log.Fatalf("QueryContextSubgraph: %v", err)
	}
	fmt.Printf("ContextSubgraph returned %d nodes and %d edges (seq=%d)\n", len(sub.Nodes), len(sub.Edges), sub.AppliedSeq)

	mask, err := tidegraph.EncodeRoaring([]uint32{0, 1})
	if err != nil {
		log.Fatalf("EncodeRoaring: %v", err)
	}
	scores, err := client.PPR(ctx, spaceID, []uint32{0}, tidegraph.FlightPageRankOptions{
		Alpha:          0.85,
		TopK:           5,
		OnlyNonzero:    true,
		RoaringMask:    mask,
		MinRequiredSeq: 1,
	})
	if err != nil {
		log.Fatalf("PPR: %v", err)
	}
	ids := make([]uint32, 0, len(scores))
	for _, sc := range scores {
		ids = append(ids, sc.NodeID)
	}
	keys, err := client.ResolveSpaceNodes(ctx, spaceID, ids)
	if err != nil {
		log.Fatalf("ResolveSpaceNodes: %v", err)
	}
	for i, sc := range scores {
		fmt.Printf("  #%d %s (id=%d): %.6f\n", i+1, keys[i], sc.NodeID, sc.Score)
	}
}
