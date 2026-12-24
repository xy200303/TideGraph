// Pure-Go (`CGO_ENABLED=0`) Apache Arrow Flight example connecting to `tidegraphd --flight-listen`.
//
// Start the server first:
//
//	tidegraphd --flight-listen 127.0.0.1:8815
//
// Then run:
//
//	CGO_ENABLED=0 go run ./examples/arrow_flight -addr 127.0.0.1:8815
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"time"

	"github.com/xy200303/TideGraph/sdks/go/tidegraph"
)

func main() {
	addr := flag.String("addr", "127.0.0.1:8815", "tidegraphd --flight-listen host:port")
	token := flag.String("token", "", "optional bearer token")
	flag.Parse()

	client, err := tidegraph.DialFlight(tidegraph.FlightConfig{
		Addr:  *addr,
		Token: *token,
	})
	if err != nil {
		log.Fatalf("DialFlight: %v", err)
	}
	defer client.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	status, err := client.Ping(ctx)
	if err != nil {
		log.Fatalf("Flight Ping(%s): %v", *addr, err)
	}
	fmt.Printf("Connected to tidegraphd %s (engine=%s)\n", status.Version, status.Engine)

	info, err := client.PutEdges(ctx, "demo_kg", []tidegraph.Edge{
		{Src: 0, Dst: 1, Weight: 1.0},
		{Src: 1, Dst: 2, Weight: 1.0},
		{Src: 2, Dst: 0, Weight: 1.0},
		{Src: 2, Dst: 3, Weight: 0.5},
	}, true, false)
	if err != nil {
		log.Fatalf("PutEdges: %v", err)
	}
	fmt.Printf("Uploaded Arrow graph %q: %d nodes, %d edges\n", info.Name, info.NumNodes, info.NumEdges)

	// Encode a portable RoaringBitmap allowing only nodes {0, 1, 2} (excluding node 3).
	mask, err := tidegraph.EncodeRoaring([]uint32{0, 1, 2})
	if err != nil {
		log.Fatalf("EncodeRoaring: %v", err)
	}
	scores, err := client.PPR(ctx, "demo_kg", []uint32{0}, tidegraph.FlightPageRankOptions{
		Alpha:       0.85,
		TopK:        3,
		OnlyNonzero: true,
		RoaringMask: mask,
	})
	if err != nil {
		log.Fatalf("PPR: %v", err)
	}
	fmt.Printf("Masked Top-K PPR scores: %+v\n", scores)
}
