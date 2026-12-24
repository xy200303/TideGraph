package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"strings"
	"time"

	"github.com/xy200303/TideGraph/sdks/go/tidegraph"
)

func main() {
	peers := []string{"127.0.0.1:7687"}
	if env := strings.TrimSpace(os.Getenv("TIDEGRAPH_PEERS")); env != "" {
		peers = strings.Split(env, ",")
	}

	cluster, err := tidegraph.DialCluster(tidegraph.ClusterConfig{
		Peers: peers,
		Name:  "distributed",
		Token: os.Getenv("TIDEGRAPH_TOKEN"),
	})
	if err != nil {
		log.Fatal(err)
	}
	defer cluster.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()

	engines, err := cluster.PingWorkersRPC(ctx, 2000)
	if err != nil {
		log.Fatalf("cluster ping failed: %v", err)
	}
	fmt.Printf("Go SDK v%s connected to %d worker(s): %v\n", tidegraph.SDKVersion, len(engines), engines)
}
