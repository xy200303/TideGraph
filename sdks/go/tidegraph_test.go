package tidegraph

import (
	"context"
	"errors"
	"net"
	"sync"
	"testing"
)

func TestDialClusterLifecycleAndConcurrentPing(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("failed to bind ephemeral TCP listener: %v", err)
	}
	defer ln.Close()

	go func() {
		for {
			conn, acceptErr := ln.Accept()
			if acceptErr != nil {
				return
			}
			_ = conn.Close()
		}
	}()

	cluster, err := DialCluster(ClusterConfig{
		Peers: []string{"tcp://" + ln.Addr().String(), ln.Addr().String()},
	})
	if err != nil {
		t.Fatalf("DialCluster failed: %v", err)
	}

	snap := cluster.ConfigSnapshot()
	if snap.Name != "distributed" {
		t.Fatalf("expected default cluster Name 'distributed', got %q", snap.Name)
	}

	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if pingErr := cluster.PingPeers(context.Background(), 2000); pingErr != nil {
				t.Errorf("PingPeers failed: %v", pingErr)
			}
		}()
	}
	wg.Wait()

	if err := cluster.Close(); err != nil {
		t.Fatalf("Close failed: %v", err)
	}
	if err := cluster.PingPeers(context.Background(), 500); !errors.Is(err, ErrClosedHandle) {
		t.Fatalf("expected ErrClosedHandle after Close, got %v", err)
	}
}

func TestInvalidClusterConfigRejected(t *testing.T) {
	if _, err := DialCluster(ClusterConfig{Peers: []string{"spark://invalid"}}); err == nil {
		t.Fatal("expected error for unsupported cluster scheme")
	}
	if _, err := DialCluster(ClusterConfig{Peers: nil}); err == nil {
		t.Fatal("expected error for empty peers")
	}
}
