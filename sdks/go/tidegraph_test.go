package tidegraph

import (
	"context"
	"errors"
	"net"
	"sync"
	"testing"
)

func TestDialRingLifecycleAndConcurrentPing(t *testing.T) {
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

	ring, err := DialRing(RingConfig{
		Peers:     []string{"flight://" + ln.Addr().String()},
		LocalRank: 0,
	})
	if err != nil {
		t.Fatalf("DialRing failed: %v", err)
	}

	snap := ring.ConfigSnapshot()
	if snap.MaxNetBwBps != 150*1024*1024 {
		t.Fatalf("expected default MaxNetBwBps 150 MiB/s, got %d", snap.MaxNetBwBps)
	}

	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if pingErr := ring.PingPeers(context.Background(), 2000); pingErr != nil {
				t.Errorf("PingPeers failed: %v", pingErr)
			}
		}()
	}
	wg.Wait()

	if err := ring.Close(); err != nil {
		t.Fatalf("Close failed: %v", err)
	}
	if err := ring.PingPeers(context.Background(), 500); !errors.Is(err, ErrClosedHandle) {
		t.Fatalf("expected ErrClosedHandle after Close, got %v", err)
	}
}

func TestInvalidRingConfigRejected(t *testing.T) {
	if _, err := DialRing(RingConfig{Peers: []string{"spark://invalid"}, LocalRank: 0}); err == nil {
		t.Fatal("expected error for unsupported cluster scheme")
	}
	if _, err := DialRing(RingConfig{Peers: nil, LocalRank: 0}); err == nil {
		t.Fatal("expected error for empty peers")
	}
}

// Without the tidegraph_cgo tag there is no native library, so Version has nothing to report.
// The assertion lives in local_stub_test.go because it only holds in that build.
