package tidegraph

import (
	"context"
	"errors"
	"net"
	"sync"
	"testing"
)

func TestRemoteContextLifecycleAndConcurrentPing(t *testing.T) {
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

	tg, err := NewContext(Config{
		Cluster:     "flight://" + ln.Addr().String(),
		Device:      DeviceAuto,
		MaxNetBwBps: 100 * 1024 * 1024,
	})
	if err != nil {
		t.Fatalf("NewContext failed: %v", err)
	}

	snap := tg.ConfigSnapshot()
	if snap.TileNodes != 250_000 {
		t.Fatalf("expected default TileNodes 250000, got %d", snap.TileNodes)
	}

	// Verify race-free concurrent calls under `go test -race`.
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if pingErr := tg.PingRemote(context.Background(), 2000); pingErr != nil {
				t.Errorf("PingRemote failed: %v", pingErr)
			}
		}()
	}
	wg.Wait()

	if err := tg.Close(); err != nil {
		t.Fatalf("Close failed: %v", err)
	}
	if err := tg.PingRemote(context.Background(), 500); !errors.Is(err, ErrClosedContext) {
		t.Fatalf("expected ErrClosedContext after Close, got %v", err)
	}
}

func TestInvalidClusterURLRejected(t *testing.T) {
	if _, err := NewContext(Config{Cluster: "spark://invalid"}); err == nil {
		t.Fatal("expected error for unsupported cluster scheme")
	}
}
