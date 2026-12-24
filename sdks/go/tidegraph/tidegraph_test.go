package tidegraph

import (
	"context"
	"errors"
	"net"
	"regexp"
	"sync"
	"testing"
)

func TestSDKVersionFormat(t *testing.T) {
	if !regexp.MustCompile(`^[0-9]+\.[0-9]+\.[0-9]+$`).MatchString(SDKVersion) {
		t.Fatalf("SDKVersion = %q, want X.Y.Z", SDKVersion)
	}
}

func TestStatusStringer(t *testing.T) {
	if StatusBackendUnavailable.String() != "backend_unavailable" {
		t.Fatalf("unexpected status name %q", StatusBackendUnavailable.String())
	}
	if Status(42).String() != "status(42)" {
		t.Fatalf("unexpected fallback name %q", Status(42).String())
	}
}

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

func TestPingWorkersRPCWithAuthToken(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("failed to bind TCP listener: %v", err)
	}
	defer ln.Close()

	go func() {
		conn, acceptErr := ln.Accept()
		if acceptErr != nil {
			return
		}
		defer conn.Close()

		var hdr [24]byte
		if _, rErr := conn.Read(hdr[:]); rErr != nil {
			return
		}
		tok := make([]byte, hdr[16])
		if _, rErr := conn.Read(tok); rErr != nil {
			return
		}
		var okHdr [24]byte
		copy(okHdr[0:4], "TGD1")
		okHdr[4] = 200
		okHdr[16] = 2
		_, _ = conn.Write(okHdr[:])
		_, _ = conn.Write([]byte("ok"))

		if _, rErr := conn.Read(hdr[:]); rErr != nil {
			return
		}
		okHdr[16] = 3
		_, _ = conn.Write(okHdr[:])
		_, _ = conn.Write([]byte("cpu"))
	}()

	cluster, err := DialCluster(ClusterConfig{
		Peers: []string{ln.Addr().String()},
		Token: "go-sec-9",
	})
	if err != nil {
		t.Fatalf("DialCluster failed: %v", err)
	}
	defer cluster.Close()

	engines, err := cluster.PingWorkersRPC(context.Background(), 2000)
	if err != nil {
		t.Fatalf("PingWorkersRPC failed: %v", err)
	}
	if len(engines) != 1 || engines[0] != "cpu" {
		t.Fatalf("expected ['cpu'], got %v", engines)
	}
}
