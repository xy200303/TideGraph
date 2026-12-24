package tidegraph

import (
	"context"
	"errors"
	"net"
	"regexp"
	"sync"
	"testing"

	"github.com/apache/arrow-go/v18/arrow/flight"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/status"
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

type mockFlightWorker struct {
	flight.BaseFlightServer
	expectedBearer string
	engine         string
}

func (m *mockFlightWorker) DoAction(action *flight.Action, stream flight.FlightService_DoActionServer) error {
	md, ok := metadata.FromIncomingContext(stream.Context())
	if !ok {
		return status.Error(codes.Unauthenticated, "missing metadata")
	}
	vals := md.Get("authorization")
	if len(vals) == 0 || vals[0] != m.expectedBearer {
		return status.Error(codes.Unauthenticated, "invalid bearer token")
	}
	if action.GetType() != "ping" {
		return status.Error(codes.Unimplemented, "unsupported action")
	}
	return stream.Send(&flight.Result{
		Body: []byte(`{"status":"ok","version":"0.5.0","engine":"` + m.engine + `"}`),
	})
}

func TestPingWorkersRPCWithAuthToken(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("failed to bind TCP listener: %v", err)
	}
	defer ln.Close()

	gs := grpc.NewServer()
	flight.RegisterFlightServiceServer(gs, &mockFlightWorker{
		expectedBearer: "Bearer go-sec-9",
		engine:         "cpu",
	})
	defer gs.Stop()
	go func() { _ = gs.Serve(ln) }()

	cluster, err := DialCluster(ClusterConfig{
		Peers: []string{"flight://" + ln.Addr().String()},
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

	badCluster, err := DialCluster(ClusterConfig{
		Peers: []string{ln.Addr().String()},
		Token: "wrong-token",
	})
	if err != nil {
		t.Fatalf("DialCluster failed: %v", err)
	}
	defer badCluster.Close()
	if _, err := badCluster.PingWorkersRPC(context.Background(), 2000); err == nil {
		t.Fatal("expected unauthenticated error for wrong bearer token")
	}
}
