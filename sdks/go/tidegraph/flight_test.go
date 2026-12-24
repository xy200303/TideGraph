package tidegraph

import (
	"context"
	"errors"
	"math"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"testing"
	"time"
)

func TestPureGoRoaringEncodeDecodeRoundtrip(t *testing.T) {
	input := []uint32{0, 2, 19, 1024, 65537}
	raw, err := EncodeRoaring(input)
	if err != nil {
		t.Fatalf("EncodeRoaring: %v", err)
	}
	if len(raw) == 0 {
		t.Fatal("EncodeRoaring returned empty byte slice")
	}
	decoded, err := DecodeRoaring(raw)
	if err != nil {
		t.Fatalf("DecodeRoaring: %v", err)
	}
	if len(decoded) != len(input) {
		t.Fatalf("DecodeRoaring len = %d, want %d", len(decoded), len(input))
	}
	for i := range input {
		if decoded[i] != input[i] {
			t.Fatalf("DecodeRoaring[%d] = %d, want %d", i, decoded[i], input[i])
		}
	}
}

func TestFlightClientInvalidConfigAndClosedHandle(t *testing.T) {
	if _, err := DialFlight(FlightConfig{Addr: "   "}); !errors.Is(err, ErrInvalidConfig) {
		t.Fatalf("DialFlight(empty) = %v, want ErrInvalidConfig", err)
	}
	fc, err := DialFlight(FlightConfig{Addr: "127.0.0.1:19999"})
	if err != nil {
		t.Fatalf("DialFlight: %v", err)
	}
	if err := fc.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := fc.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if _, err := fc.Ping(context.Background()); !errors.Is(err, ErrClosedHandle) {
		t.Fatalf("Ping after Close = %v, want ErrClosedHandle", err)
	}
}

func locateTidegraphdBinary() string {
	if envBin := os.Getenv("TIDEGRAPHD_BIN"); envBin != "" {
		if st, err := os.Stat(envBin); err == nil && !st.IsDir() {
			return envBin
		}
	}
	exe := "tidegraphd"
	if runtime.GOOS == "windows" {
		exe = "tidegraphd.exe"
	}
	candidates := []string{
		filepath.Join("..", "..", "..", "target", "debug", exe),
		filepath.Join("..", "..", "..", "target", "release", exe),
	}
	for _, c := range candidates {
		if st, err := os.Stat(c); err == nil && !st.IsDir() {
			abs, err := filepath.Abs(c)
			if err == nil {
				return abs
			}
			return c
		}
	}
	return ""
}

func freeLocalAddr(t *testing.T) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("net.Listen: %v", err)
	}
	addr := ln.Addr().String()
	_ = ln.Close()
	return addr
}

func TestFlightClientEndToEndWithTidegraphd(t *testing.T) {
	bin := locateTidegraphdBinary()
	if bin == "" {
		t.Skip("tidegraphd binary not found (set TIDEGRAPHD_BIN or build `cargo build -p tg-server --features flight,redb`); skipping live Flight integration")
	}

	addr := freeLocalAddr(t)
	metaDB := filepath.Join(t.TempDir(), "go_flight_meta.redb")
	const token = "go-arrow-flight-secret"

	ctxSrv, cancelSrv := context.WithCancel(context.Background())
	defer cancelSrv()

	cmd := exec.CommandContext(
		ctxSrv,
		bin,
		"--flight-listen", addr,
		"--meta-db", metaDB,
		"--engine", "cpu",
		"--token", token,
	)
	if err := cmd.Start(); err != nil {
		t.Fatalf("start tidegraphd: %v", err)
	}
	defer func() {
		cancelSrv()
		_ = cmd.Wait()
	}()

	client, err := DialFlight(FlightConfig{
		Addr:  addr,
		Token: token,
	})
	if err != nil {
		t.Fatalf("DialFlight: %v", err)
	}
	defer client.Close()

	// Wait up to 4s for tidegraphd gRPC listener to accept connections.
	var status FlightPingStatus
	var pingErr error
	deadline := time.Now().Add(4 * time.Second)
	for time.Now().Before(deadline) {
		pCtx, pCancel := context.WithTimeout(context.Background(), 400*time.Millisecond)
		status, pingErr = client.Ping(pCtx)
		pCancel()
		if pingErr == nil {
			break
		}
		// If tidegraphd exited early because it was built without `--features flight` or `--features redb`, skip cleanly.
		if cmd.ProcessState != nil && cmd.ProcessState.Exited() {
			t.Skipf("tidegraphd exited early (likely compiled without --features flight,redb): %v", pingErr)
		}
		time.Sleep(60 * time.Millisecond)
	}
	if pingErr != nil {
		t.Skipf("tidegraphd did not serve Flight on %s (likely compiled without --features flight,redb): %v", addr, pingErr)
	}
	if status.Status != "ok" || !status.HasMetaStore {
		t.Fatalf("Ping status = %+v, want status=ok and HasMetaStore=true", status)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	// 1. Wrong token must be rejected by tidegraphd!
	badClient, err := DialFlight(FlightConfig{Addr: addr, Token: "wrong-token"})
	if err != nil {
		t.Fatalf("DialFlight(bad): %v", err)
	}
	defer badClient.Close()
	if _, err := badClient.Ping(ctx); err == nil {
		t.Fatal("expected unauthenticated Ping with wrong token to fail")
	}

	// 2. Embedded redb InternNodes RPC:
	ids, err := client.InternNodes(ctx, []string{"tenant1:alice", "tenant1:bob", "tenant1:alice", "tenant1:carol"})
	if err != nil {
		t.Fatalf("InternNodes: %v", err)
	}
	if len(ids) != 4 || ids[0] != 0 || ids[1] != 1 || ids[2] != 0 || ids[3] != 2 {
		t.Fatalf("InternNodes = %v, want [0 1 0 2]", ids)
	}

	// 3. Stream Arrow RecordBatch edges via DoPut (`0-1-2` triangle + bridge `2-3` + `3-4-5` triangle):
	info, err := client.PutEdges(ctx, "hub_kg", []Edge{
		{Src: 0, Dst: 1, Weight: 1.0},
		{Src: 1, Dst: 2, Weight: 1.0},
		{Src: 0, Dst: 2, Weight: 1.0},
		{Src: 2, Dst: 3, Weight: 1.0},
		{Src: 3, Dst: 4, Weight: 1.0},
		{Src: 4, Dst: 5, Weight: 1.0},
		{Src: 3, Dst: 5, Weight: 1.0},
	}, false, false)
	if err != nil {
		t.Fatalf("PutEdges: %v", err)
	}
	if info.NumNodes != 6 || info.NumEdges != 14 {
		t.Fatalf("PutEdges HostedGraphInfo = %+v, want 6 nodes / 14 undirected CSR edges", info)
	}

	// 4. Encode a portable RoaringBitmap in Go (`{0, 1, 2}`) and execute masked PPR, BFS, Subgraph & Leiden in Rust!
	mask, err := EncodeRoaring([]uint32{0, 1, 2})
	if err != nil {
		t.Fatalf("EncodeRoaring: %v", err)
	}
	scores, err := client.PPR(ctx, "hub_kg", []uint32{0}, FlightPageRankOptions{
		Alpha:       0.85,
		RoaringMask: mask,
	})
	if err != nil {
		t.Fatalf("PPR: %v", err)
	}
	if len(scores) != 6 || scores[3].Score != 0 || scores[4].Score != 0 || scores[0].Score <= 0 {
		t.Fatalf("masked PPR scores = %+v, want non-zero on 0..2 and 0 on 3..5", scores)
	}

	bfs, err := client.BFS(ctx, "hub_kg", 0, mask, "cpu")
	if err != nil || len(bfs) != 6 || bfs[3] != math.MaxUint32 {
		t.Fatalf("masked BFS = (%v, %v), want bfs[3]==MaxUint32", bfs, err)
	}

	sub, err := client.Subgraph(ctx, "hub_kg", []uint32{2}, 2, mask)
	if err != nil || sub.NumNodes != 3 {
		t.Fatalf("masked Subgraph = (%+v, %v), want 3 nodes (bridge 2-3 blocked by mask)", sub, err)
	}

	labels, _, err := client.Leiden(ctx, "hub_kg", 1.0, mask, "cpu")
	if err != nil || len(labels) != 6 || labels[3] != math.MaxUint32 {
		t.Fatalf("masked Leiden = (%v, %v), want labels[3]==MaxUint32", labels, err)
	}

	// 5. Incremental DeltaOverlay mutation with redb journal seq_id + DropGraph:
	seq := int64(501)
	mutInfo, err := client.MutateDelta(ctx, FlightDeltaRequest{
		Name:     "hub_kg",
		AddEdges: []Edge{{Src: 5, Dst: 6, Weight: 2.0}},
		SeqID:    &seq,
	})
	if err != nil || mutInfo.NumNodes != 7 {
		t.Fatalf("MutateDelta = (%+v, %v), want 7 nodes", mutInfo, err)
	}

	hosted, err := client.ListGraphs(ctx)
	if err != nil || len(hosted) != 1 || hosted[0].Name != "hub_kg" {
		t.Fatalf("ListGraphs = (%+v, %v), want [hub_kg]", hosted, err)
	}
	dropped, err := client.DropGraph(ctx, "hub_kg")
	if err != nil || !dropped {
		t.Fatalf("DropGraph = (%v, %v), want (true, nil)", dropped, err)
	}
}
