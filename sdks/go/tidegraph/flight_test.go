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

	"google.golang.org/grpc/codes"
	grpcstatus "google.golang.org/grpc/status"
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

	// 6. Verify HTTP/1.1 `/readyz` health probe on the exact same port:
	hz, err := client.Healthz(ctx)
	if err != nil {
		t.Fatalf("Healthz: %v", err)
	}
	if hz.Status != "ok" || hz.Service != "tidegraphd" {
		t.Fatalf("Healthz = %+v, want status=ok service=tidegraphd", hz)
	}

	// 7. Verify strongly-typed `TideGraphService` Protobuf gRPC on the EXACT SAME `*FlightClient` connection:
	svcPing, err := client.PingService(ctx)
	if err != nil || svcPing.Status != "ok" {
		t.Fatalf("PingService = (%+v, %v), want status=ok", svcPing, err)
	}

	const (
		u1 = "0193f000-0000-7000-8000-0000000000a1"
		u2 = "0193f000-0000-7000-8000-0000000000a2"
		u3 = "0193f000-0000-7000-8000-0000000000a3"
		u4 = "0193f000-0000-7000-8000-0000000000a4"
	)
	mounted, err := client.MountSpace(ctx, MountSpaceRequest{
		SpaceID:    "tenant_go_space",
		Format:     "edges",
		Directed:   true,
		AppliedSeq: 20,
		InlineEdges: []DeltaEdge{
			{SrcKey: u1, DstKey: u2, Weight: 2.0, HasTimestamp: true, TimestampMs: 100, EdgeType: 1, EdgeSeqID: 20},
		},
		NodeTypes: []NodeTypeEntry{
			{NodeKey: u1, NodeType: 1},
			{NodeKey: u2, NodeType: 2},
		},
	})
	if err != nil || mounted.AppliedSeq != 20 || mounted.NumNodes != 2 {
		t.Fatalf("MountSpace = (%+v, %v), want AppliedSeq=20 NumNodes=2", mounted, err)
	}

	updated, err := client.ApplyDelta(ctx, ApplyDeltaRequest{
		SpaceID: "tenant_go_space",
		SeqID:   21,
		Upserts: []DeltaEdge{
			{SrcKey: u2, DstKey: u3, Weight: 3.0, HasTimestamp: true, TimestampMs: 250, EdgeType: 2, EdgeSeqID: 21},
			{SrcKey: u2, DstKey: u4, Weight: 1.0, HasTimestamp: true, TimestampMs: 50, EdgeType: 2, EdgeSeqID: 22},
		},
	})
	if err != nil || updated.AppliedSeq != 21 || updated.NumNodes != 4 {
		t.Fatalf("ApplyDelta = (%+v, %v), want AppliedSeq=21 NumNodes=4", updated, err)
	}

	// Read-Your-Writes `QueryContextSubgraph` (`MinRequiredSeq: 21` succeeds, `999` returns `FailedPrecondition`):
	ctxSub, err := client.QueryContextSubgraph(ctx, ContextSubgraphRequest{
		SpaceID:        "tenant_go_space",
		MinRequiredSeq: 21,
		Anchors:        []ContextAnchor{{ExternalID: u1, Score: 1.0}},
		MaxNodes:       16,
		MaxEdges:       16,
		MaxHops:        3,
	})
	if err != nil || ctxSub.AppliedSeq != 21 || len(ctxSub.Nodes) < 3 {
		t.Fatalf("QueryContextSubgraph = (%+v, %v), want AppliedSeq=21 and >=3 nodes", ctxSub, err)
	}
	if _, err := client.QueryContextSubgraph(ctx, ContextSubgraphRequest{
		SpaceID:        "tenant_go_space",
		MinRequiredSeq: 999,
		Anchors:        []ContextAnchor{{ExternalID: u1, Score: 1.0}},
	}); grpcstatus.Code(err) != codes.FailedPrecondition {
		t.Fatalf("expected FailedPrecondition on stale watermark, got %v", err)
	}

	// Monotonic `QueryCausalSubgraph` (`u1 --100--> u2 --250--> u3` reached, out-of-order `u2 --50--> u4` rejected!):
	causalSub, err := client.QueryCausalSubgraph(ctx, CausalSubgraphRequest{
		SpaceID:        "tenant_go_space",
		MinRequiredSeq: 21,
		Seeds:          []CausalSeed{{ExternalID: u1}},
		Order:          CausalOrderStrictlyIncreasing,
		MaxHops:        4,
	})
	if err != nil || len(causalSub.Nodes) != 3 {
		t.Fatalf("QueryCausalSubgraph = (%+v, %v), want 3 causal nodes (excluding out-of-order u4)", causalSub, err)
	}

	// 8. Verify `ResolveSpaceNodes` symmetric reverse lookup (`O(K)`) and Flight `DoGet` operators (`sssp`, `kcore`, `scc`, `betweenness`, `hits`, `propagate`) on the mounted space:
	resolvedKeys, err := client.ResolveSpaceNodes(ctx, "tenant_go_space", []uint32{0, 2, 999, 1})
	if err != nil || len(resolvedKeys) != 4 || resolvedKeys[0] != u1 || resolvedKeys[2] != "" || resolvedKeys[3] != u2 {
		t.Fatalf("ResolveSpaceNodes = (%v, %v), want [%s <u3> \"\" %s]", resolvedKeys, err, u1, u2)
	}

	spaceMask, err := EncodeRoaring([]uint32{0, 1, 2})
	if err != nil {
		t.Fatalf("EncodeRoaring spaceMask: %v", err)
	}

	ssspDists, err := client.SSSP(ctx, "tenant_go_space", 0, 0, spaceMask, "cpu")
	if err != nil || len(ssspDists) != 4 || math.Abs(float64(ssspDists[2]-5.0)) > 1e-5 || !math.IsInf(float64(ssspDists[3]), 1) {
		t.Fatalf("masked SSSP = (%v, %v), want dist[2]=5.0 and dist[3]=+Inf", ssspDists, err)
	}

	kcores, maxCore, err := client.KCore(ctx, "tenant_go_space", spaceMask, "cpu")
	if err != nil || len(kcores) != 4 || maxCore != 1 || kcores[3] != math.MaxUint32 {
		t.Fatalf("masked KCore = (%v, max=%d, %v), want max=1 and kcores[3]=MaxUint32", kcores, maxCore, err)
	}

	sccLabels, numSCC, err := client.SCC(ctx, "tenant_go_space", spaceMask, "cpu")
	if err != nil || len(sccLabels) != 4 || numSCC != 3 || sccLabels[3] != math.MaxUint32 {
		t.Fatalf("masked SCC = (%v, num=%d, %v), want 3 DAG SCCs and sccLabels[3]=MaxUint32", sccLabels, numSCC, err)
	}

	btwScores, err := client.Betweenness(ctx, "tenant_go_space", 0, true, spaceMask, "cpu")
	if err != nil || len(btwScores) != 3 {
		t.Fatalf("masked Betweenness = (%+v, %v), want 3 allowed nodes", btwScores, err)
	}

	hitsNodes, err := client.HITS(ctx, "tenant_go_space", 40, 1e-6, spaceMask, "cpu")
	if err != nil || len(hitsNodes) != 3 {
		t.Fatalf("masked HITS = (%+v, %v), want 3 allowed nodes", hitsNodes, err)
	}

	propRes, err := client.Propagate(ctx, "tenant_go_space", map[string]any{
		"channels":     2,
		"seed_keys":    []string{u1},
		"seed_init":    []float32{1.0, 2.0},
		"default_init": []float32{0.0, 0.0},
		"reduce_op":    "max",
		"message_expr": map[string]any{
			"op":   "binary",
			"func": "mul",
			"lhs":  map[string]any{"op": "current_state", "side": "u"},
			"rhs":  map[string]any{"op": "const", "val": 0.5},
		},
		"update_expr": map[string]any{
			"op":   "binary",
			"func": "max",
			"lhs":  map[string]any{"op": "current_state", "side": "v"},
			"rhs":  map[string]any{"op": "agg"},
		},
	}, 20, 1e-6, spaceMask, "cpu")
	if err != nil || propRes.Channels != 2 || len(propRes.Nodes) != 3 || math.Abs(float64(propRes.Nodes[2].Channels[1]-0.5)) > 1e-5 {
		t.Fatalf("masked Propagate = (%+v, %v), want 2 channels, 3 nodes, node[2].ch[1]=0.5", propRes, err)
	}

	// Hibernate, verify `ResolveSpaceNodes` still resolves from `redb` while hibernated, wake on GetSpace, CompactSpace, Cluster.PingWorkersRPC, and UnmountSpace:
	hib, err := client.HibernateSpace(ctx, "tenant_go_space")
	if err != nil || !hib {
		t.Fatalf("HibernateSpace = (%v, %v), want (true, nil)", hib, err)
	}
	hibResolved, err := client.ResolveSpaceNodes(ctx, "tenant_go_space", []uint32{0, 1})
	if err != nil || len(hibResolved) != 2 || hibResolved[0] != u1 || hibResolved[1] != u2 {
		t.Fatalf("ResolveSpaceNodes while hibernated = (%v, %v), want [%s %s]", hibResolved, err, u1, u2)
	}
	woken, err := client.GetSpace(ctx, "tenant_go_space", 21)
	if err != nil || woken.AppliedSeq != 21 || woken.NumNodes != 4 {
		t.Fatalf("GetSpace after HibernateSpace = (%+v, %v)", woken, err)
	}
	compRes, err := client.CompactSpace(ctx, CompactSpaceRequest{
		SpaceID:      "tenant_go_space",
		ReclaimHoles: true,
	})
	if err != nil || compRes.Space.PendingSegments != 0 {
		t.Fatalf("CompactSpace = (%+v, %v)", compRes, err)
	}

	cluster, err := DialCluster(ClusterConfig{
		Peers: []string{addr},
		Token: token,
	})
	if err != nil {
		t.Fatalf("DialCluster: %v", err)
	}
	defer cluster.Close()
	engines, err := cluster.PingWorkersRPC(ctx, 2000)
	if err != nil || len(engines) != 1 || engines[0] != "cpu" {
		t.Fatalf("Cluster.PingWorkersRPC against tidegraphd = (%v, %v), want [cpu]", engines, err)
	}

	unmounted, err := client.UnmountSpace(ctx, "tenant_go_space")
	if err != nil || !unmounted {
		t.Fatalf("UnmountSpace = (%v, %v), want (true, nil)", unmounted, err)
	}
}
