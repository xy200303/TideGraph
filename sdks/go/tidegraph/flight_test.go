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

func TestClientInvalidConfigAndClosedHandle(t *testing.T) {
	if _, err := Dial(ClientConfig{Addr: "   "}); !errors.Is(err, ErrInvalidConfig) {
		t.Fatalf("Dial(empty) = %v, want ErrInvalidConfig", err)
	}
	cl, err := Dial(ClientConfig{Addr: "127.0.0.1:19999"})
	if err != nil {
		t.Fatalf("Dial: %v", err)
	}
	if err := cl.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := cl.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if _, err := cl.PingService(context.Background()); !errors.Is(err, ErrClosedHandle) {
		t.Fatalf("PingService after Close = %v, want ErrClosedHandle", err)
	}
}

func locateTidegraphdBinary() string {
	if envBin := os.Getenv("TIDEGRAPHD_BIN"); envBin != "" {
		return envBin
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

func TestClientEndToEndWithTidegraphd(t *testing.T) {
	bin := locateTidegraphdBinary()
	if bin == "" {
		t.Skip("tidegraphd binary not found (set TIDEGRAPHD_BIN or build `cargo build -p tg-server --features flight,redb`); skipping live integration")
	}

	addr := freeLocalAddr(t)
	metaDB := filepath.Join(t.TempDir(), "go_flight_meta.redb")
	const token = "go-arrow-flight-secret"

	ctxSrv, cancelSrv := context.WithCancel(context.Background())
	defer cancelSrv()

	cmd := exec.CommandContext(
		ctxSrv,
		bin,
		"--listen", addr,
		"--meta-db", metaDB,
		"--cache-dir", t.TempDir(),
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

	client, err := Dial(ClientConfig{
		Addr:  addr,
		Token: token,
	})
	if err != nil {
		t.Fatalf("Dial: %v", err)
	}
	defer client.Close()

	// Wait up to 4s for tidegraphd gRPC listener to accept connections.
	var status ServicePingStatus
	var pingErr error
	deadline := time.Now().Add(4 * time.Second)
	for time.Now().Before(deadline) {
		pCtx, pCancel := context.WithTimeout(context.Background(), 400*time.Millisecond)
		status, pingErr = client.PingService(pCtx)
		pCancel()
		if pingErr == nil {
			break
		}
		time.Sleep(60 * time.Millisecond)
	}
	if pingErr != nil {
		if os.Getenv("TIDEGRAPHD_BIN") != "" {
			t.Fatalf("requested tidegraphd did not serve on %s: %v", addr, pingErr)
		}
		t.Skipf("tidegraphd did not serve on %s (likely compiled without --features flight,redb): %v", addr, pingErr)
	}
	if status.Status != "ok" || !status.HasMetaStore {
		t.Fatalf("PingService status = %+v, want status=ok and HasMetaStore=true", status)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	// 1. Wrong token must be rejected by tidegraphd!
	badClient, err := Dial(ClientConfig{Addr: addr, Token: "wrong-token"})
	if err != nil {
		t.Fatalf("Dial(bad): %v", err)
	}
	defer badClient.Close()
	if _, err := badClient.PingService(ctx); err == nil {
		t.Fatal("expected unauthenticated PingService with wrong token to fail")
	}

	// 2. Space-scoped embedded redb InternSpaceNodes RPC:
	ids, err := client.InternSpaceNodes(ctx, "tenant1:dict", []string{"alice", "bob", "alice", "carol"})
	if err != nil {
		t.Fatalf("InternSpaceNodes: %v", err)
	}
	if len(ids) != 4 || ids[0] != 0 || ids[1] != 1 || ids[2] != 0 || ids[3] != 2 {
		t.Fatalf("InternSpaceNodes = %v, want [0 1 0 2]", ids)
	}

	standalone, err := client.ResolveSpaceNodes(ctx, "tenant1:dict", []uint32{2, 0, 99})
	if err != nil || len(standalone) != 3 || standalone[0] != "carol" || standalone[1] != "alice" || standalone[2] != "" {
		t.Fatalf("standalone dictionary lookup = (%v, %v)", standalone, err)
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
	if info.NumNodes != 6 || info.NumEdges != 14 || info.LogicalNumEdges != 7 || info.NumSelfLoops != 0 {
		t.Fatalf("PutEdges SpaceInfo = %+v, want 6 nodes / 14 undirected CSR edges", info)
	}

	chunk := uint64(1)
	extra := []Edge{{Src: 0, Dst: 2, Weight: 1.0}}
	lazy, err := client.PutEdgesWithOptions(ctx, "arrow_lazy", extra, ArrowImportOptions{Mode: "lazy", ChunkNodes: &chunk})
	if err != nil || !lazy.DiskScanned || lazy.LogicalNumEdges != 1 || lazy.NumEdges != 2 {
		t.Fatalf("lazy import: %+v, %v", lazy, err)
	}
	if _, err := client.PutEdges(ctx, "missing_delta", extra, false, true); err == nil {
		t.Fatal("append created a missing space")
	}
	if _, err := client.PutEdges(ctx, "arrow_lazy", extra, false, true); err == nil {
		t.Fatal("append replaced a read-only catalog")
	}
	zero := uint64(0)
	if _, err := client.PutEdgesWithOptions(ctx, "arrow_lazy", extra, ArrowImportOptions{HostLimitBytes: &zero}); err == nil {
		t.Fatal("zero host limit was ignored")
	}
	if dropped, err := client.UnmountSpace(ctx, "arrow_lazy"); err != nil || !dropped {
		t.Fatalf("UnmountSpace(arrow_lazy) = %v, %v", dropped, err)
	}
	verifyArrowReader(t, ctx, client)
	verifyRemoteSBM(t, ctx, client, badClient)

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

	// 5. Incremental micro-CSR ApplyDelta + ListSpaces + UnmountSpace:
	mutInfo, err := client.ApplyDelta(ctx, ApplyDeltaRequest{
		SpaceID: "hub_kg",
		SeqID:   501,
		Upserts: []DeltaEdge{
			{Src: 5, Dst: 6, Weight: 2.0},
			{Src: 2, Dst: 1, Weight: 3.0}, // replace an existing undirected edge
			{Src: 6, Dst: 6, Weight: 4.0},
		},
	})
	if err != nil || mutInfo.NumNodes != 7 || mutInfo.NumEdges != 17 || mutInfo.LogicalNumEdges != 9 || mutInfo.NumSelfLoops != 1 {
		t.Fatalf("ApplyDelta = (%+v, %v), want 7 nodes, 17 entries, 9 edges and 1 loop", mutInfo, err)
	}

	spaces, err := client.ListSpaces(ctx)
	if err != nil || len(spaces) != 1 || spaces[0].SpaceID != "hub_kg" {
		t.Fatalf("ListSpaces = (%+v, %v), want [hub_kg]", spaces, err)
	}
	if spaces[0].NumEdges != 17 || spaces[0].LogicalNumEdges != 9 || spaces[0].NumSelfLoops != 1 || spaces[0].AppliedSeq != 501 {
		t.Fatalf("ListSpaces counts disagree with ApplyDelta: %+v", spaces[0])
	}
	dropped, err := client.UnmountSpace(ctx, "hub_kg")
	if err != nil || !dropped {
		t.Fatalf("UnmountSpace(hub_kg) = (%v, %v), want (true, nil)", dropped, err)
	}

	// 6. Verify HTTP/1.1 `/readyz` health probe on the exact same port:
	hz, err := client.Healthz(ctx)
	if err != nil {
		t.Fatalf("Healthz: %v", err)
	}
	if hz.Status != "ok" || hz.Service != "tidegraphd" {
		t.Fatalf("Healthz = %+v, want status=ok service=tidegraphd", hz)
	}

	// 7. Verify UUIDv7 multi-tenant space lifecycle & Read-Your-Writes consistency on the same `*Client`:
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

	// A stale sequence must not assign IDs or advance the current graph.
	if _, err := client.ApplyDelta(ctx, ApplyDeltaRequest{
		SpaceID: "tenant_go_space",
		SeqID:   21,
		Upserts: []DeltaEdge{{SrcKey: u2, DstKey: "unpublished", Weight: 1}},
	}); grpcstatus.Code(err) != codes.InvalidArgument {
		t.Fatalf("expected InvalidArgument on duplicate write sequence, got %v", err)
	}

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

	resolvedKeys, err := client.ResolveSpaceNodes(ctx, "tenant_go_space", []uint32{0, 2, 999, 1})
	if err != nil || len(resolvedKeys) != 4 || resolvedKeys[0] != u1 || resolvedKeys[1] != u3 || resolvedKeys[2] != "" || resolvedKeys[3] != u2 {
		t.Fatalf("ResolveSpaceNodes = (%v, %v), want [%s <u3> \"\" %s]", resolvedKeys, err, u1, u2)
	}

	// Verify ergonomic string-key Flight queries (`PPRByKeys`, `BFSByKey`, `SSSPByKey`, `SubgraphByKeys`):
	pprByKey, err := client.PPRByKeys(ctx, "tenant_go_space", []string{u1}, FlightPageRankOptions{
		Alpha:       0.85,
		OnlyNonzero: true,
	})
	if err != nil || len(pprByKey) == 0 {
		t.Fatalf("PPRByKeys = (%+v, %v), want non-empty scores", pprByKey, err)
	}
	bfsByKey, err := client.BFSByKey(ctx, "tenant_go_space", u1, nil, "cpu")
	if err != nil || len(bfsByKey) != 4 || bfsByKey[0] != 0 || bfsByKey[1] != 1 {
		t.Fatalf("BFSByKey = (%v, %v), want hops [0, 1, ...]", bfsByKey, err)
	}
	ssspByKey, err := client.SSSPByKey(ctx, "tenant_go_space", u1, 0, nil, "cpu")
	if err != nil || len(ssspByKey) != 4 || math.Abs(float64(ssspByKey[1]-2.0)) > 1e-5 {
		t.Fatalf("SSSPByKey = (%v, %v), want dist[1]=2.0", ssspByKey, err)
	}

	// Verify online scoped API token minting, multi-tenant isolation, Prometheus /metrics, and instant revocation:
	issuedRead, err := client.CreateToken(ctx, CreateTokenRequest{
		Name:          "tenant-go-reader",
		Role:          "read",
		SpacePatterns: []string{"tenant_go_*"},
	})
	if err != nil || issuedRead.Token == "" || issuedRead.Info.Role != "read" {
		t.Fatalf("CreateToken = (%+v, %v), want non-empty tg_... read token", issuedRead, err)
	}
	listedTokens, err := client.ListTokens(ctx)
	if err != nil || len(listedTokens) != 1 || listedTokens[0].ID != issuedRead.Info.ID {
		t.Fatalf("ListTokens = (%+v, %v), want [%s]", listedTokens, err, issuedRead.Info.ID)
	}

	scopedClient, err := Dial(ClientConfig{Addr: addr, Token: issuedRead.Token})
	if err != nil {
		t.Fatalf("Dial(scopedClient): %v", err)
	}
	defer scopedClient.Close()
	t.Run("versioned edge removal", func(t *testing.T) {
		verifyRemoteEdgeIDs(t, ctx, addr, client, scopedClient)
	})

	// Scoped read token can read `tenant_go_space`...
	if spInfo, err := scopedClient.GetSpace(ctx, "tenant_go_space", 21); err != nil || spInfo.ResidentBytes == 0 {
		t.Fatalf("scopedClient.GetSpace(tenant_go_space) = (%+v, %v), want ResidentBytes > 0", spInfo, err)
	}
	// ...but cannot write deltas (`PermissionDenied`) and cannot access outside `tenant_go_*` (`PermissionDenied`)
	// and cannot mint sub-tokens (`PermissionDenied`)!
	if _, err := scopedClient.ApplyDelta(ctx, ApplyDeltaRequest{
		SpaceID: "tenant_go_space",
		SeqID:   22,
	}); grpcstatus.Code(err) != codes.PermissionDenied {
		t.Fatalf("expected PermissionDenied on read token ApplyDelta, got %v", err)
	}
	if _, err := scopedClient.GetSpace(ctx, "other_tenant:secret", 0); grpcstatus.Code(err) != codes.PermissionDenied {
		t.Fatalf("expected PermissionDenied on cross-tenant GetSpace, got %v", err)
	}
	if _, err := scopedClient.CreateToken(ctx, CreateTokenRequest{Name: "escalate", Role: "admin"}); grpcstatus.Code(err) != codes.PermissionDenied {
		t.Fatalf("expected PermissionDenied on sub-token CreateToken, got %v", err)
	}

	metricsTxt, err := client.Metrics(ctx)
	if err != nil || len(metricsTxt) == 0 {
		t.Fatalf("Metrics = (%q, %v), want Prometheus text output", metricsTxt, err)
	}

	revoked, err := client.RevokeToken(ctx, issuedRead.Info.ID)
	if err != nil || !revoked {
		t.Fatalf("RevokeToken = (%v, %v), want (true, nil)", revoked, err)
	}
	if _, err := scopedClient.GetSpace(ctx, "tenant_go_space", 0); grpcstatus.Code(err) != codes.Unauthenticated {
		t.Fatalf("expected Unauthenticated after RevokeToken, got %v", err)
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
		"ir_version":   1,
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

	// Verify all 9 new operators over remote Arrow Flight (`CGO_ENABLED=0` client -> `tidegraphd`):
	bfRes, err := client.BellmanFord(ctx, "tenant_go_space", 0, spaceMask, "cpu")
	if err != nil || bfRes.HasNegativeCycle || len(bfRes.Distances) != 4 || math.Abs(float64(bfRes.Distances[2]-5.0)) > 1e-5 {
		t.Fatalf("Flight BellmanFord = (%+v, %v), want dist[2]=5.0", bfRes, err)
	}
	kspRes, err := client.KShortestPaths(ctx, "tenant_go_space", 0, 2, 3, spaceMask, "cpu")
	if err != nil || len(kspRes) == 0 || math.Abs(float64(kspRes[0].Distance-5.0)) > 1e-5 {
		t.Fatalf("Flight KShortestPaths = (%+v, %v), want path 0->...->2 of cost 5.0", kspRes, err)
	}
	cycNodes, hasCyc, err := client.FindCycle(ctx, "tenant_go_space", nil, spaceMask, "cpu")
	if err != nil || hasCyc || len(cycNodes) != 0 {
		t.Fatalf("Flight FindCycle on DAG = (%v, %v, %v), want acyclic", cycNodes, hasCyc, err)
	}
	mfRes, err := client.MaxFlow(ctx, "tenant_go_space", 0, 2, spaceMask, "cpu")
	if err != nil || mfRes.MaxFlow <= 0 || len(mfRes.SourcePartition) != 4 {
		t.Fatalf("Flight MaxFlow = (%+v, %v), want flow > 0", mfRes, err)
	}
	ktRes, err := client.KTruss(ctx, "tenant_go_space", nil, "cpu")
	if err != nil || ktRes.MaxTruss < 2 {
		t.Fatalf("Flight KTruss = (%+v, %v), want MaxTruss >= 2", ktRes, err)
	}
	colRes, err := client.GreedyColoring(ctx, "tenant_go_space", nil, "cpu")
	if err != nil || colRes.NumColors < 2 || len(colRes.Colors) != 4 {
		t.Fatalf("Flight GreedyColoring = (%+v, %v), want NumColors >= 2", colRes, err)
	}
	lpScores, err := client.LinkPrediction(ctx, "tenant_go_space", []NodePair{{Src: 0, Dst: 2}}, LinkPredCommonNeighbors, nil, "cpu")
	if err != nil || len(lpScores) != 1 || lpScores[0] < 1.0 {
		t.Fatalf("Flight LinkPrediction = (%v, %v), want common neighbor >= 1", lpScores, err)
	}
	mwmRes, err := client.MaxWeightMatching(ctx, "tenant_go_space", true, nil, "cpu")
	if err != nil || len(mwmRes.Pairs) == 0 || mwmRes.TotalWeight <= 0 {
		t.Fatalf("Flight MaxWeightMatching = (%+v, %v), want non-empty matching", mwmRes, err)
	}
	stEdges, err := client.SteinerTree(ctx, "tenant_go_space", []uint32{0, 2}, nil, "cpu")
	if err != nil || len(stEdges) == 0 {
		t.Fatalf("Flight SteinerTree = (%+v, %v), want connecting tree edges", stEdges, err)
	}
	ergmRes, err := client.ERGMFit(ctx, "tenant_go_space", ERGMFitOptions{
		Terms: []any{
			"edges",
			"mutual",
			map[string]any{"term": "nodeoutcov", "name": "tier", "values": []float64{1.0, 2.0, 3.0, 4.0}},
		},
		Method:         "mple",
		NegSampleRatio: 0,
		L2Penalty:      1e-2,
	}, spaceMask, "cpu")
	if err != nil || !ergmRes.Converged || ergmRes.NumNodes != 3 || len(ergmRes.Estimates) != 3 {
		t.Fatalf("Flight ERGMFit (Roaring-masked) = (%+v, %v), want Converged=true NumNodes=3 len(Estimates)=3", ergmRes, err)
	}
	if ergmRes.Observation == nil || ergmRes.Observation.ObservationID == "" {
		t.Fatal("ERGM fit must identify its inputs")
	}
	gofOpts := ERGMGofOptions{
		ExpectedObservation: ergmRes.Observation.ObservationID,
		Terms: []any{
			"edges",
			"mutual",
			map[string]any{"term": "nodeoutcov", "name": "tier", "values": []float64{1.0, 2.0, 3.0, 4.0}},
		},
		Theta: []float64{
			ergmRes.Estimates[0].Theta,
			ergmRes.Estimates[1].Theta,
			ergmRes.Estimates[2].Theta,
		},
		NSim:       24,
		BurnIn:     600,
		Interval:   32,
		MCMCChains: 4,
		Seed:       42,
	}
	gofRes, err := client.ERGMGof(ctx, "tenant_go_space", gofOpts, spaceMask, "cpu")
	if err != nil || gofRes.NSim != 24 || gofRes.NumNodes != 3 || !gofRes.IsDirected || len(gofRes.Bins) < 6 {
		t.Fatalf("Flight ERGMGof (Roaring-masked) = (%+v, %v), want NSim=24 NumNodes=3 IsDirected=true", gofRes, err)
	}

	checkRemoteERGM(t, ctx, client, ergmRes, gofRes)
	gofOpts.Terms[2] = map[string]any{"term": "nodeoutcov", "name": "tier", "values": []float64{3.0, 2.0, 1.0, 4.0}}
	if _, err := client.ERGMGof(ctx, "tenant_go_space", gofOpts, spaceMask, "cpu"); err == nil {
		t.Fatal("pinned ERGM population must reject reordered covariates")
	}
	// Hibernate, verify `ResolveSpaceNodes` still resolves from `redb` while hibernated, wake on GetSpace, CompactSpace, and UnmountSpace:
	hib, err := client.HibernateSpace(ctx, "tenant_go_space")
	if err != nil || !hib {
		t.Fatalf("HibernateSpace = (%v, %v), want (true, nil)", hib, err)
	}
	hibResolved, err := client.ResolveSpaceNodes(ctx, "tenant_go_space", []uint32{0, 1})
	if err != nil || len(hibResolved) != 2 || hibResolved[0] != u1 || hibResolved[1] != u2 {
		t.Fatalf("ResolveSpaceNodes while hibernated = (%v, %v), want [%s %s]", hibResolved, err, u1, u2)
	}
	woken, err := client.GetSpace(ctx, "tenant_go_space", 21)
	if err != nil || woken.AppliedSeq != 21 || woken.NumNodes != 4 || woken.NumEdges != 3 || woken.LogicalNumEdges != 3 || woken.NumSelfLoops != 0 {
		t.Fatalf("GetSpace after HibernateSpace = (%+v, %v)", woken, err)
	}
	compRes, err := client.CompactSpace(ctx, CompactSpaceRequest{
		SpaceID:      "tenant_go_space",
		ReclaimHoles: true,
	})
	if err != nil || compRes.Space.PendingSegments != 0 {
		t.Fatalf("CompactSpace = (%+v, %v)", compRes, err)
	}

	unmounted, err := client.UnmountSpace(ctx, "tenant_go_space")
	if err != nil || !unmounted {
		t.Fatalf("UnmountSpace = (%v, %v), want (true, nil)", unmounted, err)
	}
}

func TestMountSpaceIPCWire(t *testing.T) {
	request := MountSpaceRequest{Mode: "full", ChunkNodes: 17}
	want := appendU64(appendString(nil, 14, "full"), 16, 17)
	if got := request.marshalWire(); string(got) != string(want) {
		t.Fatalf("IPC options encoded as %x, want %x", got, want)
	}
}

func TestMountSpaceCSVWire(t *testing.T) {
	request := MountSpaceRequest{Mode: "lazy", TimestampCol: "time"}
	want := appendString(appendString(nil, 14, "lazy"), 15, "time")
	if got := request.marshalWire(); string(got) != string(want) {
		t.Fatalf("CSV options encoded as %x, want %x", got, want)
	}
	var info SpaceInfo
	wire := appendU64(appendU64(appendBool(nil, 11, true), 12, 9), 13, 2)
	if err := info.unmarshalWire(wire); err != nil || !info.DiskScanned || info.LogicalNumEdges != 9 || info.NumSelfLoops != 2 {
		t.Fatalf("mount storage flag missing: %+v (%v)", info, err)
	}
}
