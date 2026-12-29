//go:build amd64

package ffiprobe

import (
	"testing"
	"unsafe"
)

func ring(t testing.TB) unsafe.Pointer {
	t.Helper()
	load(t)
	src, dst := make([]uint32, nodes), make([]uint32, nodes)
	for i := range src {
		src[i] = uint32(i)
		dst[i] = uint32((i + 1) % nodes)
	}
	graph, status := create(src, dst)
	if status != 0 || graph == nil {
		t.Fatalf("import status %d, graph %p", status, graph)
	}
	t.Cleanup(func() { destroy(graph) })
	return graph
}

func TestRing(t *testing.T) {
	g := ring(t)
	var d uint32
	if s := degree(g, 0, &d); s != 0 || d != 1 {
		t.Fatalf("degree status %d, value %d", s, d)
	}
	hops, status := bfs(g)
	if status != 0 || len(hops) != nodes {
		t.Fatalf("BFS status %d, length %d", status, len(hops))
	}
	for i, v := range hops {
		if int(v) != i {
			t.Fatalf("hops[%d] = %d", i, v)
		}
	}
}

func BenchmarkDegree(b *testing.B) {
	g := ring(b)
	var d uint32
	b.ReportAllocs()
	for b.Loop() {
		if s := degree(g, 0, &d); s != 0 || d != 1 {
			b.Fatalf("degree status %d, value %d", s, d)
		}
	}
}

func BenchmarkBFS(b *testing.B) {
	g := ring(b)
	b.ReportAllocs()
	for b.Loop() {
		hops, s := bfs(g)
		if s != 0 || len(hops) != nodes || hops[nodes-1] != nodes-1 {
			b.Fatal("BFS result mismatch")
		}
	}
}
