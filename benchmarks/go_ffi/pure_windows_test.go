//go:build amd64 && !cgo

package ffiprobe

import (
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"syscall"
	"testing"
	"unsafe"

	"github.com/ebitengine/purego"
)

// These layouts are only for the Windows x64 ABI under test.
type arrowArray struct {
	Length                                 int64
	NullCount, Offset, NBuffers, NChildren int64
	Buffers                                *unsafe.Pointer
	Children, Dictionary                   uintptr
	Release, Private                       uintptr
}

type arrowSchema struct {
	Format, Name, Metadata uintptr
	Flags, NChildren       int64
	Children, Dictionary   uintptr
	Release, Private       uintptr
}

var (
	once       sync.Once
	version    func() string
	lastError  func() string
	edges      func(uintptr, *uint32, *uint32, *float32, uintptr, bool, *unsafe.Pointer) int32
	degree     func(unsafe.Pointer, uintptr, *uint32) int32
	destroy    func(unsafe.Pointer)
	runBFS     func(unsafe.Pointer, uint32, int32, *arrowArray, *arrowSchema) int32
	rank       func(unsafe.Pointer, float32, uint32, float32, int32, *arrowArray, *arrowSchema) int32
	abiVersion func() uint32
	exportCSR  func(unsafe.Pointer, *arrowArray, *arrowSchema, *arrowArray, *arrowSchema, *arrowArray, *arrowSchema) int32
)

func load(t testing.TB) {
	t.Helper()
	path := os.Getenv("TG_PROBE_DLL")
	if !filepath.IsAbs(path) {
		t.Fatal("set TG_PROBE_DLL to the absolute path of the trusted build")
	}
	once.Do(func() {
		h := syscall.NewLazyDLL(path).Handle()
		for name, fn := range map[string]any{
			"tg_version_string": &version, "tg_last_error_message": &lastError,
			"tg_import_edges": &edges, "tg_graph_degree": &degree, "tg_graph_free": &destroy,
			"tg_graph_bfs": &runBFS, "tg_graph_pagerank": &rank,
			"tg_abi_version":            &abiVersion,
			"tg_graph_export_arrow_csr": &exportCSR,
		} {
			purego.RegisterLibFunc(fn, h, name)
		}
	})
	if abiVersion() != 2 {
		t.Fatal("expected TideGraph ABI 2")
	}
	t.Log("DLL", version())
}

func create(src, dst []uint32) (unsafe.Pointer, int32) {
	var g unsafe.Pointer
	s := edges(uintptr(len(src)), &src[0], &dst[0], nil, uintptr(len(src)), true, &g)
	runtime.KeepAlive(src)
	runtime.KeepAlive(dst)
	return g, s
}

func bfs(g unsafe.Pointer) ([]uint32, int32) {
	var a arrowArray
	var schema arrowSchema
	if s := runBFS(g, 0, 1, &a, &schema); s != 0 {
		return nil, s
	}
	if a.Release == 0 || schema.Release == 0 {
		return nil, -1
	}
	var releaseArray func(*arrowArray)
	var releaseSchema func(*arrowSchema)
	purego.RegisterFunc(&releaseArray, a.Release)
	purego.RegisterFunc(&releaseSchema, schema.Release)
	defer releaseArray(&a)
	defer releaseSchema(&schema)
	if a.Length != nodes || a.NBuffers != 2 || a.NullCount != 0 || a.Offset != 0 || a.Buffers == nil {
		return nil, -1
	}
	data := unsafe.Slice(a.Buffers, 2)[1]
	if data == nil {
		return nil, -1
	}
	return append([]uint32(nil), unsafe.Slice((*uint32)(data), nodes)...), 0
}

func TestPureGoABI(t *testing.T) {
	load(t)
	g, status := create([]uint32{0, 1, 2}, []uint32{1, 2, 1})
	if status != 0 || g == nil {
		t.Fatal("import failed")
	}
	var a arrowArray
	var schema arrowSchema
	s := rank(g, 0.5, 100, 1e-7, 1, &a, &schema)
	destroy(g)
	if s != 0 || a.Release == 0 || schema.Release == 0 {
		t.Fatalf("rank status %d or missing Arrow release", s)
	}
	var releaseArray func(*arrowArray)
	var releaseSchema func(*arrowSchema)
	purego.RegisterFunc(&releaseArray, a.Release)
	purego.RegisterFunc(&releaseSchema, schema.Release)
	releaseSchema(&schema)
	defer func() {
		releaseArray(&a)
		if a.Release != 0 || schema.Release != 0 {
			t.Error("score release still set")
		}
	}()
	if a.Length != 3 || a.NBuffers != 2 || a.NullCount != 0 || a.Offset != 0 || a.Buffers == nil {
		t.Fatal("invalid rank array")
	}
	data := unsafe.Slice(a.Buffers, 2)[1]
	if data == nil {
		t.Fatal("empty rank column")
	}
	want := []float64{1.0 / 6, 4.0 / 9, 7.0 / 18}
	for i, v := range unsafe.Slice((*float32)(data), 3) {
		if !(math.Abs(float64(v)-want[i]) < 1e-6) {
			t.Fatalf("rank %g", v)
		}
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	s = degree(nil, 0, nil)
	msg := lastError()
	if s != 1 || !strings.Contains(msg, "null pointer") {
		t.Fatalf("invalid argument status %d, %q", s, msg)
	}
}

func TestPureGoCSR(t *testing.T) {
	g := ring(t)
	var a [3]arrowArray
	var schema [3]arrowSchema
	if s := exportCSR(g, &a[0], &schema[0], &a[1], &schema[1], &a[2], &schema[2]); s != 0 {
		t.Fatalf("export status %d", s)
	}
	for i, n := range []int64{nodes + 1, nodes, nodes} {
		if a[i].Length != n {
			t.Errorf("column %d length %d", i, a[i].Length)
		}
		var releaseArray func(*arrowArray)
		var releaseSchema func(*arrowSchema)
		if a[i].Release == 0 || schema[i].Release == 0 {
			t.Fatal("missing release")
		}
		purego.RegisterFunc(&releaseArray, a[i].Release)
		purego.RegisterFunc(&releaseSchema, schema[i].Release)
		releaseArray(&a[i])
		releaseSchema(&schema[i])
		if a[i].Release != 0 || schema[i].Release != 0 {
			t.Errorf("release not cleared for column %d", i)
		}
	}
}
