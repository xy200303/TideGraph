// Package tidegraph provides the idiomatic Go SDK for TideGraph:
// - Embedded local C-ABI mode (build tag `tidegraph_cgo`, linking `libtidegraph` via `include/tidegraph.h`).
// - Pure-Go (`CGO_ENABLED=0`) remote client mode connecting to `tidegraphd` Arrow Flight ring workers.
//
// Core graph construction and rate-limited scheduling reside 100% in the Rust crates.
package tidegraph

import (
	"context"
	"errors"
	"fmt"
	"net"
	"strings"
	"sync"
	"time"
)

// Device selects the target compute hardware backend on the worker.
type Device int

const (
	DeviceAuto Device = iota
	DeviceCpuSimd
	DeviceCpuRoaring
	DeviceGpu
)

// SimilarityMode selects exact rarity-prefix filtering vs approximate DOPH bit-signature join.
type SimilarityMode int

const (
	ModeExact SimilarityMode = iota
	ModeApproxDoph
)

// Config configures a TideGraph execution Context.
type Config struct {
	// Cluster specifies `"local"` for embedded C-ABI execution or `"flight://host:port"` for remote `tidegraphd`.
	Cluster string
	// Device selects hardware backend (`DeviceAuto`, `DeviceCpuSimd`, `DeviceCpuRoaring`, `DeviceGpu`).
	Device Device
	// TileNodes sets streaming shard size in nodes (`tile_nodes`). Defaults to 250,000 when 0.
	TileNodes uint64
	// MaxNetBwBps enforces outbound NIC bandwidth ceiling in bytes/second (`max_net_bw_bps`).
	MaxNetBwBps uint64
	// WorkDir sets optional local NVMe directory for Arrow IPC `mmap` double buffering.
	WorkDir string
}

// JaccardOptions configures streaming Top-K Jaccard graph construction.
type JaccardOptions struct {
	TopK        uint32
	Threshold   float32
	WeightedIDF bool
	Mode        SimilarityMode
	SavePath    string
}

var (
	ErrClosedContext      = errors.New("tidegraph: context is already closed")
	ErrInvalidConfig      = errors.New("tidegraph: invalid configuration")
	ErrCgoNotEnabledBuild = errors.New("tidegraph: local embedded mode requires building with `-tags tidegraph_cgo` and libtidegraph")
)

// Context manages local C-ABI handle lifecycle or remote `tidegraphd` Flight connection endpoints.
type Context struct {
	mu         sync.RWMutex
	cfg        Config
	remoteAddr string
	localImpl  localEngineHandle
	closed     bool
}

// NewContext initializes a TideGraph Context from cfg.
func NewContext(cfg Config) (*Context, error) {
	if cfg.Cluster == "" {
		cfg.Cluster = "local"
	}
	if cfg.TileNodes == 0 {
		cfg.TileNodes = 250_000
	}
	if cfg.MaxNetBwBps == 0 {
		cfg.MaxNetBwBps = 150 * 1024 * 1024
	}

	if cfg.Cluster == "local" {
		h, err := openLocalEngine(cfg)
		if err != nil {
			return nil, err
		}
		return &Context{
			cfg:       cfg,
			localImpl: h,
		}, nil
	}

	addr, err := parseFlightEndpoint(cfg.Cluster)
	if err != nil {
		return nil, err
	}
	return &Context{
		cfg:        cfg,
		remoteAddr: addr,
	}, nil
}

func parseFlightEndpoint(clusterURL string) (string, error) {
	trimmed := strings.TrimSpace(clusterURL)
	for _, prefix := range []string{"flight://", "http://", "grpc://"} {
		if strings.HasPrefix(trimmed, prefix) {
			hostPort := strings.TrimPrefix(trimmed, prefix)
			if _, _, err := net.SplitHostPort(hostPort); err != nil {
				return "", fmt.Errorf("%w: invalid host:port in %q: %v", ErrInvalidConfig, clusterURL, err)
			}
			return hostPort, nil
		}
	}
	return "", fmt.Errorf("%w: unsupported cluster scheme in %q", ErrInvalidConfig, clusterURL)
}

// PingRemote checks TCP reachability of the configured remote `tidegraphd` Flight worker respecting ctx cancellation.
func (c *Context) PingRemote(ctx context.Context, timeoutMs int64) error {
	c.mu.RLock()
	closed := c.closed
	addr := c.remoteAddr
	c.mu.RUnlock()

	if closed {
		return ErrClosedContext
	}
	if addr == "" {
		return fmt.Errorf("%w: PingRemote requires a flight:// cluster endpoint", ErrInvalidConfig)
	}
	dialer := net.Dialer{
		Timeout: time.Duration(timeoutMs) * time.Millisecond,
	}
	conn, err := dialer.DialContext(ctx, "tcp", addr)
	if err != nil {
		return err
	}
	return conn.Close()
}

// ConfigSnapshot returns a copy of the normalized Context configuration.
func (c *Context) ConfigSnapshot() Config {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.cfg
}

// Close releases underlying native resources idempotently.
func (c *Context) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil
	}
	c.closed = true
	if c.localImpl != nil {
		return c.localImpl.closeEngine()
	}
	return nil
}

type localEngineHandle interface {
	encodeBipartiteCsr(ctx context.Context, numNodes int, indptr []int64, indices []uint32, weightedIdf bool) (*BipartiteSet, error)
	closeEngine() error
}

// BipartiteSet wraps a native rarity-ordered bipartite entity set handle.
type BipartiteSet struct {
	mu      sync.Mutex
	release func()
	closed  bool
	Nodes   int
	Entities int
}

// Close frees native bipartite memory idempotently.
func (b *BipartiteSet) Close() error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if !b.closed {
		b.closed = true
		if b.release != nil {
			b.release()
		}
	}
	return nil
}
