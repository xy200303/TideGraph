package tidegraph

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"github.com/apache/arrow-go/v18/arrow/flight"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/metadata"
	"net"
	"strconv"
	"strings"
	"sync"
)

// ClientConfig configures a pure-Go (`CGO_ENABLED=0` compatible) unified gRPC + Apache Arrow Flight
// connection to `tidegraphd --listen <host:port>`.
type ClientConfig struct {
	// Addr is the `host:port` of `tidegraphd --listen` (e.g. "127.0.0.1:7687").
	Addr string
	// Token is an optional shared authentication token sent via `Authorization: Bearer <token>`.
	Token string
	// MaxMsgBytes sets the maximum gRPC inbound/outbound frame size (defaults to 256 MiB).
	MaxMsgBytes int
	// DialOpts overrides or extends gRPC dial options (defaults to insecure transport when omitted).
	DialOpts []grpc.DialOption
}

// FlightPageRankOptions configures remote `PageRank` or `PPR` over Arrow Flight (`DoGet`).
type FlightPageRankOptions struct {
	Alpha       float32
	MaxIters    uint32
	TolL1       float32
	Engine      string
	TopK        int
	OnlyNonzero bool
	// SeedKeys resolves external UUIDv7 / string vertex keys directly inside `tidegraphd`
	// without requiring a prior `InternSpaceNodes` round-trip.
	SeedKeys []string
	// RoaringMask restricts traversal strictly to vertices inside standard portable 32-bit
	// RoaringBitmap bytes (from [EncodeRoaring] or PostgreSQL `pg_roaringbitmap`).
	RoaringMask []byte
	// MinRequiredSeq enforces Read-Your-Writes consistency on mounted spaces (`applied_seq >= MinRequiredSeq`).
	MinRequiredSeq int64
}

// NodeScore pairs a 0-based `NodeID` with its computed centrality / PPR `Score`.
type NodeScore struct {
	NodeID uint32
	Score  float32
}

// FlightHITSNode holds Kleinberg `HITS` Hub and Authority centrality scores for `NodeID`.
type FlightHITSNode struct {
	NodeID    uint32
	Hub       float32
	Authority float32
}

// FlightPropagateNode holds converged single- or multi-channel `propagate` state for `NodeID`.
type FlightPropagateNode struct {
	NodeID   uint32
	Channels []float32
}

// FlightPropagateResult holds converged `propagate` states and superstep metadata streamed via Arrow Flight.
type FlightPropagateResult struct {
	Channels   int
	Iterations uint32
	ResidualL1 float32
	Nodes      []FlightPropagateNode
}

// FlightSubgraph holds an extracted local subgraph streamed back as an Arrow edge table.
type FlightSubgraph struct {
	NumNodes int
	Directed bool
	Edges    []Edge
}

// Client communicates with `tidegraphd --listen` using both strongly-typed
// `tidegraph.v1.TideGraphService` Protobuf gRPC and official Apache Arrow Flight (`FlightService`)
// over a single shared HTTP/2 `*grpc.ClientConn` (`100% CGO_ENABLED=0` compatible).
type Client struct {
	mu     sync.RWMutex
	addr   string
	conn   *grpc.ClientConn
	client flight.Client
	token  string
	closed bool
}

// Do not include addresses, dial options or tokens in formatted diagnostics.
func (ClientConfig) String() string { return "tidegraph.ClientConfig{redacted}" }

func (c ClientConfig) GoString() string { return c.String() }

func (*Client) String() string { return "tidegraph.Client{redacted}" }

func (c *Client) GoString() string { return c.String() }

func normalizeDialAddr(raw string) string {
	addr := strings.TrimSpace(raw)
	if scheme, authority, ok := strings.Cut(addr, "://"); ok {
		switch scheme {
		case "http", "grpc", "flight", "tcp":
			addr = authority
		default:
			return ""
		}
	}
	host, port, err := net.SplitHostPort(addr)
	if err != nil || host == "" {
		return ""
	}
	if _, err := strconv.ParseUint(port, 10, 16); err != nil {
		return ""
	}
	if strings.HasPrefix(addr, "[") {
		if !strings.Contains(host, ":") || net.ParseIP(host) == nil {
			return ""
		}
	} else {
		for _, c := range host {
			if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '.' || c == '-' || c == '_') {
				return ""
			}
		}
	}
	return addr
}

// Dial opens a unified single-port `CGO_ENABLED=0` gRPC + Apache Arrow Flight client connection to `tidegraphd`.
func Dial(cfg ClientConfig) (*Client, error) {
	addr := normalizeDialAddr(cfg.Addr)
	if addr == "" {
		return nil, fmt.Errorf("%w: ClientConfig.Addr requires host:port without credentials, path or query. Configure TLS via DialOpts", ErrInvalidConfig)
	}
	maxBytes := cfg.MaxMsgBytes
	if maxBytes <= 0 {
		maxBytes = 256 * 1024 * 1024
	}
	opts := make([]grpc.DialOption, 0, len(cfg.DialOpts)+2)
	if len(cfg.DialOpts) == 0 {
		opts = append(opts, grpc.WithTransportCredentials(insecure.NewCredentials()))
	} else {
		opts = append(opts, cfg.DialOpts...)
	}
	opts = append(opts, grpc.WithDefaultCallOptions(
		grpc.MaxCallRecvMsgSize(maxBytes),
		grpc.MaxCallSendMsgSize(maxBytes),
	))

	conn, err := grpc.NewClient(addr, opts...)
	if err != nil {
		return nil, err
	}
	cl := flight.NewClientFromConn(conn, nil)
	return &Client{
		addr:   addr,
		conn:   conn,
		client: cl,
		token:  strings.TrimSpace(cfg.Token),
	}, nil
}

func (c *Client) grpcConnCtx(ctx context.Context) (*grpc.ClientConn, context.Context, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.closed {
		return nil, nil, ErrClosedHandle
	}
	if c.token != "" {
		ctx = metadata.AppendToOutgoingContext(ctx, "authorization", "Bearer "+c.token)
	}
	return c.conn, ctx, nil
}

func (c *Client) authCtx(ctx context.Context) (flight.Client, context.Context, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.closed {
		return nil, nil, ErrClosedHandle
	}
	if c.token != "" {
		ctx = metadata.AppendToOutgoingContext(ctx, "authorization", "Bearer "+c.token)
	}
	return c.client, ctx, nil
}

// QueryRecordReader executes an arbitrary JSON query ticket via `DoGet` and returns a streaming
// Apache Arrow `*flight.Reader` (caller must call `reader.Release()` when done).
func (c *Client) QueryRecordReader(ctx context.Context, ticketJSON []byte) (*flight.Reader, error) {
	cl, rpcCtx, err := c.authCtx(ctx)
	if err != nil {
		return nil, err
	}
	stream, err := cl.DoGet(rpcCtx, &flight.Ticket{Ticket: ticketJSON})
	if err != nil {
		return nil, err
	}
	return flight.NewRecordReader(stream)
}

// Close closes the underlying unified gRPC + Arrow Flight connection idempotently.
func (c *Client) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if !c.closed {
		c.closed = true
		if c.client != nil {
			return c.client.Close()
		}
	}
	return nil
}

func (c *Client) openTicketReader(ctx context.Context, ticket map[string]any, engine string, roaringMask []byte) (*flight.Reader, error) {
	if engine != "" {
		ticket["engine"] = engine
	}
	if len(roaringMask) > 0 {
		ticket["roaring_mask_hex"] = hex.EncodeToString(roaringMask)
	}
	rawTicket, err := json.Marshal(ticket)
	if err != nil {
		return nil, err
	}
	return c.QueryRecordReader(ctx, rawTicket)
}
