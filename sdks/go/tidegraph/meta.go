package tidegraph

import (
	"context"
	"encoding/json"
	"runtime"
	"sync"
	"unsafe"

	"github.com/xy200303/TideGraph/sdks/go/internal/ffi"
)

// SnapshotWatermark records the latest upstream sequence ID (`LastSeqID`) reflected in a named graph snapshot.
type SnapshotWatermark struct {
	GraphName    string  `json:"graph_name"`
	LastSeqID    int64   `json:"last_seq_id"`
	SnapshotPath *string `json:"snapshot_path"`
	UpdatedAtMs  int64   `json:"updated_at_ms"`
}

// MetaStore wraps an embedded pure-Rust `redb` ACID MVCC metadata store (`--features redb`, `-tags tidegraph_cgo`)
// managing `external_key <-> uint32` vertex ID dictionaries, PostgreSQL `last_seq_id` snapshot watermarks,
// and crash-safe uncompacted DeltaOverlay journals.
type MetaStore struct {
	mu      sync.RWMutex
	rawPtr  unsafe.Pointer
	release func()
	closed  bool
}

func newMetaStore(raw ffi.MetaStoreRaw) *MetaStore {
	s := &MetaStore{
		rawPtr:  raw.Ptr,
		release: raw.Release,
	}
	runtime.SetFinalizer(s, func(v *MetaStore) { _ = v.Close() })
	return s
}

// OpenMetaStore opens or creates a `redb` embedded metadata store file at `dbPath`.
func OpenMetaStore(ctx context.Context, dbPath string) (*MetaStore, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raw, err := ffi.MetaStoreOpen(dbPath)
	if err != nil {
		return nil, wrapErr(err)
	}
	return newMetaStore(raw), nil
}

func (s *MetaStore) access(ctx context.Context) (unsafe.Pointer, func(), error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	s.mu.RLock()
	if s.closed {
		s.mu.RUnlock()
		return nil, nil, ErrClosedHandle
	}
	return s.rawPtr, s.mu.RUnlock, nil
}

// InternNodes interns external string/UUID vertex keys into dense `0..N-1` `uint32` IDs.
func (s *MetaStore) InternNodes(ctx context.Context, keys []string) ([]uint32, error) {
	ptr, unlock, err := s.access(ctx)
	if err != nil {
		return nil, err
	}
	defer unlock()
	ids, err := ffi.MetaInternNodes(ptr, keys)
	return ids, wrapErr(err)
}

// LookupID resolves an external vertex key to its dense `uint32` ID (`found == false` if absent).
func (s *MetaStore) LookupID(ctx context.Context, key string) (uint32, bool, error) {
	ptr, unlock, err := s.access(ctx)
	if err != nil {
		return 0, false, err
	}
	defer unlock()
	id, found, err := ffi.MetaLookupID(ptr, key)
	return id, found, wrapErr(err)
}

// LookupKey resolves a dense `uint32` vertex ID back to its external string/UUID key.
func (s *MetaStore) LookupKey(ctx context.Context, nodeID uint32) (string, bool, error) {
	ptr, unlock, err := s.access(ctx)
	if err != nil {
		return "", false, err
	}
	defer unlock()
	k, found, err := ffi.MetaLookupKey(ptr, nodeID)
	return k, found, wrapErr(err)
}

// NumNodes returns the total number of unique external vertex keys currently interned.
func (s *MetaStore) NumNodes(ctx context.Context) (uint32, error) {
	ptr, unlock, err := s.access(ctx)
	if err != nil {
		return 0, err
	}
	defer unlock()
	n, err := ffi.MetaNumNodes(ptr)
	return n, wrapErr(err)
}

// SetWatermark persists the latest upstream sequence ID (`lastSeqID`) and optional `snapshotPath` for `graphName`.
func (s *MetaStore) SetWatermark(ctx context.Context, graphName string, lastSeqID int64, snapshotPath string) error {
	ptr, unlock, err := s.access(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	return wrapErr(ffi.MetaSetWatermark(ptr, graphName, lastSeqID, snapshotPath))
}

// GetWatermark reads the persisted [SnapshotWatermark] for `graphName` (`found == false` if absent).
func (s *MetaStore) GetWatermark(ctx context.Context, graphName string) (SnapshotWatermark, bool, error) {
	ptr, unlock, err := s.access(ctx)
	if err != nil {
		return SnapshotWatermark{}, false, err
	}
	defer unlock()
	rawJSON, found, err := ffi.MetaGetWatermarkJSON(ptr, graphName)
	if err != nil {
		return SnapshotWatermark{}, false, wrapErr(err)
	}
	if !found || rawJSON == "" {
		return SnapshotWatermark{}, false, nil
	}
	var wm SnapshotWatermark
	if err := json.Unmarshal([]byte(rawJSON), &wm); err != nil {
		return SnapshotWatermark{}, false, err
	}
	return wm, true, nil
}

// AppendDelta durably appends an incremental delta batch (`added` / `removed` edges) at `seqID` for `graphName`.
func (s *MetaStore) AppendDelta(ctx context.Context, graphName string, seqID int64, added, removed []Edge) error {
	ptr, unlock, err := s.access(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	return wrapErr(ffi.MetaAppendDelta(ptr, graphName, seqID, edgesToFFI(added), edgesToFFI(removed)))
}

// ApplyDeltaToGraph replays all uncompacted delta batches for `graphName` into `g`.
func (s *MetaStore) ApplyDeltaToGraph(ctx context.Context, g *Graph, graphName string) (int64, bool, error) {
	if g == nil {
		return 0, false, ErrInvalidConfig
	}
	return g.ApplyMetaDelta(ctx, s, graphName)
}

// ClearDelta prunes persisted delta batches for `graphName` with `seq_id <= maxSeqID`.
func (s *MetaStore) ClearDelta(ctx context.Context, graphName string, maxSeqID int64) (int, error) {
	ptr, unlock, err := s.access(ctx)
	if err != nil {
		return 0, err
	}
	defer unlock()
	n, err := ffi.MetaClearDelta(ptr, graphName, maxSeqID)
	return n, wrapErr(err)
}

// Close releases the native MetaStore handle idempotently.
func (s *MetaStore) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.closed {
		s.closed = true
		if s.release != nil {
			s.release()
		}
	}
	return nil
}
