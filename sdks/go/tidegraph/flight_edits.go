package tidegraph

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"strings"

	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/flight"
)

// EditSnapshot is a write revision scoped to one server process and graph.
// A remount, wake, compaction or edit invalidates the revision.
type EditSnapshot struct {
	SpaceID    string `json:"space_id"`
	Revision   string `json:"revision"`
	AppliedSeq int64  `json:"applied_seq"`
	NumNodes   uint64 `json:"num_nodes"`
	Directed   bool   `json:"directed"`
}

// EditSnapshot obtains the current write revision before resolving numeric IDs.
func (c *Client) EditSnapshot(ctx context.Context, spaceID string) (EditSnapshot, error) {
	if spaceID == "" || strings.TrimSpace(spaceID) != spaceID {
		return EditSnapshot{}, ErrInvalidConfig
	}
	cl, rpcCtx, err := c.authCtx(ctx)
	if err != nil {
		return EditSnapshot{}, err
	}
	body, err := json.Marshal(struct {
		Version uint16 `json:"version"`
		ID      string `json:"space_id"`
	}{1, spaceID})
	if err != nil {
		return EditSnapshot{}, err
	}
	rpcCtx, cancel := context.WithCancel(rpcCtx)
	defer cancel()
	stream, err := cl.DoAction(rpcCtx, &flight.Action{Type: "edit_snapshot", Body: body})
	if err != nil {
		return EditSnapshot{}, err
	}
	result, err := stream.Recv()
	if err != nil {
		return EditSnapshot{}, err
	}
	if _, err = stream.Recv(); err != io.EOF {
		if err == nil {
			err = fmt.Errorf("unexpected extra edit_snapshot response")
		}
		return EditSnapshot{}, err
	}
	var parent EditSnapshot
	if err = json.Unmarshal(result.GetBody(), &parent); err != nil {
		return EditSnapshot{}, err
	}
	if b, err := hex.DecodeString(parent.Revision); parent.SpaceID != spaceID || err != nil || len(b) != 32 {
		return EditSnapshot{}, fmt.Errorf("unexpected edit_snapshot receipt")
	}
	return parent, nil
}

// EdgeRemovalOptions declares the number of logical identities before any
// mirror expansion. SeqID is the new space watermark, not an edge identity.
type EdgeRemovalOptions struct {
	SeqID          int64   `json:"seq_id"`
	ExpectedRows   uint64  `json:"expected_rows"`
	HostLimitBytes *uint64 `json:"host_limit_bytes,omitempty"`
}

// RemoveEdgesByID borrows an Arrow reader with non-null src:uint32, dst:uint32,
// edge_seq_id:int64. On conflict resolve identities again. Never replay blindly.
func (c *Client) RemoveEdgesByID(ctx context.Context, parent EditSnapshot, reader array.RecordReader, opts EdgeRemovalOptions) (SpaceInfo, error) {
	if parent.SpaceID == "" || len(parent.Revision) != 64 || reader == nil || reader.Schema() == nil || opts.ExpectedRows == 0 || opts.SeqID <= parent.AppliedSeq {
		return SpaceInfo{}, ErrInvalidConfig
	}
	cmd, err := json.Marshal(struct {
		Op      string `json:"op"`
		Version uint16 `json:"version"`
		SpaceID string `json:"space_id"`
		Parent  string `json:"parent_revision"`
		EdgeRemovalOptions
	}{"remove_edges_by_id", 1, parent.SpaceID, parent.Revision, opts})
	if err != nil {
		return SpaceInfo{}, err
	}
	info, err := c.putArrow(ctx, parent.SpaceID, cmd, reader, opts.ExpectedRows)
	if err != nil {
		return SpaceInfo{}, err
	}
	if info.AppliedSeq != opts.SeqID || info.Directed != parent.Directed {
		return SpaceInfo{}, fmt.Errorf("unexpected edge removal receipt")
	}
	return info, nil
}
