package tidegraph

import (
	"context"

	"google.golang.org/protobuf/encoding/protowire"
)

// CreateTokenRequest mints a scoped `tg_<8hex_id>_<32hex_secret>` API key via `TideGraphService.CreateToken`
// (requires the primary Master Token `TIDEGRAPH_TOKEN`).
type CreateTokenRequest struct {
	Name          string
	Role          string   // "read", "write", or "admin"
	SpacePatterns []string // glob scopes such as []string{"tenant_a:*"} or []string{"acme:cmdb", "shared:*"}
	TTLSec        uint64   // 0 = never expires
}

// TokenInfo describes a registered scoped API token (`tg_<id>_••••`) without exposing its secret.
type TokenInfo struct {
	ID            string   `json:"id"`
	Name          string   `json:"name"`
	TokenPreview  string   `json:"token_preview"`
	Role          string   `json:"role"`
	SpacePatterns []string `json:"space_patterns"`
	CreatedAtMs   int64    `json:"created_at_ms"`
	HasExpiry     bool     `json:"has_expiry"`
	ExpiresAtMs   int64    `json:"expires_at_ms"`
}

// IssuedToken holds the one-time raw `tg_<8hex_id>_<32hex_secret>` credential and its persisted metadata.
type IssuedToken struct {
	Token string    `json:"token"`
	Info  TokenInfo `json:"info"`
}

func (r CreateTokenRequest) marshalWire() []byte {
	var b []byte
	b = appendString(b, 1, r.Name)
	b = appendString(b, 2, r.Role)
	for _, pat := range r.SpacePatterns {
		b = protowire.AppendTag(b, 3, protowire.BytesType)
		b = protowire.AppendString(b, pat)
	}
	b = appendU64(b, 4, r.TTLSec)
	return b
}

type revokeTokenWireReq struct {
	tokenID string
}

func (r revokeTokenWireReq) marshalWire() []byte {
	var b []byte
	return appendString(b, 1, r.tokenID)
}

func (t *TokenInfo) unmarshalWire(data []byte) error {
	return walkWire(data, func(num protowire.Number, _ protowire.Type, val []byte) error {
		switch num {
		case 1:
			v, err := readString(val)
			t.ID = v
			return err
		case 2:
			v, err := readString(val)
			t.Name = v
			return err
		case 3:
			v, err := readString(val)
			t.TokenPreview = v
			return err
		case 4:
			v, err := readString(val)
			t.Role = v
			return err
		case 5:
			v, err := readString(val)
			if err != nil {
				return err
			}
			t.SpacePatterns = append(t.SpacePatterns, v)
		case 6:
			v, err := readVarint(val)
			t.CreatedAtMs = int64(v)
			return err
		case 7:
			v, err := readVarint(val)
			t.HasExpiry = v != 0
			return err
		case 8:
			v, err := readVarint(val)
			t.ExpiresAtMs = int64(v)
			return err
		}
		return nil
	})
}

func (r *IssuedToken) unmarshalWire(data []byte) error {
	return walkWire(data, func(num protowire.Number, _ protowire.Type, val []byte) error {
		switch num {
		case 1:
			v, err := readString(val)
			r.Token = v
			return err
		case 2:
			sub, err := readBytes(val)
			if err != nil {
				return err
			}
			return r.Info.unmarshalWire(sub)
		}
		return nil
	})
}

type listTokensWireResp struct {
	tokens []TokenInfo
}

func (r *listTokensWireResp) unmarshalWire(data []byte) error {
	return walkWire(data, func(num protowire.Number, _ protowire.Type, val []byte) error {
		if num == 1 {
			sub, err := readBytes(val)
			if err != nil {
				return err
			}
			var info TokenInfo
			if err := info.unmarshalWire(sub); err != nil {
				return err
			}
			r.tokens = append(r.tokens, info)
		}
		return nil
	})
}

// CreateToken mints a new scoped `tg_<8hex_id>_<32hex_secret>` API token online without restarting `tidegraphd`
// (requires Master Token `TIDEGRAPH_TOKEN`). The raw `IssuedToken.Token` is returned only once.
func (c *Client) CreateToken(ctx context.Context, req CreateTokenRequest) (IssuedToken, error) {
	var out IssuedToken
	err := c.invokeProto(ctx, "CreateToken", req, &out)
	return out, err
}

// ListTokens lists metadata for all registered scoped `tg_...` API tokens (requires Master Token `TIDEGRAPH_TOKEN`).
func (c *Client) ListTokens(ctx context.Context) ([]TokenInfo, error) {
	var out listTokensWireResp
	err := c.invokeProto(ctx, "ListTokens", emptyWireReq{}, &out)
	return out.tokens, err
}

// RevokeToken immediately revokes a scoped API token by its 8-hex ID or `tg_<id>` prefix
// (requires Master Token `TIDEGRAPH_TOKEN`).
func (c *Client) RevokeToken(ctx context.Context, tokenID string) (bool, error) {
	var out boolFlagWireResp
	err := c.invokeProto(ctx, "RevokeToken", revokeTokenWireReq{tokenID: tokenID}, &out)
	return out.flag, err
}
