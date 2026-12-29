package tidegraph

import (
	"errors"
	"fmt"
	"regexp"
	"strings"
	"testing"
)

func TestSDKVersionFormat(t *testing.T) {
	if !regexp.MustCompile(`^[0-9]+\.[0-9]+\.[0-9]+$`).MatchString(SDKVersion) {
		t.Fatalf("SDKVersion = %q, want X.Y.Z", SDKVersion)
	}
}

func TestStatusStringer(t *testing.T) {
	if StatusBackendUnavailable.String() != "backend_unavailable" {
		t.Fatalf("unexpected status name %q", StatusBackendUnavailable.String())
	}
	if Status(42).String() != "status(42)" {
		t.Fatalf("unexpected fallback name %q", Status(42).String())
	}
}

func TestNormalizeDialAddr(t *testing.T) {
	cases := map[string]string{
		"127.0.0.1:7687":          "127.0.0.1:7687",
		"http://127.0.0.1:7687":   "127.0.0.1:7687",
		"grpc://127.0.0.1:7687":   "127.0.0.1:7687",
		"flight://127.0.0.1:7687": "127.0.0.1:7687",
	}
	for raw, want := range cases {
		if got := normalizeDialAddr(raw); got != want {
			t.Fatalf("normalizeDialAddr(%q) = %q, want %q", raw, got, want)
		}
	}
}

func TestDialRejectsDowngradeAndRedactsCredentials(t *testing.T) {
	for _, addr := range []string{
		"https://hidden-marker:7687", "grpcs://hidden-marker:7687",
		"http://user:hidden-marker@localhost:7687", "host:7687?token=hidden-marker",
		"host:7687/hidden-marker", "hidden-marker:65536", "[::1]:7687#hidden-marker",
	} {
		cfg := ClientConfig{Addr: addr, Token: "private-token-421"}
		conn, err := Dial(cfg)
		if !errors.Is(err, ErrInvalidConfig) || conn != nil {
			t.Fatal("invalid authority accepted")
		}
		text := fmt.Sprintf("%v %+v %#v %v", cfg, cfg, cfg, err)
		if strings.Contains(text, "hidden-marker") || strings.Contains(text, cfg.Token) {
			t.Fatal("private data in diagnostics")
		}
	}
	if normalizeDialAddr("flight://[::1]:7687") != "[::1]:7687" || normalizeDialAddr("worker_1:7687") != "worker_1:7687" {
		t.Fatal("invalid authority normalization")
	}
}
