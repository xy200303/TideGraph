package tidegraph

import (
	"regexp"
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
