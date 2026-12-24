// Package wire implements the binary TGD1 TCP framing protocol used by pure-Go clients to talk
// to remote `tidegraphd` distributed worker nodes without requiring cgo.
package wire

import (
	"errors"
	"fmt"
	"net"
	"strings"
)

const (
	OpPing uint32 = 1
	OpAuth uint32 = 10
)

// ParseEndpoint normalizes `"host:port"` or `"tcp://host:port"` into a dialable `"host:port"` address.
func ParseEndpoint(rawURL string, invalidErr error) (string, error) {
	trimmed := strings.TrimSpace(rawURL)
	if strings.Contains(trimmed, "://") {
		if strings.HasPrefix(trimmed, "tcp://") {
			hostPort := strings.TrimPrefix(trimmed, "tcp://")
			if _, _, err := net.SplitHostPort(hostPort); err != nil {
				return "", fmt.Errorf("%w: invalid host:port in %q: %v", invalidErr, rawURL, err)
			}
			return hostPort, nil
		}
		return "", fmt.Errorf("%w: unsupported cluster scheme in %q (expected host:port or tcp://host:port)", invalidErr, rawURL)
	}
	if _, _, err := net.SplitHostPort(trimmed); err != nil {
		return "", fmt.Errorf("%w: invalid host:port in %q: %v", invalidErr, rawURL, err)
	}
	return trimmed, nil
}

// RoundTrip sends a 24-byte TGD1 request header plus payload over conn and reads the response frame.
func RoundTrip(conn net.Conn, opCode uint32, jobID uint64, payload []byte) ([]byte, error) {
	var hdr [24]byte
	copy(hdr[0:4], "TGD1")
	hdr[4] = byte(opCode)
	hdr[5] = byte(opCode >> 8)
	hdr[6] = byte(opCode >> 16)
	hdr[7] = byte(opCode >> 24)
	for i := 0; i < 8; i++ {
		hdr[8+i] = byte(jobID >> (8 * i))
	}
	plen := uint64(len(payload))
	for i := 0; i < 8; i++ {
		hdr[16+i] = byte(plen >> (8 * i))
	}
	if _, err := conn.Write(hdr[:]); err != nil {
		return nil, err
	}
	if len(payload) > 0 {
		if _, err := conn.Write(payload); err != nil {
			return nil, err
		}
	}

	var rhdr [24]byte
	for read := 0; read < 24; {
		n, err := conn.Read(rhdr[read:])
		if err != nil {
			return nil, err
		}
		read += n
	}
	if string(rhdr[0:4]) != "TGD1" {
		return nil, errors.New("tidegraph: invalid TGD1 response magic")
	}
	status := uint32(rhdr[4]) | uint32(rhdr[5])<<8 | uint32(rhdr[6])<<16 | uint32(rhdr[7])<<24
	var rlen uint64
	for i := 0; i < 8; i++ {
		rlen |= uint64(rhdr[16+i]) << (8 * i)
	}
	if rlen > 64*1024*1024 {
		return nil, errors.New("tidegraph: TGD1 response frame too large")
	}
	buf := make([]byte, int(rlen))
	for read := 0; read < len(buf); {
		n, err := conn.Read(buf[read:])
		if err != nil {
			return nil, err
		}
		read += n
	}
	if status != 200 {
		return nil, fmt.Errorf("tidegraph: worker error (%d): %s", status, string(buf))
	}
	return buf, nil
}
