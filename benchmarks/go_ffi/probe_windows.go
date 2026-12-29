//go:build amd64

// Package ffiprobe compares two bindings against the same local CPU DLL.
// Only the benchmark uses this module. No SDK imports it.
package ffiprobe

const nodes = 4096
