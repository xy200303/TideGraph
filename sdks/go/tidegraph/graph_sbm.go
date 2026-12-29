package tidegraph

import (
	"context"

	"github.com/xy200303/TideGraph/sdks/go/internal/ffi"
)

// SBMPair is one unordered group pair. Check HasProbability before using Probability.
type SBMPair = ffi.SBMPair

// SBMFitResult contains all group sizes, pairs, totals and the native execution report.
type SBMFitResult = ffi.SBMFitResult

// SBMFit fits a fixed-membership Bernoulli SBM on a simple undirected graph.
// Pass one label per internal node ID and method "analytic_mle". The call borrows
// labels until return. The result is owned by Go and survives Graph.Close.
func (g *Graph) SBMFit(ctx context.Context, labels []uint32, groupCount uint32, method string, engine Engine) (SBMFitResult, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return SBMFitResult{}, err
	}
	defer unlock()
	result, err := ffi.GraphSBMFit(ptr, labels, groupCount, method, int(engine))
	return result, wrapErr(err)
}
