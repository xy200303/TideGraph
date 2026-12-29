package ffi

// SBMPair records an unordered pair of known groups. A missing probability
// means there are no observable dyads, distinct from an observed rate of zero.
type SBMPair struct {
	Left, Right                  uint32
	PossibleDyads, ObservedEdges uint64
	Probability                  float64
	HasProbability               bool
}

// SBMFitResult owns its columns independently of the native graph.
type SBMFitResult struct {
	GroupSizes                   []uint64
	Pairs                        []SBMPair
	PossibleDyads, ObservedEdges uint64
	ExecutionJSON                string
}
