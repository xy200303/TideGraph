package tidegraph

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/apache/arrow-go/v18/arrow"
	"github.com/apache/arrow-go/v18/arrow/array"
	"github.com/apache/arrow-go/v18/arrow/flight"
)

const statisticsVersion = 1

// A fitted covariance is row-major in term order. Keep the protocol version
// in spec so a legacy server cannot silently ignore it and drop this column.
func (c *Client) queryERGM(ctx context.Context, spaceID, op string, opts any, mask []byte, engine string) (*flight.Reader, error) {
	spec := map[string]any{"version": statisticsVersion, "covariate_order": "graph_node_id", "options": opts}
	ticket := map[string]any{"graph": spaceID, "op": op, "spec": spec}
	if gof, ok := opts.(ERGMGofOptions); ok && gof.ExpectedObservation != "" {
		spec["expected_observation"] = gof.ExpectedObservation
	}
	if engine != "" {
		ticket["engine"] = engine
	}
	if mask != nil {
		if len(mask) == 0 {
			return nil, fmt.Errorf("tidegraph flight: empty ERGM mask")
		}
		ticket["roaring_mask_hex"] = hex.EncodeToString(mask)
	}
	raw, err := json.Marshal(ticket)
	if err != nil {
		return nil, err
	}
	return c.QueryRecordReader(ctx, raw)
}

// Treat absent or malformed diagnostics as protocol failures. In particular
// a missing p-value, convergence flag or row count must never decode as zero.
type ergmMeta struct {
	values map[string]string
	err    error
}

func (m *ergmMeta) invalid(key string) {
	if m.err == nil {
		m.err = fmt.Errorf("tidegraph flight: invalid ERGM metadata %q", key)
	}
}
func (m *ergmMeta) text(key string) string {
	s := m.values[key]
	if s == "" {
		m.invalid(key)
	}
	return s
}
func (m *ergmMeta) boolean(key string) bool {
	s := m.text(key)
	if s != "true" && s != "false" {
		m.invalid(key)
	}
	return s == "true"
}
func (m *ergmMeta) unsigned(key string, bits int) uint64 {
	n, e := strconv.ParseUint(m.text(key), 10, bits)
	if e != nil {
		m.invalid(key)
	}
	return n
}
func (m *ergmMeta) count(key string) int {
	n, e := strconv.Atoi(m.text(key))
	if e != nil || n < 0 {
		m.invalid(key)
	}
	return n
}
func (m *ergmMeta) number(key string) float64 {
	n, e := strconv.ParseFloat(m.text(key), 64)
	if e != nil || math.IsNaN(n) || math.IsInf(n, 0) {
		m.invalid(key)
	}
	return n
}
func (m *ergmMeta) observation(op string, masked bool) (*ERGMObservation, int) {
	if m.text("statistics_version") != strconv.Itoa(statisticsVersion) || m.text("covariate_order") != "graph_node_id" || m.text("op") != op {
		m.invalid("contract")
	}
	seq, e := strconv.ParseInt(m.text("applied_seq"), 10, 64)
	if e != nil {
		m.invalid("applied_seq")
	}
	n, full, rows := m.count("num_nodes"), m.count("graph_num_nodes"), m.count("result_rows")
	if m.boolean("masked") != masked || n == 0 || n > full || !masked && n != full || rows == 0 {
		m.invalid("shape")
	}
	id := m.text("observation_id")
	if raw, err := hex.DecodeString(id); err != nil || len(raw) != 32 {
		m.invalid("observation_id")
	}
	return &ERGMObservation{ObservationID: id, AppliedSeq: seq, GraphNumNodes: full, Masked: masked}, rows
}

var fitFields = []string{"term", "estimate", "std_error", "z_score", "p_value", "observed_stat", "mcmc_t_ratio", "mcmc_lag1_autocorr", "mcmc_ess", "covariance"}
var gofFields = []string{"category", "label", "bin_index", "observed", "sim_mean", "sim_sd", "sim_min", "sim_q025", "sim_median", "sim_q975", "sim_max", "z_score", "p_value"}

func checkERGMRecord(rec arrow.Record, names []string, remaining int) error {
	if rec.NumCols() != int64(len(names)) || rec.NumRows() > int64(remaining) {
		return fmt.Errorf("tidegraph flight: unexpected ERGM record dimensions")
	}
	for i, name := range names {
		nullable := strings.HasPrefix(name, "mcmc_")
		field := rec.Schema().Field(i)
		if field.Name != name || field.Nullable != nullable || !nullable && rec.Column(i).NullN() != 0 {
			return fmt.Errorf("tidegraph flight: invalid ERGM field %s at index %d", name, i)
		}
	}
	return nil
}

func appendCovariance(dst []float64, col arrow.Array, width int) ([]float64, error) {
	rows, ok := col.(*array.FixedSizeList)
	if !ok {
		return nil, fmt.Errorf("tidegraph flight: missing ERGM covariance list")
	}
	typ, ok := rows.DataType().(*arrow.FixedSizeListType)
	if !ok || int(typ.Len()) != width || rows.NullN() != 0 {
		return nil, fmt.Errorf("tidegraph flight: invalid ERGM covariance shape")
	}
	values, ok := rows.ListValues().(*array.Float64)
	if !ok || values.NullN() != 0 {
		return nil, fmt.Errorf("tidegraph flight: invalid ERGM covariance values")
	}
	data := values.Float64Values()
	for i := 0; i < rows.Len(); i++ {
		start, end := rows.ValueOffsets(i)
		if start < 0 || end > int64(len(data)) || end-start != int64(width) {
			return nil, fmt.Errorf("tidegraph flight: incomplete ERGM covariance row")
		}
		dst = append(dst, data[start:end]...)
	}
	return dst, nil
}

// ERGMFit requires full-length covariates in graph node ID order even for a
// mask. A nil mask selects the whole graph. The server aligns the columns.
func (c *Client) ERGMFit(ctx context.Context, spaceID string, opts ERGMFitOptions, roaringMask []byte, engine string) (ERGMFitResult, error) {
	rdr, err := c.queryERGM(ctx, spaceID, "ergm_fit", opts, roaringMask, engine)
	if err != nil {
		return ERGMFitResult{}, err
	}
	defer rdr.Release()
	m := ergmMeta{values: rdr.Schema().Metadata().ToMap()}
	obs, rows := m.observation("ergm_fit", roaringMask != nil)
	res := ERGMFitResult{
		Observation: obs, MethodUsed: m.text("method_used"), IsApproximate: m.boolean("is_approximate"),
		PrecisionNote: m.text("precision_note"), Converged: m.boolean("converged"),
		DegeneracyWarning: m.boolean("degeneracy_warning"), LogLikelihood: m.number("log_likelihood"),
		AIC: m.number("aic"), BIC: m.number("bic"), NumNodes: m.count("num_nodes"), NumEdges: m.count("num_edges"),
		EvaluatedDyads: m.unsigned("evaluated_dyads", 64), Iterations: uint32(m.unsigned("iterations", 32)),
	}
	if m.err != nil {
		return ERGMFitResult{}, m.err
	}
	if rows != len(opts.Terms) {
		return ERGMFitResult{}, fmt.Errorf("tidegraph flight: ERGM term count mismatch")
	}
	for rdr.Next() {
		rec := rdr.Record()
		if err := checkERGMRecord(rec, fitFields, rows-len(res.Estimates)); err != nil {
			return ERGMFitResult{}, err
		}
		termCol, ok0 := rec.Column(0).(*array.String)
		thCol, ok1 := rec.Column(1).(*array.Float64)
		seCol, ok2 := rec.Column(2).(*array.Float64)
		zCol, ok3 := rec.Column(3).(*array.Float64)
		pCol, ok4 := rec.Column(4).(*array.Float64)
		obsCol, ok5 := rec.Column(5).(*array.Float64)
		trCol, ok6 := rec.Column(6).(*array.Float64)
		if !ok0 || !ok1 || !ok2 || !ok3 || !ok4 || !ok5 || !ok6 {
			return ERGMFitResult{}, fmt.Errorf("tidegraph flight: unexpected ergm_fit schema %s", rec.Schema())
		}

		lag1Col, ok7 := rec.Column(7).(*array.Float64)
		essCol, ok8 := rec.Column(8).(*array.Float64)
		if !ok7 || !ok8 {
			return ERGMFitResult{}, fmt.Errorf("tidegraph flight: invalid ERGM MCMC diagnostics")
		}
		res.Covariance, err = appendCovariance(res.Covariance, rec.Column(9), rows)
		if err != nil {
			return ERGMFitResult{}, err
		}
		n := int(rec.NumRows())
		for i := 0; i < n; i++ {
			var trPtr, lag1Ptr, essPtr *float64
			if !trCol.IsNull(i) {
				v := trCol.Value(i)
				trPtr = &v
			}
			if !lag1Col.IsNull(i) {
				v := lag1Col.Value(i)
				lag1Ptr = &v
			}
			if !essCol.IsNull(i) {
				v := essCol.Value(i)
				essPtr = &v
			}
			res.Estimates = append(res.Estimates, ERGMTermEstimate{
				Name:             strings.Clone(termCol.Value(i)),
				Theta:            thCol.Value(i),
				StdError:         seCol.Value(i),
				ZScore:           zCol.Value(i),
				PValue:           pCol.Value(i),
				ObservedStat:     obsCol.Value(i),
				MCMCTRatio:       trPtr,
				MCMCLag1Autocorr: lag1Ptr,
				MCMCESS:          essPtr,
			})
		}
	}
	if err := rdr.Err(); err != nil {
		return ERGMFitResult{}, err
	}
	if len(res.Estimates) != rows {
		return ERGMFitResult{}, fmt.Errorf("tidegraph flight: truncated ERGM fit")
	}
	return res, nil
}

// ERGMGof executes remote parallel Tie-No-Tie Monte Carlo Goodness-of-Fit diagnostics (`op="ergm_gof"`) via Arrow Flight.
func (c *Client) ERGMGof(ctx context.Context, spaceID string, opts ERGMGofOptions, roaringMask []byte, engine string) (ERGMGofResult, error) {
	rdr, err := c.queryERGM(ctx, spaceID, "ergm_gof", opts, roaringMask, engine)
	if err != nil {
		return ERGMGofResult{}, err
	}
	defer rdr.Release()
	m := ergmMeta{values: rdr.Schema().Metadata().ToMap()}
	obs, rows := m.observation("ergm_gof", roaringMask != nil)
	if opts.ExpectedObservation != "" && opts.ExpectedObservation != obs.ObservationID {
		m.invalid("observation_id")
	}
	res := ERGMGofResult{
		Observation: obs, IsDirected: m.boolean("is_directed"), IsApproximate: m.boolean("is_approximate"),
		PrecisionNote: m.text("precision_note"), NSim: m.count("nsim"), BurnIn: m.count("burn_in"), Interval: m.count("interval"),
		NumNodes: m.count("num_nodes"), NumEdges: m.count("num_edges"), MaxModelAbsTRatio: m.number("max_model_abs_t_ratio"),
		MinPValue: m.number("min_p_value"), PassRate05: m.number("pass_rate_05"),
	}
	if m.err != nil {
		return ERGMGofResult{}, m.err
	}
	for rdr.Next() {
		rec := rdr.Record()
		if err := checkERGMRecord(rec, gofFields, rows-len(res.Bins)); err != nil {
			return ERGMGofResult{}, err
		}
		catCol, ok0 := rec.Column(0).(*array.String)
		lblCol, ok1 := rec.Column(1).(*array.String)
		idxCol, ok2 := rec.Column(2).(*array.Uint32)
		obsCol, ok3 := rec.Column(3).(*array.Float64)
		meanCol, ok4 := rec.Column(4).(*array.Float64)
		sdCol, ok5 := rec.Column(5).(*array.Float64)
		minCol, ok6 := rec.Column(6).(*array.Float64)
		q025Col, ok7 := rec.Column(7).(*array.Float64)
		medCol, ok8 := rec.Column(8).(*array.Float64)
		q975Col, ok9 := rec.Column(9).(*array.Float64)
		maxCol, ok10 := rec.Column(10).(*array.Float64)
		zCol, ok11 := rec.Column(11).(*array.Float64)
		pCol, ok12 := rec.Column(12).(*array.Float64)
		if !ok0 || !ok1 || !ok2 || !ok3 || !ok4 || !ok5 || !ok6 || !ok7 || !ok8 || !ok9 || !ok10 || !ok11 || !ok12 {
			return ERGMGofResult{}, fmt.Errorf("tidegraph flight: unexpected ergm_gof schema %s", rec.Schema())
		}
		n := int(rec.NumRows())
		for i := 0; i < n; i++ {
			res.Bins = append(res.Bins, ERGMGofBin{
				Category:  strings.Clone(catCol.Value(i)),
				Label:     strings.Clone(lblCol.Value(i)),
				BinIndex:  idxCol.Value(i),
				Observed:  obsCol.Value(i),
				SimMean:   meanCol.Value(i),
				SimSD:     sdCol.Value(i),
				SimMin:    minCol.Value(i),
				SimQ025:   q025Col.Value(i),
				SimMedian: medCol.Value(i),
				SimQ975:   q975Col.Value(i),
				SimMax:    maxCol.Value(i),
				ZScore:    zCol.Value(i),
				PValue:    pCol.Value(i),
			})
		}
	}
	if err := rdr.Err(); err != nil {
		return ERGMGofResult{}, err
	}
	if len(res.Bins) != rows {
		return ERGMGofResult{}, fmt.Errorf("tidegraph flight: truncated ERGM GOF")
	}
	return res, nil
}
