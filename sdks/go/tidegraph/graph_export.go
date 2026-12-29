package tidegraph

import (
	"context"
	"github.com/xy200303/TideGraph/sdks/go/internal/ffi"
)

// ExportCSV writes at most `maxEdges` edges to a CSV file.
func (g *Graph) ExportCSV(ctx context.Context, path string, maxEdges int) error {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	return wrapErr(ffi.GraphExportCSV(ptr, path, maxEdges))
}

// ExportGraphAr writes the graph as chunked Parquet tiles.
func (g *Graph) ExportGraphAr(ctx context.Context, dir string, chunkNodes int) error {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	return wrapErr(ffi.GraphExportGraphAr(ptr, dir, chunkNodes))
}

// ExportIPC writes the CSR arrays as Arrow IPC.
func (g *Graph) ExportIPC(ctx context.Context, path string) error {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	return wrapErr(ffi.GraphExportIPC(ptr, path))
}

// ExportArrowCSR exports the CSR arrays (`indptr`, `indices`, `weights`) zero-copy via the Arrow C Data Interface.
func (g *Graph) ExportArrowCSR(ctx context.Context, out ArrowCSRExport) error {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	return wrapErr(ffi.GraphExportArrowCSR(ptr, ffi.ArrowCSROut{
		IndptrArray:   out.IndptrArray,
		IndptrSchema:  out.IndptrSchema,
		IndicesArray:  out.IndicesArray,
		IndicesSchema: out.IndicesSchema,
		WeightsArray:  out.WeightsArray,
		WeightsSchema: out.WeightsSchema,
	}))
}

// ExportPG bulk-writes graph edges (`(src, dst[, weight])`) into PostgreSQL `table` via binary `COPY`.
func (g *Graph) ExportPG(ctx context.Context, dsn, table string) (int, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return 0, err
	}
	defer unlock()
	rows, err := ffi.ExportPG(ptr, dsn, table)
	return rows, wrapErr(err)
}

// ExportNodeScoresPG bulk-writes per-vertex `float32` scores (`(node_id, score)`) into PostgreSQL `table` via binary `COPY`.
func (g *Graph) ExportNodeScoresPG(ctx context.Context, dsn, table string, scores []float32) (int, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return 0, err
	}
	defer unlock()
	rows, err := ffi.ExportNodeScoresPG(ptr, dsn, table, scores)
	return rows, wrapErr(err)
}

// ExportNodeLabelsPG bulk-writes per-vertex `uint32` labels (`(node_id, label)`) into PostgreSQL `table` via binary `COPY`.
func (g *Graph) ExportNodeLabelsPG(ctx context.Context, dsn, table string, labels []uint32) (int, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return 0, err
	}
	defer unlock()
	rows, err := ffi.ExportNodeLabelsPG(ptr, dsn, table, labels)
	return rows, wrapErr(err)
}

// ExportHTML serializes the graph into a standalone Cosmograph WebGL GPU interactive HTML file.
func (g *Graph) ExportHTML(ctx context.Context, htmlPath string, opts HTMLExportOptions) error {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return err
	}
	defer unlock()
	maxNodes := opts.MaxNodes
	if maxNodes <= 0 {
		maxNodes = 100000
	}
	maxEdges := opts.MaxEdges
	if maxEdges <= 0 {
		maxEdges = 500000
	}
	return wrapErr(ffi.ExportHTML(ptr, htmlPath, g.Nodes, ffi.HTMLExportOpts{
		MaxNodes:    maxNodes,
		MaxEdges:    maxEdges,
		CoordsX:     opts.CoordsX,
		CoordsY:     opts.CoordsY,
		Communities: opts.Communities,
		NodeScores:  opts.NodeScores,
	}))
}

// LayoutForceAtlas2 explicitly computes 2D Barnes-Hut ForceAtlas2 coordinates `(x, y)` for the graph.
func (g *Graph) LayoutForceAtlas2(ctx context.Context, iterations uint32, communities []uint32) ([]float32, []float32, error) {
	ptr, unlock, err := g.access(ctx)
	if err != nil {
		return nil, nil, err
	}
	defer unlock()
	xs, ys, err := ffi.GraphLayoutForceAtlas2(ptr, iterations, communities)
	return xs, ys, wrapErr(err)
}
