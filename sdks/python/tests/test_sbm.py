"""SBM results and typed failures from the local Rust backend."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import tidegraph as tg

if TYPE_CHECKING:
    from pathlib import Path


EDGES = [(0, 1, 1.0), (1, 2, 1.0), (0, 3, 1.0), (1, 4, 1.0), (2, 5, 1.0), (3, 4, 1.0)]
LABELS = [0, 0, 0, 1, 1, 1]


def test_sbm_snapshot(tmp_path: Path) -> None:
    graph = tg.import_edges(EDGES, directed=False)
    path = str(tmp_path / "sbm")
    graph.export_ipc(path)
    for g, chunks in [(graph, 0), (tg.import_ipc(path, mode="lazy", chunk_nodes=2), 3)]:
        with tg.use_engine("cpu"):
            fit = g.sbm_fit(LABELS, group_count=3, method="analytic_mle")
        assert isinstance(fit, tg.SbmFitOutput)
        assert fit.group_sizes == [3, 3, 0]
        assert (fit.possible_dyads, fit.observed_edges) == (15, 6)
        assert fit.pairs[:3] == [
            tg.SbmPair(0, 0, 3, 2, 2 / 3, None),
            tg.SbmPair(0, 1, 9, 3, 1 / 3, None),
            tg.SbmPair(1, 1, 3, 1, 1 / 3, None),
        ]
        assert all(p.probability is None and p.reason == "no_dyads" for p in fit.pairs[3:])
        assert fit.execution["chunks_read"] == chunks
        assert fit.execution["plan"]["backend"] == "cpu"


def test_sbm_rejections() -> None:
    graph = tg.import_edges(EDGES, directed=False)
    with pytest.raises(tg.InvalidArgumentError):
        graph.sbm_fit(LABELS[:-1], group_count=2, method="analytic_mle")
    with pytest.raises(tg.InvalidArgumentError):
        graph.sbm_fit(LABELS, group_count=1, method="analytic_mle")
    with pytest.raises(tg.InvalidArgumentError):
        tg.import_edges(EDGES, directed=True).sbm_fit(LABELS, group_count=2, method="analytic_mle")
    with pytest.raises((tg.BackendUnavailableError, tg.BackendUnsupportedError)):
        graph.sbm_fit(LABELS, group_count=2, method="analytic_mle", engine="gpu")
    token = tg.CancellationToken()
    token.cancel()
    with pytest.raises(InterruptedError):
        graph.sbm_fit(LABELS, group_count=2, method="analytic_mle", cancellation=token)
