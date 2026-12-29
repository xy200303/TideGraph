"""End-to-end smoke tests for prebuilt `tidegraph` Python wheels."""

from __future__ import annotations

from typing import Any, cast

import pytest

import tidegraph as tg


def test_ergm_fit_and_simulate_statistical_network_inference() -> None:
    # Two homophilous triangles {0,1,2} (type 0) and {3,4,5} (type 1) connected by bridge (2,3)
    g = tg.import_typed_edges(
        [
            (0, 1, 1.0, 1, 1),
            (1, 2, 1.0, 1, 2),
            (0, 2, 1.0, 1, 3),
            (2, 3, 1.0, 1, 4),
            (3, 4, 1.0, 1, 5),
            (4, 5, 1.0, 1, 6),
            (3, 5, 1.0, 1, 7),
        ],
        directed=False,
        num_nodes=6,
        node_types=[0, 0, 0, 1, 1, 1],
    )

    with pytest.raises(tg.InvalidArgumentError):
        g.ergm_fit(["edges"], method=cast("Any", "auto"), engine="gpu")
    with pytest.raises(tg.InvalidArgumentError):
        g.ergm_fit(["edges"], method="mple", neg_sample_ratio=-1)

    mple = g.ergm_fit(
        ["edges", "gwesp:0.5", "nodematch"],
        method="mple",
        l2_penalty=1e-3,
    )
    assert mple.method_used == "exact_mple"
    assert mple.is_approximate is True
    assert mple.converged is True
    assert mple.evaluated_dyads == 15
    assert len(mple.estimates) == 3
    assert abs(mple.estimates[0].observed_stat - 7.0) < 1e-9
    assert abs(mple.estimates[2].observed_stat - 6.0) < 1e-9  # 6 of 7 edges are intra-type

    mcmle = g.ergm_fit(
        ["edges", "gwesp:0.5", "nodematch"],
        method="mcmc_mle",
        mcmc_phases=4,
        mcmc_burn_in=800,
        mcmc_samples=800,
        mcmc_interval=16,
        mcmc_chains=4,
        l2_penalty=1e-2,
        seed=42,
    )
    assert mcmle.method_used == "mcmc_mle"
    assert len(mcmle.estimates) == 3
    assert mcmle.estimates[0].mcmc_t_ratio is not None
    assert mcmle.estimates[0].mcmc_lag1_autocorr is not None
    assert mcmle.estimates[0].mcmc_ess is not None
    assert "ERGM Fit (mcmc_mle)" in mcmle.summary_text()

    # One-line R-style `g.ergm_gof(fit)` and `g.ergm_simulate(fit)` directly from ErgmFitOutput
    gof = g.ergm_gof(mcmle, nsim=32, burn_in=600, interval=32, mcmc_chains=4, seed=123)
    assert gof.nsim == 32
    assert gof.num_nodes == 6
    assert len(gof.bins) >= 8
    assert "ERGM Goodness-of-Fit" in gof.summary_text()

    sim_from_fit = g.ergm_simulate(mcmle, burn_in=600, seed=77)
    assert sim_from_fit.num_nodes == 6

    sim_g = g.ergm_simulate(
        ["edges", "gwesp:0.5", "nodematch"],
        theta=[-1.0, 0.4, 0.8],
        burn_in=600,
        seed=99,
    )
    assert sim_g.num_nodes == 6
    assert not sim_g.is_directed

    with pytest.raises(tg.BackendUnsupportedError):
        g.ergm_fit(["edges"], method="mple", engine="gpu")
    with pytest.raises(tg.BackendUnsupportedError):
        g.ergm_gof(mcmle, engine="gpu")
