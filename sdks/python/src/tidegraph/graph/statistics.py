"""Stochastic Block Model (`SBM`) and Exponential Random Graph Model (`ERGM`) bindings."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tidegraph._engine import EngineName
    from tidegraph._native import CancellationToken, NativeGraph
    from tidegraph.graph.handle import Graph


@dataclass(frozen=True, slots=True)
class SbmPair:
    """One unordered pair of groups, including within-group estimates."""

    left: int
    right: int
    possible_dyads: int
    observed_edges: int
    probability: float | None
    reason: Literal["no_dyads"] | None


@dataclass(frozen=True, slots=True)
class SbmFitOutput:
    """Group totals, estimates and observed execution from the Rust solver."""

    group_sizes: list[int]
    pairs: list[SbmPair]
    possible_dyads: int
    observed_edges: int
    execution: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ErgmTermResult:
    name: str
    theta: float
    std_error: float
    z_score: float
    p_value: float
    observed_stat: float
    mcmc_t_ratio: float | None
    mcmc_lag1_autocorr: float | None = None
    mcmc_ess: float | None = None


@dataclass(frozen=True, slots=True)
class ErgmFitOutput:
    method_used: str
    is_approximate: bool
    precision_note: str
    estimates: list[ErgmTermResult]
    covariance: list[float]
    log_likelihood: float
    aic: float
    bic: float
    num_nodes: int
    num_edges: int
    evaluated_dyads: int
    iterations: int
    converged: bool
    degeneracy_warning: bool
    terms_spec: tuple[str | dict[str, Any], ...] = ()

    def summary_text(self) -> str:
        """Format an R `summary(fit)`-style parameter and MCMC diagnostic table."""
        lines = [
            f"ERGM Fit ({self.method_used}) | N={self.num_nodes}, E={self.num_edges}, "
            f"dyads={self.evaluated_dyads}",
            f"logLik={self.log_likelihood:.4f} | AIC={self.aic:.4f} | BIC={self.bic:.4f} | "
            f"converged={self.converged} | degeneracy_warning={self.degeneracy_warning}",
            f"{'Term':<20} {'Estimate':>10} {'Std.Err':>10} {'Z':>8} "
            f"{'p-value':>10} {'t-ratio':>9} {'Lag1':>7} {'ESS':>8}",
            "-" * 88,
        ]
        for e in self.estimates:
            tr_s = "-" if e.mcmc_t_ratio is None else f"{e.mcmc_t_ratio:+.3f}"
            l1_s = "-" if e.mcmc_lag1_autocorr is None else f"{e.mcmc_lag1_autocorr:+.3f}"
            ess_s = "-" if e.mcmc_ess is None else f"{e.mcmc_ess:.0f}"
            lines.append(
                f"{e.name:<20} {e.theta:>+10.4f} {e.std_error:>10.4f} {e.z_score:>+8.2f} "
                f"{e.p_value:>10.4g} {tr_s:>9} {l1_s:>7} {ess_s:>8}"
            )
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class ErgmGofBin:
    category: str
    label: str
    bin_index: int
    observed: float
    sim_mean: float
    sim_sd: float
    sim_min: float
    sim_q025: float
    sim_median: float
    sim_q975: float
    sim_max: float
    z_score: float
    p_value: float


@dataclass(frozen=True, slots=True)
class ErgmGofOutput:
    nsim: int
    burn_in: int
    interval: int
    num_nodes: int
    num_edges: int
    is_directed: bool
    is_approximate: bool
    precision_note: str
    max_model_abs_t_ratio: float
    min_p_value: float
    pass_rate_05: float
    bins: list[ErgmGofBin]

    def summary_text(self) -> str:
        """Format an R `summary(gof(fit))`-style Goodness-of-Fit diagnostic table."""
        lines = [
            f"ERGM Goodness-of-Fit (nsim={self.nsim}, N={self.num_nodes}, E={self.num_edges}) | "
            f"pass_rate(p>=0.05)={self.pass_rate_05 * 100.0:.1f}% | "
            f"min_p={self.min_p_value:.4f} | max_model_|t|={self.max_model_abs_t_ratio:.3f}",
            f"{'Category':<11} {'Stat':<16} {'Obs':>9} {'SimMean':>9} "
            f"{'2.5%':>8} {'97.5%':>8} {'MC p':>8}",
            "-" * 75,
        ]
        for b in self.bins:
            lines.append(
                f"{b.category:<11} {b.label:<16} {b.observed:>9.2f} {b.sim_mean:>9.2f} "
                f"{b.sim_q025:>8.2f} {b.sim_q975:>8.2f} {b.p_value:>8.4f}"
            )
        return "\n".join(lines)


def _unpack_ergm_terms_and_theta(
    terms_or_fit: ErgmFitOutput | Sequence[str | Mapping[str, Any]],
    theta: Sequence[float] | None,
    caller: str,
) -> tuple[list[str | dict[str, Any]], list[float]]:
    from tidegraph._errors import InvalidArgumentError

    if isinstance(terms_or_fit, ErgmFitOutput):
        if not terms_or_fit.terms_spec:
            raise InvalidArgumentError(
                f"{caller}: ErgmFitOutput has empty terms_spec; pass explicit (terms, theta)"
            )
        norm_terms: list[str | dict[str, Any]] = [
            dict(t) if isinstance(t, Mapping) else str(t)
            for t in terms_or_fit.terms_spec
        ]
        eff_theta = (
            [float(v) for v in theta]
            if theta is not None
            else [float(e.theta) for e in terms_or_fit.estimates]
        )
        return norm_terms, eff_theta
    if theta is None:
        raise InvalidArgumentError(
            f"{caller} requires `theta` when passing `terms` (or pass a fitted `ErgmFitOutput`)"
        )
    norm_terms = [
        dict(t) if isinstance(t, Mapping) else str(t) for t in terms_or_fit
    ]
    return norm_terms, [float(v) for v in theta]


class GraphStatisticsMixin:
    if TYPE_CHECKING:
        _graph: NativeGraph

    def sbm_fit(
        self,
        labels: Sequence[int],
        *,
        group_count: int,
        method: Literal["analytic_mle"],
        engine: EngineName | None = None,
        cancellation: CancellationToken | None = None,
    ) -> SbmFitOutput:
        """Fit a fully observed Bernoulli SBM on a simple undirected graph.

        Supply one zero-based group per internal node ID, including isolates.
        Empty groups are allowed. A pair with no eligible dyads has probability None.
        The result has group_count * (group_count + 1) / 2 cells.
        """
        raw = self._graph.sbm_fit_json(labels, group_count, method, engine, cancellation)
        values = json.loads(raw)
        values["pairs"] = [SbmPair(**pair) for pair in values["pairs"]]
        return SbmFitOutput(**values)

    def ergm_fit(
        self,
        terms: Sequence[str | Mapping[str, Any]],
        *,
        method: Literal["mple", "mcmc_mle"],
        neg_sample_ratio: int = 0,
        bootstrap_reps: int = 0,
        max_iters: int = 50,
        tol: float = 1e-7,
        l2_penalty: float = 0.0,
        mcmc_phases: int = 6,
        mcmc_burn_in: int = 20_000,
        mcmc_samples: int = 2_048,
        mcmc_interval: int = 64,
        mcmc_chains: int = 8,
        seed: int = 42,
        engine: EngineName | None = None,
    ) -> ErgmFitOutput:
        """Fit an Exponential Random Graph Model (`ERGM`, `statistical_estimator`).

        Choose `method="mple"` or `method="mcmc_mle"`. MPLE evaluates all dyads
        by default, including during MCMC initialization. A positive ratio permits
        sampling. Covering all non-edges still yields an exact MPLE fit.
        """
        norm_terms: list[str | dict[str, Any]] = [
            dict(t) if isinstance(t, Mapping) else str(t) for t in terms
        ]
        payload: dict[str, Any] = {
            "terms": norm_terms,
            "method": method,
            "neg_sample_ratio": int(neg_sample_ratio),
            "bootstrap_reps": int(bootstrap_reps),
            "max_iters": int(max_iters),
            "tol": float(tol),
            "l2_penalty": float(l2_penalty),
            "mcmc_phases": int(mcmc_phases),
            "mcmc_burn_in": int(mcmc_burn_in),
            "mcmc_samples": int(mcmc_samples),
            "mcmc_interval": int(mcmc_interval),
            "mcmc_chains": int(mcmc_chains),
            "seed": int(seed),
        }
        raw_json = self._graph.ergm_fit_json(json.dumps(payload), engine)
        data = json.loads(raw_json)
        return ErgmFitOutput(
            method_used=str(data["method_used"]),
            is_approximate=bool(data["is_approximate"]),
            precision_note=str(data["precision_note"]),
            estimates=[
                ErgmTermResult(
                    name=str(item["name"]),
                    theta=float(item["theta"]),
                    std_error=float(item["std_error"]),
                    z_score=float(item["z_score"]),
                    p_value=float(item["p_value"]),
                    observed_stat=float(item["observed_stat"]),
                    mcmc_t_ratio=(
                        None
                        if item.get("mcmc_t_ratio") is None
                        else float(item["mcmc_t_ratio"])
                    ),
                    mcmc_lag1_autocorr=(
                        None
                        if item.get("mcmc_lag1_autocorr") is None
                        else float(item["mcmc_lag1_autocorr"])
                    ),
                    mcmc_ess=(
                        None
                        if item.get("mcmc_ess") is None
                        else float(item["mcmc_ess"])
                    ),
                )
                for item in data["estimates"]
            ],
            covariance=[float(v) for v in data["covariance"]],
            log_likelihood=float(data["log_likelihood"]),
            aic=float(data["aic"]),
            bic=float(data["bic"]),
            num_nodes=int(data["num_nodes"]),
            num_edges=int(data["num_edges"]),
            evaluated_dyads=int(data["evaluated_dyads"]),
            iterations=int(data["iterations"]),
            converged=bool(data["converged"]),
            degeneracy_warning=bool(data["degeneracy_warning"]),
            terms_spec=tuple(norm_terms),
        )

    def ergm_simulate(
        self,
        terms: ErgmFitOutput | Sequence[str | Mapping[str, Any]],
        theta: Sequence[float] | None = None,
        *,
        burn_in: int = 25_000,
        start_from_observed: bool = False,
        seed: int = 42,
        engine: EngineName | None = None,
    ) -> Graph:
        """Simulate a binary simple `Graph` from an Exponential Random Graph Model via
        Tie-No-Tie (`TNT`) Metropolis-Hastings MCMC (`statistical_estimator`).

        Accepts either `(terms, theta=[...])` or a fitted `ErgmFitOutput` directly.
        """
        norm_terms, eff_theta = _unpack_ergm_terms_and_theta(
            terms,
            theta,
            "ergm_simulate",
        )
        payload: dict[str, Any] = {
            "terms": norm_terms,
            "theta": eff_theta,
            "burn_in": int(burn_in),
            "start_from_observed": bool(start_from_observed),
            "seed": int(seed),
        }
        from tidegraph.graph.handle import Graph
        return Graph(self._graph.ergm_simulate_json(json.dumps(payload), engine))

    def ergm_gof(
        self,
        terms: ErgmFitOutput | Sequence[str | Mapping[str, Any]],
        theta: Sequence[float] | None = None,
        *,
        nsim: int = 100,
        burn_in: int = 20_000,
        interval: int = 512,
        mcmc_chains: int = 8,
        max_degree_bin: int = 16,
        max_esp_bin: int = 12,
        max_distance_bin: int = 10,
        include_distance: bool = True,
        distance_pivots: int = 0,
        start_from_observed: bool = False,
        seed: int = 42,
        engine: EngineName | None = None,
    ) -> ErgmGofOutput:
        """Run parallel Tie-No-Tie (`TNT`) Monte Carlo Goodness-of-Fit (`GOF`) diagnostics
        comparing observed model terms, degree distribution, edgewise shared partners (`ESP`),
        and geodesic shortest-path distances against `nsim` simulated ERGM networks.

        Accepts either a fitted `ErgmFitOutput` directly (`g.ergm_gof(fit, nsim=100)`) or
        explicit `(terms, theta=[...])`.
        """
        norm_terms, eff_theta = _unpack_ergm_terms_and_theta(terms, theta, "ergm_gof")
        payload: dict[str, Any] = {
            "terms": norm_terms,
            "theta": eff_theta,
            "nsim": int(nsim),
            "burn_in": int(burn_in),
            "interval": int(interval),
            "mcmc_chains": int(mcmc_chains),
            "max_degree_bin": int(max_degree_bin),
            "max_esp_bin": int(max_esp_bin),
            "max_distance_bin": int(max_distance_bin),
            "include_distance": bool(include_distance),
            "distance_pivots": int(distance_pivots),
            "start_from_observed": bool(start_from_observed),
            "seed": int(seed),
        }
        raw_json = self._graph.ergm_gof_json(json.dumps(payload), engine)
        data = json.loads(raw_json)
        return ErgmGofOutput(
            nsim=int(data["nsim"]),
            burn_in=int(data["burn_in"]),
            interval=int(data["interval"]),
            num_nodes=int(data["num_nodes"]),
            num_edges=int(data["num_edges"]),
            is_directed=bool(data["is_directed"]),
            is_approximate=bool(data["is_approximate"]),
            precision_note=str(data["precision_note"]),
            max_model_abs_t_ratio=float(data["max_model_abs_t_ratio"]),
            min_p_value=float(data["min_p_value"]),
            pass_rate_05=float(data["pass_rate_05"]),
            bins=[
                ErgmGofBin(
                    category=str(b["category"]),
                    label=str(b["label"]),
                    bin_index=int(b["bin_index"]),
                    observed=float(b["observed"]),
                    sim_mean=float(b["sim_mean"]),
                    sim_sd=float(b["sim_sd"]),
                    sim_min=float(b["sim_min"]),
                    sim_q025=float(b["sim_q025"]),
                    sim_median=float(b["sim_median"]),
                    sim_q975=float(b["sim_q975"]),
                    sim_max=float(b["sim_max"]),
                    z_score=float(b["z_score"]),
                    p_value=float(b["p_value"]),
                )
                for b in data["bins"]
            ],
        )
