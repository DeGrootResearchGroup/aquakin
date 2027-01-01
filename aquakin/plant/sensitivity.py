"""Plant steady-state and dynamic sensitivity / DGSM surface.

The derivative-based sensitivity and uncertainty-quantification layer of
:class:`~aquakin.plant.plant.Plant`, split out of ``plant.py``. Everything here
only *consumes* the public solve API (:meth:`Plant.steady_state`,
:meth:`Plant.solve`, :meth:`Plant.derivative`) plus the plant's parameter- and
state-layout helpers, so it is a thin layer on top of the flowsheet rather than
part of its assembly.

Two parallel stacks:

- **Steady state** -- :func:`steady_state_sensitivity` reads the exact output
  sensitivity at an operating point through the implicit function theorem (one
  ``dF/dy`` factorisation, reused across outputs and parameters), and
  :func:`steady_state_dgsm` screens it globally (scrambled-Sobol QMC) into the
  Sobol total-index bound :class:`SteadyStateDGSMResult`.
- **Dynamic** -- :func:`solve_sensitivity` integrates the augmented ``[y; S]``
  variational system, :func:`dynamic_sensitivity` differentiates a transient
  output through the stable adjoint (reverse) or that variational solve
  (forward), and :func:`dynamic_dgsm` screens it into :class:`DynamicDGSMResult`.

The five public entry points take the :class:`Plant` as their first argument and
are bound onto :class:`Plant` as methods (see ``plant.py``), so the public
``plant.steady_state_dgsm(...)`` API is unchanged.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.tracing import is_traced, outside_trace
from aquakin.integrate._common import DifferentiationConfig, IntegratorConfig
from aquakin.integrate._solver import check_solve_result, validate_t_eval, with_jumps
from aquakin.integrate.forward_sensitivity import parameter_scale
from aquakin.integrate.screen_inputs import (
    InputDistribution,
    draw_screen_inputs,
    transform_space_factors,
)

# The Sobol total-index aggregation kernel is shared with the reactor DGSM
# (:func:`aquakin.dgsm`); the steady-state and dynamic screens below pass a
# ``sample_mask`` and, for Gaussian inputs, an explicit ``poincare`` constant.
# Re-exported here so ``from aquakin.plant.sensitivity import _dgsm_aggregate``
# keeps working.
from aquakin.integrate.seam import (
    _dgsm_aggregate,
    _validate_dgsm_ranges,
)
from aquakin.integrate.steady import release_held_states
from aquakin.plant.biogas import per_day_factor
from aquakin.plant.calibrate import _free_ic_slots, _normalize_free_ic
from aquakin.plant.concrete import is_concrete
from aquakin.plant.design_flow import warn_far_from_design_flow
from aquakin.plant.dynamic_solve import _native_window, check_start_finite, sampled_rhs
from aquakin.plant.influent import warn_if_outside_records
from aquakin.plant.negative_check import SolveStart, check_plant_states
from aquakin.plant.phase_switches import SWITCH_TIME_ROUNDING, switches_in
from aquakin.plant.results import PlantSolution
from aquakin.plant.sensitivity_settings import PlantSensitivitySettings
from aquakin.plant.state_checks import check_solve_start
from aquakin.plant.steady_solve import _describe_state_index
from aquakin.plant.switch_constants import refuse_switch_parameters

logger = logging.getLogger(__name__)


def _params_and_wrt(plant, params, wrt) -> tuple[jnp.ndarray, list[int]]:
    """The full plant parameter vector and the flat indices of ``wrt``.

    A kinetic-only ``params`` (the model parameters without the flow setpoints
    after them) is padded with the setpoints' defaults by the same
    ``Plant._coerce_params`` every plant solve uses, so a ``wrt`` entry that
    names a flow setpoint indexes the value the solve runs at rather than
    falling off the end of the short vector.

    Parameters
    ----------
    plant : Plant
        The plant.
    params : jnp.ndarray or None
        The caller's parameter vector, full or kinetic-only; ``None`` for
        :meth:`Plant.default_parameters`.
    wrt : sequence of int or str, or None
        Flat indices or ``"<model>.<param>"`` / ``"<unit>.<setpoint>"`` names.
        ``None`` selects every entry of the vector the caller passed.

    Returns
    -------
    params_full : jnp.ndarray
        The full parameter vector, shape ``(n_params,)``.
    wrt_idx : list of int
        The flat index of each selected parameter.
    """
    params_full = plant.default_parameters() if params is None else plant._coerce_params(params)
    n_given = int(params_full.shape[0] if params is None else jnp.shape(params)[0])
    if wrt is None:
        return params_full, list(range(n_given))
    return params_full, [plant.parameter_index(w) if isinstance(w, str) else int(w) for w in wrt]


def _refuse_switches(plant, wrt_idx) -> None:
    """Refuse a dynamic derivative by a parameter that sets when a ``step()``
    switches (:func:`~aquakin.plant.switch_constants.refuse_switch_parameters`)."""
    names = plant.parameter_names()
    refuse_switch_parameters(plant, [names[i] for i in wrt_idx], "wrt")


def _resolve_screen(plant, wrt, ranges):
    """The DGSM screen's inputs: the nominal vector, indices, ranges and names.

    Shared by :func:`steady_state_dgsm` and :func:`dynamic_dgsm`. The ranges
    must be one ``[lo, hi]`` row per screened parameter, with ``hi > lo``
    (checked by the reactor DGSM's own range validation).

    Parameters
    ----------
    plant : Plant
        The plant.
    wrt : sequence of int or str, or None
        The screened parameters (``None``: all of them).
    ranges : array-like, shape ``(k, 2)``
        The sampling range of each screened parameter.

    Returns
    -------
    base : jnp.ndarray
        The plant's default parameter vector.
    wrt_idx : list of int
        The flat index of each screened parameter.
    ranges_arr : jnp.ndarray
        ``ranges`` as a ``(k, 2)`` array.
    input_names : list of str
        The screened parameters' names.

    Raises
    ------
    ValueError
        If ``ranges`` is not ``(k, 2)`` or a range has ``hi <= lo``.
    """
    base, wrt_idx = _params_and_wrt(plant, None, wrt)
    k = len(wrt_idx)
    ranges_arr = jnp.asarray(ranges, dtype=base.dtype)
    if ranges_arr.shape != (k, 2):
        raise ValueError(
            f"ranges must have shape ({k}, 2) aligned with the {k} screened "
            f"parameters; got {tuple(ranges_arr.shape)}."
        )
    names = plant.parameter_names()
    input_names = [names[i] for i in wrt_idx]
    _validate_dgsm_ranges(ranges_arr, input_names)
    return base, wrt_idx, ranges_arr, input_names


def _log_dgsm_progress(label, progress, done, total, extra=""):
    """Emit a DGSM sampling-progress record every ``progress`` samples.

    Library progress is routed through :mod:`logging` (not ``print``) so a caller
    can silence or redirect it: it is a single ``logging.INFO`` record on the
    ``aquakin.plant.sensitivity`` logger, emitted only when ``progress`` is truthy
    and ``done`` is a multiple of it (a no-op otherwise). Enable it with, e.g.,
    ``logging.basicConfig(level=logging.INFO)``.
    """
    if progress and done % progress == 0:
        logger.info("[%s] %d/%d samples%s", label, done, total, extra)


def _cond_mask(cond, cond_factor):
    """Keep-mask dropping near-singular-Jacobian samples.

    A steady-state sensitivity ``-J^{-1}(...)`` is only well-defined at a
    hyperbolic (non-marginal) operating point; near a bifurcation ``dF/dy`` becomes
    near-singular and the sensitivity blows up (finite but huge), giving the DGSM a
    heavy tail that the Monte-Carlo mean cannot resolve. This drops any sample whose
    Jacobian condition number exceeds ``cond_factor`` times the **median** over the
    sample -- i.e. that is far more ill-conditioned than the typical operating point
    -- alongside the non-finite ones. ``cond_factor=None`` keeps every sample.
    Returns a boolean ``(N,)`` mask.
    """
    import numpy as np

    cond = np.asarray(cond)
    finite = np.isfinite(cond)
    if cond_factor is None:
        return finite
    med = np.median(cond[finite]) if finite.any() else np.inf
    return finite & (cond <= cond_factor * med)


def _valid_sample_mask(cond, cond_factor, operating_point_exists):
    """Keep-mask selecting the samples that enter the steady-state DGSM aggregation.

    The single home of the operating-regime exclusion policy, otherwise re-derived
    at each call site (``convergence``, ``with_cond_factor``, ``steady_state_dgsm``).
    Combines the two exclusion criteria:

    - the near-singular-Jacobian drop (:func:`_cond_mask`, gated by ``cond_factor``),
      and
    - the **past-fold** operating-regime exclusion: a sample whose
      ``operating_point_exists`` is ``False`` folds before its parameters, so no
      operating-branch steady state exists and it is outside the viable regime.

    ``operating_point_exists`` is the raw per-sample list (``True`` / ``False`` /
    ``None`` per sample) or ``None`` when the result predates that record, in which
    case only the conditioning filter applies. Returns a boolean ``(N,)`` keep-mask
    aligned with ``cond``.
    """
    import numpy as np

    cond = np.asarray(cond)
    if operating_point_exists is None:
        operating_mask = np.ones(len(cond), dtype=bool)
    else:
        operating_mask = np.array([e is not False for e in operating_point_exists], dtype=bool)
    return _cond_mask(cond, cond_factor) & operating_mask


def _screen_inputs(inputs, kwargs, what):
    """The screen's :class:`~aquakin.InputDistribution`, taking the deprecated
    ``input_dist=`` / ``input_transforms=`` keywords out of ``kwargs``.

    Raises
    ------
    TypeError
        If the deprecated keywords are given together with ``inputs=``.
    """
    legacy = {k: kwargs.pop(k) for k in ("input_dist", "input_transforms") if k in kwargs}
    if not legacy:
        return inputs
    if inputs != InputDistribution():
        raise TypeError(
            f"{what} takes inputs= or the deprecated input_dist= / input_transforms=, not both."
        )
    kind = legacy.get("input_dist", "uniform")
    transforms = legacy.get("input_transforms")
    inputs = InputDistribution(kind, transforms=transforms if kind == "normal" else None)
    warnings.warn(
        f"{what}: input_dist= and input_transforms= are deprecated; pass "
        f"inputs=aquakin.InputDistribution({kind!r}, transforms={transforms!r}).",
        FutureWarning,
        stacklevel=3,
    )
    return inputs


def _draw_plant_screen(base, wrt_idx, ranges, inputs, n_samples, seed):
    """Draw a plant screen's sample, the Gaussian centred on the nominal values.

    Returns ``(Z, n_drawn, poincare)`` as
    :func:`~aquakin.integrate.screen_inputs.draw_screen_inputs`.
    """
    nominal = None if inputs.kind == "uniform" else np.asarray(base[jnp.asarray(wrt_idx)])
    return draw_screen_inputs(inputs, ranges[:, 0], ranges[:, 1], n_samples, seed, nominal=nominal)


def _in_transform_space(S, theta, inputs):
    """A sample's ``(m, k)`` sensitivity ``dg/dtheta`` chain-ruled to the
    transform-space ``dg/dz`` in which a Gaussian input is drawn."""
    return np.asarray(S) * transform_space_factors(theta, inputs.transforms)[None, :]


@dataclass
class SteadyStateDGSMResult:
    """Result of :meth:`Plant.steady_state_dgsm` -- a derivative-based global
    sensitivity (DGSM) screen of a plant steady state.

    For each screened parameter ``z_j`` (uniform on ``[a_j, b_j]``) and each output
    ``g_i``, the **Sobol total-index upper bound**

        S_ij^tot <= nu_ij (b_j - a_j)^2 / (pi^2 Var(g_i)),

    with ``nu_ij = E[(dg_i/dz_j)^2]`` the mean squared steady-state sensitivity over
    the Sobol sample (Lamboni, Sobol & Kucherenko 2013) -- the AD-accelerated
    analogue of a variance-based Sobol total index, here read from the
    implicit-function-theorem sensitivity (one ``dF/dy`` factorisation per sample).

    Attributes
    ----------
    input_names : list[str]
        The ``k`` screened parameters (columns of every array).
    output_names : list[str]
        The ``m`` outputs (rows of every array).
    sobol_total_bound : jnp.ndarray
        ``(m, k)`` Sobol total-index upper bound per output and parameter.
    std_error : jnp.ndarray
        ``(m, k)`` Monte-Carlo standard error of the bound (shrinks like
        ``1/sqrt(n_valid)``; the convergence indicator).
    nu : jnp.ndarray
        ``(m, k)`` mean squared sensitivity ``E[(dg_i/dz_j)^2]``.
    n_valid : jnp.ndarray
        ``(m,)`` finite samples per output -- the extreme Sobol corners where the
        perturbed steady state is non-finite are dropped per output (as
        :func:`~aquakin.dgsm` does); a near-constant output (zero variance) yields
        a ``NaN`` bound.
    output_variance : jnp.ndarray
        ``(m,)`` variance of each output over the sample.
    ranges : jnp.ndarray
        ``(k, 2)`` ``[a_j, b_j]`` screened ranges.
    n_samples : int
        Number of quasi-random points drawn (a power of two).
    seed : int
        Scrambled-Sobol seed (fixing it makes the result reproducible).
    grad_sq : jnp.ndarray
        ``(n_samples, m, k)`` per-sample squared sensitivities, retained so
        :meth:`convergence` can recompute the bound from any prefix of the sample.
    outputs : jnp.ndarray
        ``(n_samples, m)`` per-sample output values (for the running variance).
    cond : jnp.ndarray
        ``(n_samples,)`` condition number of the steady-state Jacobian at each
        sample (the near-singularity diagnostic the ``cond_factor`` filter uses).
    cond_factor : float or None
        The near-singular-Jacobian drop threshold applied (``None`` = no filter);
        see :meth:`Plant.steady_state_dgsm`. :meth:`with_cond_factor` re-applies a
        different value without re-solving.
    """

    input_names: list
    output_names: list
    sobol_total_bound: jnp.ndarray
    std_error: jnp.ndarray
    nu: jnp.ndarray
    output_variance: jnp.ndarray
    ranges: jnp.ndarray
    n_samples: int
    seed: int
    grad_sq: jnp.ndarray
    outputs: jnp.ndarray
    n_valid: jnp.ndarray
    cond: jnp.ndarray
    cond_factor: float | None = None
    # Per-sample final scaled steady-state residual ``max_i |F_i|/max(|y_i|,floor)``
    # (shape ``(N,)``). A sample whose solve did not converge carries a large
    # residual; it can be excluded as an invalid operating point, more directly
    # than by a conditioning or output-magnitude test. ``None`` on results built
    # before this was recorded. A sample solved by the forward backstop carries
    # ``NaN`` here (the forward solve reports no PTC scaled residual).
    residual: jnp.ndarray | None = None
    # Per-sample solver method from the layered solve -- ``"ptc"`` (direct),
    # ``"continuation"`` (deformed from the nominal), or ``"ptc->forward"`` (forward
    # backstop, the near-bifurcation samples a fast algebraic solve cannot tighten).
    # A Python list of length ``N``; the coverage tally is ``Counter(solve_method)``.
    # ``None`` on results built before this was recorded.
    solve_method: list | None = None
    # Per-sample convergence flag (shape ``(N,)`` bool) from the layered solve.
    # ``False`` too for a sample whose steady state failed its check (``check=False`` skips
    # it). Either still counts in the bound: leave it out by this flag if it should not.
    converged: jnp.ndarray | None = None
    # Per-sample operating-point existence (length ``N`` list of ``True`` /
    # ``False`` / ``None``): ``False`` marks a ``past_fold`` sample (the operating
    # branch folds before its parameters, so no operating-branch steady state
    # exists -- past a saddle-node bifurcation). These are **excluded** from the
    # screen (``sobol_total_bound``) as outside the viable operating regime -- the
    # physical, fold-based exclusion criterion. ``None`` on results built before
    # this was recorded.
    operating_point_exists: list | None = None
    # Per-parameter Poincare constant of the input measure, shape ``(k,)``. When
    # set (Gaussian/prior input sampling, ``InputDistribution("normal")``) the bound is
    # ``nu_ij * poincare_j / Var(g_i)`` with ``poincare_j = sigma_zj^2`` the
    # transform-space prior variance; ``None`` is the uniform default, where the
    # bound uses ``(b_j-a_j)^2/pi^2`` from ``ranges``. Consumed by ``convergence``
    # and ``with_cond_factor`` so they re-aggregate on the correct constant.
    poincare: jnp.ndarray | None = None

    def ranked(self, output=0):
        """``[(input_name, bound)]`` for one output, sorted by decreasing bound.

        ``output`` is an output name or row index.
        """
        i = self.output_names.index(output) if isinstance(output, str) else int(output)
        pairs = [
            (n, float(b)) for n, b in zip(self.input_names, self.sobol_total_bound[i], strict=True)
        ]
        return sorted(pairs, key=lambda t: t[1], reverse=True)

    def convergence(self, counts=None):
        """Running Sobol bound and Monte-Carlo standard error versus sample count.

        Recomputes the bound from the first ``k`` samples for each ``k`` in
        ``counts`` (default: powers of two up to ``n_samples``), so plotting the
        bound -- or the standard error -- against ``k`` shows the Monte-Carlo
        convergence. This is the sample-size study, run from the retained
        per-sample data (no re-solving).

        Returns
        -------
        counts : jnp.ndarray
            ``(n_counts,)`` the sample counts used.
        bound : jnp.ndarray
            ``(n_counts, m, k)`` the Sobol bound from each prefix.
        std_error : jnp.ndarray
            ``(n_counts, m, k)`` the Monte-Carlo standard error of each.
        """
        import math

        import numpy as np

        n = int(self.outputs.shape[0])
        if counts is None:
            j0 = 4
            counts = [2**j for j in range(j0, max(j0, int(math.log2(n))) + 1)]
            if not counts or counts[-1] != n:
                counts.append(n)
        rng2 = np.asarray((self.ranges[:, 1] - self.ranges[:, 0]) ** 2)  # (k,)
        pc = None if self.poincare is None else np.asarray(self.poincare)  # (k,)
        gs = np.asarray(self.grad_sq)  # (N, m, k)
        ov = np.asarray(self.outputs)  # (N, m)
        cond = np.asarray(self.cond)  # (N,)
        oe = self.operating_point_exists
        b_list, se_list = [], []
        for k in counts:
            oe_k = None if oe is None else oe[:k]
            mask = _valid_sample_mask(cond[:k], self.cond_factor, oe_k)
            bound, se, *_ = _dgsm_aggregate(gs[:k], ov[:k], rng2, sample_mask=mask, poincare=pc)
            b_list.append(bound)
            se_list.append(se)
        return (jnp.asarray(counts), jnp.asarray(np.stack(b_list)), jnp.asarray(np.stack(se_list)))

    def with_cond_factor(self, cond_factor):
        """Re-aggregate with a different near-singular-Jacobian threshold.

        Returns a new :class:`SteadyStateDGSMResult` whose bounds, standard errors
        and ``n_valid`` are recomputed from the retained per-sample data with the
        given ``cond_factor`` -- so the filter can be tuned (and the convergence
        re-read) without re-solving. See :meth:`Plant.steady_state_dgsm`.
        """
        from dataclasses import replace

        import numpy as np

        rng2 = np.asarray((self.ranges[:, 1] - self.ranges[:, 0]) ** 2)
        mask = _valid_sample_mask(self.cond, cond_factor, self.operating_point_exists)
        pc = None if self.poincare is None else np.asarray(self.poincare)
        bound, se, nu, var, n_valid = _dgsm_aggregate(
            np.asarray(self.grad_sq), np.asarray(self.outputs), rng2, sample_mask=mask, poincare=pc
        )
        return replace(
            self,
            sobol_total_bound=jnp.asarray(bound),
            std_error=jnp.asarray(se),
            nu=jnp.asarray(nu),
            output_variance=jnp.asarray(var),
            n_valid=jnp.asarray(n_valid),
            cond_factor=cond_factor,
        )


def _dynamic_value_and_jacobian(f, x, mode):
    """``(value, jacobian)`` of ``f`` at ``x`` in one primal pass.

    Reverse mode forms the value and the ``(m, k)`` Jacobian from a single
    ``jax.vjp`` (one primal solve, ``m`` transposed passes); forward mode from a
    single ``jax.linearize`` (one primal solve, ``k`` tangent pushes). ``f`` must
    already carry the adjoint matching ``mode`` (reverse: the cap-free stable
    adjoint; forward: a forward-capable adjoint).
    """
    if mode == "reverse":
        g, vjp_fn = jax.vjp(f, x)
        S = jax.vmap(lambda c: vjp_fn(c)[0])(jnp.eye(int(g.shape[0])))  # (m, k)
        return g, S
    g, jvp_fn = jax.linearize(f, x)
    S = jax.vmap(jvp_fn)(jnp.eye(int(x.shape[0]))).T  # (m, k)
    return g, S


@dataclass
class DynamicDGSMResult:
    """Result of :meth:`Plant.dynamic_dgsm` -- a derivative-based global sensitivity
    (DGSM) screen of a transient (time-window) plant output. Same Sobol
    total-index bound as the steady-state screen, but each sample's sensitivity is
    differentiated through the dynamic solve. Fields mirror
    :class:`SteadyStateDGSMResult` (without the steady-state Jacobian conditioning).
    """

    input_names: list
    output_names: list
    sobol_total_bound: jnp.ndarray
    std_error: jnp.ndarray
    nu: jnp.ndarray
    output_variance: jnp.ndarray
    ranges: jnp.ndarray
    n_samples: int
    seed: int
    grad_sq: jnp.ndarray
    outputs: jnp.ndarray
    n_valid: jnp.ndarray
    # Per-parameter Poincare constant of a Gaussian-prior screen
    # (``InputDistribution("normal")``), shape ``(k,)``; ``None`` for the uniform default,
    # whose bound uses ``ranges``. ``convergence`` re-aggregates on it.
    poincare: jnp.ndarray | None = None

    def ranked(self, output=0):
        """``[(input_name, bound)]`` for one output, sorted by decreasing bound."""
        i = self.output_names.index(output) if isinstance(output, str) else int(output)
        pairs = [
            (n, float(b)) for n, b in zip(self.input_names, self.sobol_total_bound[i], strict=True)
        ]
        return sorted(pairs, key=lambda t: t[1], reverse=True)

    def convergence(self, counts=None):
        """Running Sobol bound and Monte-Carlo standard error versus sample count,
        recomputed from the retained per-sample data (no re-solving).
        """
        import math

        import numpy as np

        n = int(self.outputs.shape[0])
        if counts is None:
            j0 = 4
            counts = [2**j for j in range(j0, max(j0, int(math.log2(n))) + 1)]
            if not counts or counts[-1] != n:
                counts.append(n)
        rng2 = np.asarray((self.ranges[:, 1] - self.ranges[:, 0]) ** 2)
        pc = None if self.poincare is None else np.asarray(self.poincare)
        gs = np.asarray(self.grad_sq)
        ov = np.asarray(self.outputs)
        b_list, se_list = [], []
        for k in counts:
            bound, se, *_ = _dgsm_aggregate(gs[:k], ov[:k], rng2, poincare=pc)
            b_list.append(bound)
            se_list.append(se)
        return (jnp.asarray(counts), jnp.asarray(np.stack(b_list)), jnp.asarray(np.stack(se_list)))


def _parse_operating(self, operating):
    """Validate operating-condition sensitivity specs into ``op_meta``.

    Each spec is one of

    * ``{"kind": "influent_flow", "port": p}`` -- a differentiable
      multiplicative scale (nominal ``1.0``) on that influent's flow, or
    * ``{"kind": "influent_concentration", "port": p, "species": s}`` -- a
      scale on one species' influent load.

    Returns a list of ``(port, is_flow, species_idx, n_species)`` tuples, one
    per operating parameter, in the order given.
    """
    op_meta = []
    for spec in operating or []:
        port = spec["port"]
        if port not in self.influents:
            raise KeyError(
                f"operating influent port {port!r} is not an influent of this "
                f"plant; have {sorted(self.influents)}."
            )
        net = self.influents[port].model
        kind = spec.get("kind")
        if kind == "influent_flow":
            op_meta.append((port, True, -1, int(net.n_species)))
        elif kind == "influent_concentration":
            sp = spec["species"]
            if sp not in net.species_index:
                raise KeyError(
                    f"operating species {sp!r} is not in the influent model for port {port!r}."
                )
            op_meta.append((port, False, int(net.species_index[sp]), int(net.n_species)))
        else:
            raise ValueError(
                f"operating spec 'kind' must be 'influent_flow' or "
                f"'influent_concentration'; got {kind!r}."
            )
    return op_meta


def steady_state_sensitivity(
    plant,
    params: jnp.ndarray | None = None,
    y0: jnp.ndarray | None = None,
    *,
    state: jnp.ndarray | None = None,
    output_fn: Callable | None = None,
    wrt: Sequence | None = None,
    operating: Sequence | None = None,
    mode: str = "auto",
    elasticity: bool = False,
    return_jacobian: bool = False,
    **steady_kwargs,
) -> jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray]:
    """Exact steady-state output sensitivities via the implicit function theorem.

    Solves the plant to steady state once, then returns ``d(output)/d(params)``
    directly from the right-hand-side Jacobians -- no time integration and no
    differentiation through the solve. A single steady-state solve and a single
    ``dF/dy`` factorisation are reused for every output and parameter, so this
    is far cheaper than ``jacfwd``/``jacrev`` through :meth:`steady_state`
    (which re-solves per call).

    The two AD directions are the two ways to read the same sensitivity:
    forward mode (one solve per parameter, all outputs follow) is efficient
    when the outputs outnumber the parameters; reverse mode (one transposed
    solve plus a vector--Jacobian product per output, all parameters follow) is
    efficient when the parameters outnumber the outputs.

    Parameters
    ----------
    params : jnp.ndarray, optional
        Plant parameters (defaults to :meth:`default_parameters`). A
        kinetic-only vector is padded with the flow setpoints' defaults, as
        :meth:`steady_state` pads it, so ``wrt`` may name a flow setpoint.
    y0 : jnp.ndarray, optional
        Warm start for the steady-state solve.
    state : jnp.ndarray, optional
        A pre-solved steady state to evaluate the sensitivity at, skipping the
        internal solve. Use this when the operating point is already known (e.g.
        a warm-start steady state) and to read the sensitivity in several ways
        without re-solving each time. Must satisfy ``F(state, params) = 0``.
    output_fn : callable, optional
        Maps the flat plant state ``(total_state_size,)`` to a length-``m``
        vector of scalar outputs. It is given the state alone, so what the
        output reads of a parameter itself (a pumped flow) is not in the
        derivative. Defaults to the identity (the full state, so
        the result is the ``(n_states, n_params)`` sensitivity ``dy*/dtheta``).
    wrt : sequence of int or str, optional
        The parameters to differentiate with respect to -- flat indices or
        ``"<model>.<param>"`` names (resolved by :meth:`parameter_index`).
        Defaults to every entry of ``params``. Restricting to a subset of
        ``k`` parameters makes **forward** mode cost ``k`` solves (one per
        chosen parameter) rather than ``n_params``; reverse mode returns all
        parameters from the per-output solve regardless and simply selects
        this subset.
    mode : {"auto", "forward", "reverse"}
        AD direction. ``"auto"`` picks ``"forward"`` when the number of selected
        parameters ``<= m`` and ``"reverse"`` otherwise. Both give the same exact
        sensitivity.
    elasticity : bool
        If ``True`` return the dimensionless elasticity
        ``(dg/dtheta)(theta/g)`` instead of the raw derivative.
    return_jacobian : bool
        If ``True`` also return the steady-state Jacobian ``dF/dy`` (so a
        caller can assess its conditioning without recomputing it, as
        :meth:`steady_state_dgsm` does to flag near-singular operating points).
        It is singular where a state is held (see *Notes*), whose row is zero.
    **steady_kwargs
        Forwarded to :meth:`steady_state` (e.g. ``max_iter``, ``check_washout``).

    Returns
    -------
    jnp.ndarray or tuple[jnp.ndarray, jnp.ndarray]
        ``(m, k)`` sensitivity of the ``m`` outputs to the ``k`` selected
        parameters (``k == n_params`` when ``wrt`` is ``None``); with
        ``return_jacobian=True``, the pair ``(sensitivity, dF/dy)``.

    Raises
    ------
    ValueError
        If ``mode`` is not one of the three, or if a concrete ``params`` or
        ``state`` holds a NaN or an infinity (without ``state``,
        :meth:`steady_state` refuses a non-finite ``params`` or ``y0``).

    Notes
    -----
    Exact when the steady Jacobian ``dF/dy`` is full rank (true for the shipped
    models at their operating point; see :func:`solve_steady_state`).

    A state whose rate is zero whatever the other states do is held: nothing at
    the steady state sets it (the concentrations in a storage tank that is full
    and bypassing). It is taken as fixed, as the gradient of :meth:`steady_state`
    takes it, so the derivatives of the rest of the plant are right and its own is
    given as 0. That is wrong for a state that changed on the way there (a tank
    that filled holds what it was fed), so a warning names the held states the
    outputs read.
    """
    plant = plant._solution_plant()  # the plant as it stands, compiled
    params, wrt_list = _params_and_wrt(plant, params, wrt)
    if state is not None:
        # No solve runs to refuse a non-finite start, so refuse it here, as
        # the solve would (a NaN gives NaN sensitivities otherwise).
        check_start_finite(plant, params, jnp.asarray(state), state_label="state")
        y_star = jax.lax.stop_gradient(jnp.asarray(state))
    else:
        y_star = jax.lax.stop_gradient(plant.steady_state(params, y0=y0, **steady_kwargs).state)

    # The output enters the IFT only through its value and its Jacobian at the
    # steady state, so both are taken here and passed to the compiled kernel as
    # arrays: the kernel never sees ``output_fn``, and a new callable per call
    # (a fresh lambda) reuses the same compiled program.
    out_fn = output_fn if output_fn is not None else (lambda y: y)
    g0 = jnp.atleast_1d(out_fn(y_star))
    G = jax.jacfwd(out_fn)(y_star)  # (m, n) or (n,)
    if G.ndim == 1:
        G = G[None, :]  # scalar output -> (1, n)
    m = G.shape[0]
    wrt_idx = jnp.asarray(wrt_list, dtype=int)
    n_wrt = int(wrt_idx.shape[0])

    # Operating-condition inputs (the influent scales, nominal 1.0): their IFT
    # columns are appended after the kinetic-parameter columns, through the
    # same ``design`` override the steady-state solve uses.
    op_meta = tuple(plant._parse_operating(operating))
    n_op = len(op_meta)
    chosen = ("forward" if (n_wrt + n_op) <= m else "reverse") if mode == "auto" else mode
    if chosen not in ("forward", "reverse"):
        raise ValueError(f"mode must be 'auto', 'forward', or 'reverse'; got {mode!r}.")
    if n_op:
        plant._build_state_layout()
        plant._build_parameter_layout()

    kernel = _steady_sensitivity_kernel(plant, chosen, op_meta, bool(elasticity))
    dgdth, J_y, held = kernel(y_star, params, G, g0, wrt_idx)
    _warn_held_states_read(plant, _held_states_read(G, held), "steady_state_sensitivity")
    if return_jacobian:
        return dgdth, J_y
    return dgdth


def _held_states_read(G, held) -> jnp.ndarray:
    """The mask, shape ``(n,)``, of the ``held`` states that the outputs of
    Jacobian ``G``, shape ``(m, n)``, read."""
    return held & (G != 0.0).any(axis=0)


def _warn_held_states_read(plant, read, what: str) -> None:
    """Name the held states that the outputs of the analysis ``what`` read.

    Their part in the sensitivity is 0 because nothing at the steady state sets
    them, which a reader would take for a computed zero. Silent under a trace,
    where ``read`` has no value: a caller that jits the sensitivity returns the
    mask from its program and warns itself.

    Parameters
    ----------
    plant : Plant
    read : array
        The mask of :func:`_held_states_read`.
    what : str
        The analysis, as the message names it.
    """
    if is_traced(read):
        return
    at = np.flatnonzero(np.asarray(read))
    if not at.size:
        return
    shown = ", ".join(f"'{_describe_state_index(plant, int(i))}'" for i in at[:5])
    more = f" and {at.size - 5} more" if at.size > 5 else ""
    warnings.warn(
        f"{what}: the outputs read {shown}{more}, which nothing at the steady state sets "
        "(as in a full storage tank, which takes in no feed). Its part of the sensitivity "
        "is given as 0. That is right where it kept its starting value, and wrong where it "
        "changed on the way, as in a tank that filled: a central finite difference of a "
        "long solve from the plant's start gives it then.",
        UserWarning,
        stacklevel=3,
    )


def _steady_sensitivity_kernel(plant, chosen: str, op_meta: tuple, elasticity: bool):
    """The compiled IFT step of :func:`steady_state_sensitivity`, cached on the plant.

    Run eagerly, the plant-RHS ``jacfwd``, the linear solve and the
    ``vjp`` / ``vmap`` are traced and compiled afresh on every call (about 15 s
    on BSM2 for about 0.01 s of work). The jitted kernel is kept in
    ``plant._solve_cache`` under the ``"jit"`` store, so a repeat call -- a
    figure regenerated, a DGSM sample, a calibration step -- reuses it, and a
    condition or structure change drops it with the other compiled solves.
    Array shapes (outputs, selected parameters) are left to ``jax.jit``'s own
    per-shape cache, so the key holds only the trace-time choices.

    Parameters
    ----------
    plant : Plant
        The plant whose right-hand side is differentiated.
    chosen : {"forward", "reverse"}
        The AD direction.
    op_meta : tuple
        The parsed operating-condition specs (``plant._parse_operating``).
    elasticity : bool
        Whether to scale the result to the dimensionless elasticity.

    Returns
    -------
    callable
        ``kernel(y_star, params, G, g0, wrt_idx) -> (dgdth, J_y, held)``: the
        ``(m, k)`` sensitivity, the steady-state Jacobian ``dF/dy`` and the
        ``(n,)`` mask of held states (:func:`release_held_states`).
    """
    key = ("steady_state_sensitivity", chosen, op_meta, elasticity, plant._recycle.cache_flags())
    return plant._solve_cache.built(
        "jit", key, lambda: jax.jit(_steady_sensitivity_ift(plant, chosen, op_meta, elasticity))
    )


def _steady_sensitivity_ift(plant, chosen: str, op_meta: tuple, elasticity: bool):
    """The IFT sensitivity at a steady state, as a function of arrays only.

    Parameters
    ----------
    plant : Plant
        The plant whose right-hand side is differentiated.
    chosen : {"forward", "reverse"}
        The AD direction.
    op_meta : tuple
        The parsed operating-condition specs.
    elasticity : bool
        Whether to scale the result to the dimensionless elasticity.

    Returns
    -------
    callable
        ``ift(y_star, params, G, g0, wrt_idx) -> (dgdth, J_y, held)``, see
        :func:`_steady_sensitivity_kernel`.
    """
    n_op = len(op_meta)

    def F(y, p):
        return plant.derivative(y, params=p)

    def ift(y_star, params, G, g0, wrt_idx):
        J_y = jax.jacfwd(lambda y: F(y, params))(y_star)
        # A held state keeps its value, as in the gradient of ``steady_state``: its
        # row says ``dy_i = 0``. Its own zero row would make the whole solve NaN.
        J, held = release_held_states(J_y, F(y_star, params))

        def state_tangents(dF):  # the (n, k) dy that the forcings dF, (n, k), give
            return jnp.linalg.solve(J, -jnp.where(held[:, None], 0.0, dF))

        def adjoint(g_i):  # of one output, (n,)
            return jnp.where(held, 0.0, jnp.linalg.solve(J.T, -g_i))

        if chosen == "forward":
            # Differentiate only the selected parameters: k forward passes, not
            # n_params. (k == n_params when wrt is None.)
            def F_sub(theta_sub):
                return F(y_star, params.at[wrt_idx].set(theta_sub))

            J_theta = jax.jacfwd(F_sub)(params[wrt_idx])  # (n, n_wrt)
            dgdth = G @ state_tangents(J_theta)  # (m, n_wrt)
        else:
            # Each output's adjoint returns the sensitivity to every parameter;
            # select the requested subset afterwards.
            _, vjp_F = jax.vjp(lambda p: F(y_star, p), params)

            def _row(g_i):
                return vjp_F(adjoint(g_i))[0][wrt_idx]  # (n_wrt,)

            dgdth = jax.vmap(_row)(G)  # (m, n_wrt)

        # Append the operating-condition columns: the same IFT, with
        # ``dF/d(scale)`` taken through the influent ``design`` override, in
        # the chosen AD direction. The constant influent is sampled at ``t=0``
        # (the derivative's evaluation time).
        if n_op:
            t0 = jnp.asarray(0.0)
            op0 = jnp.ones(n_op)

            def F_op(op_vals):
                return plant._rhs(t0, y_star, params, design=operating_design(op_meta, op_vals))

            if chosen == "forward":
                J_op = jax.jacfwd(F_op)(op0)  # (n, n_op)
                dg_op = G @ state_tangents(J_op)  # (m, n_op)
            else:
                _, vjp_op = jax.vjp(F_op, op0)
                dg_op = jax.vmap(lambda g_i: vjp_op(adjoint(g_i))[0])(G)
            dgdth = jnp.concatenate([dgdth, dg_op], axis=1)  # (m, n_wrt+n_op)

        if elasticity:
            theta = params[wrt_idx]
            theta_all = jnp.concatenate([theta, jnp.ones(n_op)]) if n_op else theta
            dgdth = dgdth * (theta_all[None, :] / g0[:, None])
        return dgdth, J_y, held

    return ift


def steady_state_dgsm(
    plant,
    ranges,
    *,
    output_fn: Callable,
    output_names: Sequence | None = None,
    wrt: Sequence | None = None,
    y0: jnp.ndarray | None = None,
    n_samples: int = 256,
    seed: int = 0,
    mode: str = "auto",
    cond_factor: float | None = None,
    inputs: InputDistribution = InputDistribution(),
    continuation: bool = True,
    progress: int | None = None,
    **steady_kwargs,
) -> SteadyStateDGSMResult:
    """Derivative-based global sensitivity (DGSM) of the plant steady state.

    Samples the screened parameters over their ranges (scrambled-Sobol QMC),
    solves the steady state at each sample, and reads each output's sensitivity
    to those parameters through the implicit-function-theorem helper
    (:meth:`steady_state_sensitivity`) -- reusing **one** ``dF/dy``
    factorisation per sample. That makes it markedly cheaper than a generic
    :func:`~aquakin.dgsm` over ``steady_state`` (whose ``jacfwd``/``jacrev``
    recompute the steady-state structure for every input tangent / output).
    Aggregates to the Sobol total-index upper bound per (output, parameter); the
    retained per-sample data lets :meth:`SteadyStateDGSMResult.convergence`
    report the sample-size study without re-solving.

    Parameters
    ----------
    ranges : array-like, shape ``(k, 2)``
        ``[a_j, b_j]`` sampling range for each screened parameter, aligned with
        ``wrt``. For uniform ``inputs`` (default) the parameters are sampled
        uniformly within. For ``InputDistribution("normal")`` the range is read as the
        ``+/-2 sigma`` band of the input's prior *in its calibration-transform
        space*, i.e. ``[a_j, b_j] = [t^{-1}(m_j - 2 sigma_j), t^{-1}(m_j +
        2 sigma_j)]``, so ``m_j = t(nominal_j)`` and ``sigma_j = (t(b_j) -
        t(a_j))/4`` with ``t`` the parameter's transform.
    output_fn : callable
        Maps the flat plant state to a length-``m`` vector of scalar outputs.
    output_names : sequence of str, optional
        Names for the ``m`` outputs (default ``"output0"`` ...).
    wrt : sequence of int or str, optional
        The screened parameters -- flat indices or ``"<model>.<param>"``
        names (default: all parameters; usually pass an explicit subset).
    y0 : jnp.ndarray, optional
        Warm start for each steady-state solve.
    n_samples : int, optional
        Sobol points (rounded to a power of two). Increase until
        :meth:`SteadyStateDGSMResult.convergence` flattens.
    seed : int, optional
        Scrambled-Sobol seed (fixing it makes the screen reproducible).
    mode : {"auto", "forward", "reverse"}, optional
        AD direction for the per-sample sensitivity (passed to
        :meth:`steady_state_sensitivity`). ``"auto"`` is reverse for the usual
        many-parameter / few-output screen.
    cond_factor : float, optional
        Drop any sample whose steady-state Jacobian ``dF/dy`` is more than
        ``cond_factor`` times as ill-conditioned as the sample median -- a
        near-singular (near-bifurcation) operating point, where the sensitivity
        is not well-defined and would give the DGSM a heavy tail. ``None``
        (default) keeps every sample (then the bounds match :func:`~aquakin.dgsm`
        exactly). A value around ``1e2`` removes the marginal-stability outliers
        of a stiff plant; the dropped count is reported in ``n_valid``.
    inputs : InputDistribution, optional
        How the parameters are drawn (see :class:`~aquakin.InputDistribution`):
        uniform over ``ranges`` (default), or from each parameter's Gaussian
        prior in its calibration-transform space, centred on the transform of
        its nominal value in the parameter vector, with the sensitivity read in
        that space and the bound carrying the Gaussian Poincare constant. Its
        ``transforms`` are aligned with ``wrt``. The ``input_dist=`` and
        ``input_transforms=`` keywords are deprecated spellings of it.
    progress : int, optional
        If set, emit a ``logging.INFO`` progress record every ``progress``
        samples (on the ``aquakin.plant.sensitivity`` logger). It is silent
        unless the caller enables INFO logging, e.g.
        ``logging.basicConfig(level=logging.INFO)``.
    **steady_kwargs
        Forwarded to :meth:`steady_state` (e.g. ``max_iter``, ``check_washout``).

    Returns
    -------
    SteadyStateDGSMResult
        The ``(m, k)`` Sobol total-index bounds, standard errors, and the
        retained per-sample data.
    """
    inputs = _screen_inputs(inputs, steady_kwargs, "steady_state_dgsm")
    base, wrt_idx, ranges_arr, input_names = _resolve_screen(plant, wrt, ranges)
    lo, hi = ranges_arr[:, 0], ranges_arr[:, 1]
    wrt_j = jnp.asarray(wrt_idx)

    # The steady-state solve uses the LAYERED fallback (direct PTC ->
    # parameter continuation from the nominal -> forward integration), which is
    # eager Python control flow and so cannot run inside a jit (under a trace
    # the fallback branches are skipped and only the un-converged direct PTC
    # result survives). The nominal steady state is solved once as the
    # continuation known point -- and as a better per-sample warm start than the
    # cold default. Only the implicit-function-theorem sensitivity at the found
    # state is jitted (compiled once, reused across samples).
    known = None
    if continuation:
        nom = plant.steady_state(base, y0=y0, **steady_kwargs)
        known = (base, nom.state)
        if y0 is None:
            y0 = nom.state

    @jax.jit
    def _sens_at(p, ss):
        S, J_y = plant.steady_state_sensitivity(
            p, state=ss, output_fn=output_fn, wrt=wrt_idx, mode=mode, return_jacobian=True
        )  # (m, k), (n, n)
        # A held state's zero row says nothing of how well the others are set.
        J, held = release_held_states(J_y, plant.derivative(ss, params=p))
        G = jnp.atleast_2d(jax.jacfwd(output_fn)(ss))
        read = _held_states_read(G, held)
        return jnp.atleast_1d(output_fn(ss)), S, jnp.linalg.cond(J), read

    Z, n_drawn, poincare_const = _draw_plant_screen(
        base, wrt_idx, ranges_arr, inputs, n_samples, seed
    )
    outs, grads, conds, resids, smethods, sconv, sexist = ([], [], [], [], [], [], [])
    held_read = np.zeros(1, dtype=bool)  # held states the outputs read, in any sample
    for i in range(n_drawn):
        p = base.at[wrt_j].set(jnp.asarray(Z[i]))
        ssr = plant.steady_state(p, y0=y0, continuation_from=known, **steady_kwargs)
        o, S, c, read = _sens_at(p, ssr.state)
        held_read = held_read | np.asarray(read)
        S = np.asarray(S)
        if poincare_const is not None:
            S = _in_transform_space(S, Z[i], inputs)
        outs.append(np.asarray(o))
        grads.append(S)
        conds.append(float(c))
        resids.append(float(ssr.residual) if ssr.residual is not None else float("nan"))
        smethods.append(ssr.method)
        sconv.append(bool(ssr.converged))
        sexist.append(ssr.operating_point_exists)  # True / False / None
        _log_dgsm_progress("steady_state_dgsm", progress, i + 1, n_drawn, f" (last: {ssr.method})")

    _warn_held_states_read(plant, held_read, "steady_state_dgsm")

    outputs = np.stack(outs)  # (N, m)
    grad_sq = np.stack(grads) ** 2  # (N, m, k)
    cond = np.asarray(conds)  # (N,)
    residual = np.asarray(resids)  # (N,) final scaled residual
    rng2 = np.asarray((hi - lo) ** 2)  # (k,)
    # Keep-mask: drop, per output, any non-finite sample, plus (if cond_factor is
    # set) any near-singular-Jacobian operating point where the sensitivity blows
    # up, plus the past-fold (non-operating) samples. See _valid_sample_mask.
    sample_mask = _valid_sample_mask(cond, cond_factor, sexist)
    bound, std_error, nu, var, n_valid = _dgsm_aggregate(
        grad_sq, outputs, rng2, sample_mask=sample_mask, poincare=poincare_const
    )

    m = int(outputs.shape[1])
    if output_names is None:
        output_names = [f"output{i}" for i in range(m)]
    return SteadyStateDGSMResult(
        input_names=input_names,
        output_names=list(output_names),
        sobol_total_bound=jnp.asarray(bound),
        std_error=jnp.asarray(std_error),
        nu=jnp.asarray(nu),
        output_variance=jnp.asarray(var),
        ranges=ranges_arr,
        n_samples=int(n_drawn),
        seed=int(seed),
        grad_sq=jnp.asarray(grad_sq),
        outputs=jnp.asarray(outputs),
        n_valid=jnp.asarray(n_valid),
        cond=jnp.asarray(cond),
        cond_factor=cond_factor,
        residual=jnp.asarray(residual),
        solve_method=smethods,
        converged=jnp.asarray(sconv),
        operating_point_exists=sexist,
        poincare=(None if poincare_const is None else jnp.asarray(poincare_const)),
    )


def solve_sensitivity(
    plant,
    params,
    wrt,
    *,
    operating=None,
    wrt_initial=None,
    t_span,
    t_eval=None,
    y0=None,
    settings: PlantSensitivitySettings = PlantSensitivitySettings(),
    time_unit: str | None = None,
    return_stats: bool = False,
):
    """Stable forward (variational) sensitivity ``dy/dtheta`` of the plant.

    Integrates the state ``y`` together with its sensitivity ``S = dy/dtheta``,
    which obeys the variational equation ``dS/dt = J S + f_theta``, with the step
    controller's error norm bounding ``S`` directly, so the sensitivity stays
    finite over long horizons where ``jacfwd`` through the stiff plant solve goes
    non-finite. This is the plant counterpart of the reactors'
    ``solve_sensitivity`` -- the forward-mode sensitivity tool the dynamic plant
    lacked. Both correctors use the plant's cached recycle / flow maps and a
    Kvaerno3 ESDIRK; they differ in how each implicit stage is solved:

    - ``"staggered"`` (default): the lean forward-only integrator
      (:func:`~aquakin.integrate.forward_solve.staggered_sensitivity_solve`).
      Each stage converges the state by an Anderson-accelerated simplified
      Newton iteration on ``I - gamma.dt.J`` (``J`` colored, since it only steers
      the iteration), then solves the
      sensitivity stage -- linear in ``S`` -- with the same factorization and an
      exact Jacobian-vector product per parameter. No second derivatives, so
      each parameter adds only Jacobian-vector products to a step, and its step
      controller caps the step growth by the Newton contraction rate. The result
      is not differentiable (it is a ``lax.while_loop``), and ``params`` /
      ``y0`` must be concrete.
    - ``"simultaneous"``: the ``diffrax`` augmented ``[y; S]`` solve with the
      decoupled Newton root finder and, for more than one parameter, the
      block-arrow :class:`~aquakin.integrate._simultaneous_corrector.SimultaneousCorrector`
      (factor ``D = I - gamma.dt.J`` once per step, reuse it across the columns).
      Its root finder differentiates the augmented right-hand side, which costs
      about ``n * k`` second-order Jacobian-vector products per Jacobian, and it
      has no convergence-aware step limiter, so it is much slower; it remains
      for its differentiability and as an independent check of the staggered
      result.

    The two agree to the solver tolerance. Their error norms differ in one
    respect: the staggered corrector bounds the state and every sensitivity
    column separately (the CVODES norm), while the simultaneous corrector bounds
    one RMS norm over the whole augmented vector.

    The compiled solve is cached on the plant, keyed by the static structure
    (the correctors, the ``wrt`` indices, the ``operating`` specs, the
    ``wrt_initial`` slots, the ``t_eval`` shape, and the ``factormax``,
    ``dtmax``, ``max_steps`` and ``sens_error_control`` of ``settings``); the parameter
    values, ``y0``, the ``t_span`` endpoints, the ``t_eval`` values, the
    tolerances and the parameter scales are runtime arguments, so repeated calls compile once
    (with an SBR, once per number of phase switches in the window, each of which is
    crossed in a step of its own).

    Parameters
    ----------
    params : jnp.ndarray
        Plant parameter vector.
    wrt : sequence of str or int
        The sensitivity parameters, as ``"<model>.<param>"`` kinetic names,
        ``"<unit>.<setting>"`` operating-parameter names (a pump flow, a kLa, a
        dose, a controller setpoint) or flat indices. The recycle and flow maps
        are built once from ``params`` and held fixed through the solve, so their
        own dependence on a parameter is not differentiated: exact for kinetic
        parameters and for settings that set no flow. A flow or a split fraction
        inside a recycle loop has matched a finite difference on the loops tried
        (recycles through stateful tanks); check one in a new topology against a
        finite difference before relying on it.
    operating : sequence of dict, optional
        Operating-parameter sensitivities computed alongside ``wrt``, each a
        differentiable multiplicative scale on an influent (nominal 1.0, so
        the sensitivity is ``d output / d(scale)`` at the recorded influent).
        Each spec is ``{"kind": "influent_flow", "port": p}`` (scale that
        influent's flow) or ``{"kind": "influent_concentration", "port": p,
        "species": s}`` (scale that species' load). They append columns to
        ``S`` after the ``wrt`` columns, in order. Exact through the
        variational solve -- the cached recycle/flow maps are
        influent-independent, so no term is dropped (unlike a flow setpoint).
    wrt_initial : sequence of str or tuple, optional
        Initial states to differentiate with respect to, as ``"unit.species"``
        names or ``(unit, species)`` pairs on concentration units (the slots
        ``free_ic`` names in :meth:`calibrate`). Each appends a column
        ``dy / dy0_i`` after the ``wrt`` and ``operating`` columns: it starts
        from the unit vector of its slot and follows ``dS/dt = J S``, so the
        same solve gives the sensitivity to an uncertain initial pool (a
        tank's starting biomass) alongside the parameters'.
    t_span : tuple of float
        ``(t0, t1)`` integration interval, in the plant's time unit unless
        ``time_unit`` is given.
    t_eval : jnp.ndarray, optional
        Times to record, in the same unit as ``t_span``. ``None`` records the
        endpoint only.
    y0 : jnp.ndarray, optional
        Initial state (defaults to :meth:`initial_state`); warm-start a stiff
        plant.
    settings : PlantSensitivitySettings, optional
        The tolerances (``rtol``, ``atol``, ``sens_rtol``, ``param_scale``), the
        step settings
        (``sens_error_control``, ``factormax``, ``dtmax``, ``max_steps``) and
        the per-stage implicit solve (``corrector``, see above); see
        :class:`~aquakin.plant.PlantSensitivitySettings`.
    time_unit : str, optional
        The unit ``t_span`` / ``t_eval`` are in (``"s"``/``"min"``/``"h"``/
        ``"d"``), as for :meth:`solve`. Default ``None`` uses the plant's time
        unit. When given, the times are converted to the plant's unit for the
        solve and the returned ``ts`` are reported back in ``time_unit``;
        ``settings.dtmax`` stays in the plant's unit, and a ``UserWarning``
        says so when both are set. ``S`` is a derivative of the state, so the
        unit changes neither ``ys`` nor ``S``.
    return_stats : bool
        If ``True``, also return the step counts: a
        :class:`~aquakin.integrate.forward_solve.SolveStats` (attempted /
        accepted / non-converged / error-rejected steps) for the staggered
        corrector, ``None`` for the simultaneous one.

    Returns
    -------
    ts : jnp.ndarray
        Save times, shape ``(n_t,)``, in ``time_unit`` when one is given.
    ys : jnp.ndarray
        State trajectory, shape ``(n_t, ndof)`` (split with
        :meth:`states_by_unit`).
    S : jnp.ndarray
        Sensitivity, shape ``(n_t, ndof, k)``: ``dy/dtheta`` for the ``wrt``
        and ``operating`` parameters, then ``dy/dy0`` for the ``wrt_initial``
        states.
    stats : SolveStats or None
        Only when ``return_stats=True``.

    Raises
    ------
    ValueError
        If ``params`` or ``y0`` holds a NaN or an infinity (each entry is
        named, as :meth:`solve` names it), if ``t_eval`` is not 1-D, lies
        outside ``t_span`` or is not strictly ascending, or if
        ``settings.param_scale`` is not positive and finite, or not one value or
        one per ``wrt`` parameter.
    TypeError
        If ``corrector="staggered"`` is given traced ``params`` or ``y0``.

    Notes
    -----
    The block-arrow ``SimultaneousCorrector`` exploits the augmented system's
    structure (each sensitivity column couples only to ``y``); it is specific
    to this ``[y; S]`` solve and does not apply to the single-state forward /
    adjoint solves, whose per-step lever is the colored Jacobian.
    """
    from aquakin.integrate._common import friendly_solve_errors

    corrector = settings.corrector
    plant = plant._solution_plant()  # the plant as it stands, compiled
    plant._build_state_layout()
    plant._build_parameter_layout()
    params_full, free_list = _params_and_wrt(plant, params, wrt)
    check_solve_start(plant, params_full)  # the solve reads traced parameters
    _refuse_switches(plant, free_list)
    y0 = plant.initial_state() if y0 is None else jnp.asarray(y0)
    check_start_finite(plant, params_full, y0)
    if corrector == "staggered" and (is_traced(params_full) or is_traced(y0)):
        raise TypeError(
            "solve_sensitivity(corrector='staggered') needs concrete params / y0: "
            "it is a forward-only integrator and cannot be traced or "
            "differentiated. Pass settings=aquakin.plant.PlantSensitivitySettings("
            "corrector='simultaneous') for a differentiable sensitivity."
        )
    free_idx = tuple(free_list)
    t0, t1, t_eval, time_factor = _native_window(plant, t_span, t_eval, time_unit, settings.dtmax)
    if t_eval is not None:
        validate_t_eval(t_eval, t0, t1)
    warn_if_outside_records(plant.influents, t0, t1, plant.time_unit)
    warn_far_from_design_flow(plant, t0, t1)
    with outside_trace():  # read by the checks inside a caller's trace too
        t0a = jnp.asarray(t0)

    # Cached recycle / flow maps (state-invariant for fixed-pump plants): run
    # the same one-time concrete check plant.solve does; the compiled solve then
    # builds the maps once per solve and reuses them per RHS, so the
    # sensitivity right-hand side does not re-resolve the recycle every call.
    if is_concrete(plant, params_full, y0):
        with outside_trace():
            plant._recycle._refuse_closed_loops(t0a, params_full, plant._split_state(y0))
            if plant._recycle._recycle_map_constant is None:
                plant._recycle._check_recycle_map_constant(t0a, y0, params_full)
            if plant._recycle._flow_map_constant is None:
                plant._recycle._check_flow_map_constant(t0a, y0, params_full)

    columns, theta_aug = _SensitivityColumns.build(
        plant, params_full, free_idx, operating, wrt_initial
    )
    tol = _Tolerances.resolve(plant, y0, columns.scales(theta_aug, settings.param_scale), settings)
    te = jnp.asarray([t1]) if t_eval is None else jnp.asarray(t_eval)
    # The Jacobian of the staggered corrector only steers its Newton iterations,
    # so the colored one is used whenever its start-state guard passes (dense
    # otherwise -- slower, never less accurate).
    root_finder = (
        plant._colored.forward_root_finder(t0, y0, params_full, settings.rtol, tol.atol)
        if corrector == "staggered"
        else None
    )
    key = (
        "solve_sensitivity",
        corrector,
        columns,
        tuple(te.shape),
        root_finder is not None,
        plant._recycle._recycle_map_constant,
        plant._recycle._flow_map_constant,
        settings.factormax,
        settings.dtmax,
        settings.max_steps,
        settings.sens_error_control,
    )
    jitted = plant._solve_cache.built(
        "jit",
        key,
        lambda: _build_sensitivity_solve(
            plant,
            corrector,
            columns,
            root_finder,
            factormax=settings.factormax,
            dtmax=settings.dtmax,
            max_steps=settings.max_steps,
            sens_error_control=settings.sens_error_control,
        ),
    )
    with friendly_solve_errors(what="plant sensitivity solve"):
        ys, S, stats, result = jitted(
            y0,
            theta_aug,
            (t0a, jnp.asarray(t1)),
            te,
            jnp.asarray(switches_in(plant, t0, t1), dtype=float),
            tol,
        )
        ys, S, stats = check_solve_result(
            result, (ys, S, stats), max_steps=settings.max_steps, what="plant sensitivity solve"
        )
    check_plant_states(
        plant, "plant sensitivity solve", ys, SolveStart(y0, settings.rtol, tol.atol)
    )
    S = columns.initial_state_columns(S)
    ts = te if time_factor == 1.0 else te / time_factor
    if return_stats:
        return ts, ys, S, stats
    return ts, ys, S


class _Tolerances(NamedTuple):
    """The error control of one sensitivity solve: runtime arrays, so a change of
    tolerance compiles nothing."""

    rtol: jnp.ndarray  # ()
    atol: jnp.ndarray  # (ndof,)
    sens_rtol: jnp.ndarray  # ()
    param_scale: jnp.ndarray  # (k,), one per sensitivity column

    @classmethod
    def resolve(cls, plant, y0, param_scale, settings: PlantSensitivitySettings) -> _Tolerances:
        """``settings`` with its defaults filled in: the plant's per-component
        floor for ``atol`` and the state's ``rtol`` for ``sens_rtol``."""
        rtol = settings.rtol
        atol = (
            plant._default_atol(y0, atol_factor=rtol)
            if settings.atol is None
            else jnp.asarray(settings.atol, dtype=float)
        )
        sens_rtol = rtol if settings.sens_rtol is None else settings.sens_rtol
        return cls(
            rtol=jnp.asarray(rtol, dtype=float),
            atol=jnp.broadcast_to(atol, y0.shape),
            sens_rtol=jnp.asarray(sens_rtol, dtype=float),
            param_scale=param_scale,
        )


@dataclass(frozen=True)
class _SensitivityColumns:
    """The sensitivity columns of a plant solve and the parameter vector's layout.

    ``theta`` is the plant parameters (``n_params``), then one multiplicative
    scale per operating input (``op_meta``, nominal 1), then one shift
    variable ``q_i`` per initial state (the flat slots ``initial``, nominal
    1). The right-hand side reads the state with ``q_i - 1`` added to slot
    ``i``, which leaves the nominal solve exactly as it is; the sensitivity to
    ``q_i`` then obeys ``dS/dt = J (S + e_i)`` from ``S(0) = 0``, so
    ``S + e_i`` is ``dy / dy0_i`` (:meth:`initial_state_columns`). This keeps
    the initial-state columns inside the parameter-sensitivity solve, with the
    error control a parameter of magnitude 1 gets. ``free`` indexes every
    column in ``theta``: the ``wrt`` parameters, the operating scales, the
    shifts. Hashable, so it is part of the compile-cache key.
    """

    free: tuple
    op_meta: tuple
    initial: tuple
    n_params: int

    @classmethod
    def build(cls, plant, params_full, free_idx, operating, wrt_initial):
        """The columns of one call, and its ``theta`` at the nominal point.

        Operating inputs reach the right-hand side through the ``design``
        influent override, the path the steady-state IFT uses. A cached recycle
        map can depend on the influent's flow, so the right-hand side does not
        rely on one under an override (``RecycleResolver.rhs_with_maps``); the spec and design are the shared ``_parse_operating`` /
        :func:`operating_design`."""
        n_params = int(params_full.shape[0])
        op_meta = tuple(plant._parse_operating(operating))
        initial = tuple(_free_ic_slots(plant, _normalize_free_ic(wrt_initial))[1])
        extra = len(op_meta) + len(initial)
        free = tuple(free_idx) + tuple(n_params + i for i in range(extra))
        theta = jnp.concatenate([params_full, jnp.ones(extra)]) if extra else params_full
        return cls(free, op_meta, initial, n_params), theta

    def scales(self, theta, param_scale):
        """The scale of every column's tolerance, shape ``(k,)``.

        ``param_scale`` (``PlantSensitivitySettings.param_scale``) replaces the
        default of the ``wrt`` columns; the operating scales and the shifts
        keep theirs, 1."""
        scale = parameter_scale(theta[jnp.asarray(self.free, dtype=int)])
        if param_scale is None:
            return scale
        n_wrt = len(self.free) - len(self.op_meta) - len(self.initial)
        given = np.asarray(param_scale, dtype=float)
        if given.shape not in ((), (n_wrt,)):
            raise ValueError(
                "param_scale must be one value or one per wrt parameter "
                f"({n_wrt}); got shape {given.shape}."
            )
        if not np.all(np.isfinite(given) & (given > 0.0)):
            raise ValueError(f"param_scale must be positive and finite; got {param_scale}.")
        return scale.at[:n_wrt].set(given)

    def operating_scales(self, theta):
        """The operating inputs' scales in ``theta``."""
        return theta[self.n_params : self.n_params + len(self.op_meta)]

    def shifted(self, y, theta):
        """The state the right-hand side reads: ``y`` with ``q_i - 1`` added
        to each initial-state slot (exactly ``y`` at the nominal point)."""
        if not self.initial:
            return y
        q = theta[self.n_params + len(self.op_meta) :]
        return y.at[jnp.asarray(self.initial)].add(q - 1.0)

    def initial_state_columns(self, S):
        """``S`` with each shift column turned into ``dy / dy0_i`` (``+ e_i``)."""
        m = len(self.initial)
        if not m:
            return S
        cols = len(self.free) - m + jnp.arange(m)
        return S.at[:, jnp.asarray(self.initial), cols].add(1.0)


def _build_sensitivity_solve(
    plant,
    corrector,
    columns,
    root_finder,
    *,
    factormax,
    dtmax,
    max_steps,
    sens_error_control,
):
    """Build the jit-compiled sensitivity solve for one static structure.

    The returned function takes ``(y0, theta, (t0, t1), t_eval, phase_times, tol)``
    -- all runtime arguments, ``phase_times`` the units' phase switches
    (:func:`switches_in`) and ``tol`` a :class:`_Tolerances` -- and returns ``(ys, S, stats,
    result)``, the diffrax ``result`` for ``check_solve_result``, with
    ``S`` shape ``(n_t, ndof, k)`` and ``stats`` ``None`` for the simultaneous
    corrector. ``theta`` is laid out, and its sensitivity columns chosen, by
    ``columns`` (a :class:`_SensitivityColumns`).
    """
    from aquakin.integrate.colored_jacobian import state_jacobian
    from aquakin.integrate.forward_sensitivity import augmented_forward_sensitivity
    from aquakin.integrate.forward_solve import StepControl, staggered_sensitivity_solve

    free_arr = jnp.asarray(columns.free, dtype=int)
    n_params = columns.n_params

    def make_rhs(y0, theta, t0, phase_times):
        # The recycle / flow maps are built once per solve from the runtime
        # parameters and closed over, so the sensitivity linearization w.r.t. the
        # wrt parameters drops ``dM/dtheta`` -- exact for kinetic parameters (M
        # depends only on the flow setpoints).
        cached, _ = plant._recycle.cached_rhs(t0, plant._split_state(y0), theta[:n_params])

        def rhs(t, y, th):
            op = columns.operating_scales(th)
            design = operating_design(columns.op_meta, op) if columns.op_meta else None
            return cached(t, columns.shifted(y, th), th[:n_params], design=design)

        # Steps land on the influent records' samples, as in ``plant.solve``.
        rhs = sampled_rhs(plant, rhs, theta[:n_params])
        # A phase switch of a unit is a jump too. ``plant.solve`` ends a segment at
        # each; stepped over, a quiet phase hides the fill or decant after it.
        if not phase_times.shape[0]:
            return rhs
        return with_jumps(rhs, phase_times, rounding=SWITCH_TIME_ROUNDING)

    if corrector == "staggered":
        control = StepControl(
            dtmax=dtmax,
            max_steps=max_steps,
            day=per_day_factor(plant),
            **({} if factormax is None else {"maxfac": factormax}),
        )

        @jax.jit
        def _solve(y0, theta, span, t_eval, phase_times, tol):
            t0, t1 = span
            rhs = make_rhs(y0, theta, t0, phase_times)
            res = staggered_sensitivity_solve(
                rhs,
                state_jacobian(rhs, root_finder),
                y0,
                theta,
                free_arr,
                t0,
                t1,
                t_eval,
                rtol=tol.rtol,
                atol=tol.atol,
                sens_rtol=tol.sens_rtol,
                param_scale=tol.param_scale,
                sens_error_control=sens_error_control,
                control=control,
            )
            return res.ys, res.S, res.stats, res.result

        return _solve

    @jax.jit
    def _solve(y0, theta, span, t_eval, phase_times, tol):
        t0, t1 = span
        _, ys, S, result = augmented_forward_sensitivity(
            make_rhs(y0, theta, t0, phase_times),
            y0,
            theta,
            free_arr,
            t0=t0,
            t1=t1,
            t_eval=t_eval,
            rtol=tol.rtol,
            atol_y=tol.atol,
            sens_rtol=tol.sens_rtol,
            param_scale=tol.param_scale,
            shared_factor=len(columns.free) > 1,
            integrator=IntegratorConfig(
                order=3, factormax=factormax, dtmax=dtmax, max_steps=max_steps
            ),
        )
        return ys, S, None, result

    return _solve


def _dynamic_adjoint_kwargs(mode):
    """The ``solve`` keyword that pins the adjoint matching the AD ``mode``.

    Reverse mode uses the cap-free stable adjoint; forward mode a
    forward-capable (direct) adjoint. This is the choice a user otherwise has
    to make by hand -- the default reverse adjoint goes non-finite on a stiff
    dynamic plant, and forward mode needs a non-``custom_vjp`` adjoint.
    """
    if mode == "reverse":
        return {"diff": DifferentiationConfig(mode="reverse", method="stable")}
    if mode == "forward":
        return {"diff": DifferentiationConfig(mode="forward", method="through_solve")}
    raise ValueError(f"mode must be 'reverse', 'forward', or 'auto'; got {mode!r}.")


def _reverse_value_jac(plant, params, wrt_idx, *, output_fn, t_span, t_eval, y0, solve_kwargs):
    """A jitted ``theta -> (value, (m, k) Jacobian)`` of ``output_fn(solve(theta))``
    through the cap-free stable discrete adjoint: build it once and call it at
    every evaluation point.

    Under reverse-mode AD the parameters reaching :meth:`Plant.solve` are traced,
    which routes the solve to the discrete adjoint; that path has no compiled-solve
    cache, so a bare ``jax.vjp`` per point traces and compiles the adjoint again
    for each one. One ``jax.jit`` around the value and Jacobian compiles it once,
    and every later call with a same-shaped ``theta`` reuses the program.

    Raises
    ------
    ValueError
        If ``solve_kwargs`` carries ``dtmax`` (the stable adjoint takes no cap).
    """
    wrt_j = jnp.asarray(wrt_idx)
    solve_adj = _dynamic_adjoint_kwargs("reverse")
    # The stable adjoint controls its own steps and takes no cap (Plant.solve
    # refuses dtmax with it), so say what to do here, in this function's own
    # arguments, before any solve runs.
    if solve_kwargs.get("dtmax") is not None:
        raise ValueError(
            "dtmax= caps the step of the forward-mode sensitivity solve; reverse "
            "mode differentiates through the stable discrete adjoint, which is "
            "finite at any step and takes no cap. Drop dtmax=, or pass "
            "mode='forward' to keep it."
        )
    # The solve below runs under jax.jit, where params and y0 are traced and
    # Plant.solve cannot check them, so a non-finite start is refused here.
    check_start_finite(plant, params, plant.initial_state() if y0 is None else jnp.asarray(y0))
    check_solve_start(plant, params)
    # max_steps / factormax are taken as plain keywords in both modes, since
    # forward mode passes them to solve_sensitivity as such; here they become
    # the IntegratorConfig Plant.solve takes, so one call works in either mode.
    # The tolerances (rtol/atol) and any other keyword pass through as given.
    sk = dict(solve_kwargs)
    sk.pop("dtmax", None)
    int_kw = {k: sk.pop(k) for k in ("max_steps", "factormax") if k in sk}
    if int_kw:
        solve_adj = {**solve_adj, "integrator": IntegratorConfig(**int_kw)}

    def f(th):
        p = params.at[wrt_j].set(th)
        sol = plant.solve(t_span, t_eval=t_eval, params=p, y0=y0, **solve_adj, **sk)
        return jnp.atleast_1d(output_fn(sol))

    return jax.jit(lambda th: _dynamic_value_and_jacobian(f, th, "reverse"))


def operating_design(op_meta, op_vals):
    """The influent ``design`` dict that applies the operating scales ``op_vals``
    (one per ``op_meta`` entry of ``plant._parse_operating``, nominal ``1.0``).

    A flow spec sets ``Q_scale``; a concentration spec sets the species' entry
    of a per-species ``C_scale`` (ones elsewhere). The right-hand side and the
    stream reconstruction read the design through the same
    ``_resolve_streams`` / ``_flow_one_pass`` override.
    """
    influent: dict = {}
    for k, (port, is_flow, sp_idx, nsp) in enumerate(op_meta):
        d = influent.setdefault(port, {})
        if is_flow:
            d["Q_scale"] = op_vals[k]
        else:
            cs = d.get("C_scale", jnp.ones(nsp))
            d["C_scale"] = cs.at[sp_idx].set(op_vals[k])
    return {"influent": influent}


def output_sensitivity(g, states, S, theta):
    """``g(states, theta)`` and its total derivative along the columns of ``S``.

    The derivative of an output reconstructed from a solved trajectory is
    ``dg/dy . S + dg/dtheta``: the output can read a parameter itself (a pumped
    flow, a split, a content in a measure) as well as through the states. One
    linearization of ``g`` (no solve) is pushed along every column.

    Parameters
    ----------
    g : callable
        ``g(states, theta) -> output``, of any shape.
    states : jnp.ndarray
        The saved trajectory, shape ``(n_t, n_state)``.
    S : jnp.ndarray
        Its sensitivity, shape ``(n_t, n_state, k + m)``: one column per entry
        of ``theta``, then ``m`` columns that enter only through the states
        (initial values).
    theta : jnp.ndarray
        The differentiated values, shape ``(k,)``.

    Returns
    -------
    tuple[jnp.ndarray, jnp.ndarray]
        The output, and its derivative with the ``k + m`` columns on a new last
        axis.
    """
    value, jvp = jax.linearize(g, states, theta)
    k = int(theta.shape[0])
    direct = jnp.zeros((S.shape[2], k)).at[jnp.arange(k), jnp.arange(k)].set(1.0)
    return value, jax.vmap(jvp, in_axes=(2, 0), out_axes=-1)(S, direct)


def _dynamic_value_jac(
    plant,
    params,
    wrt_idx,
    theta,
    *,
    output_fn,
    t_span,
    t_eval,
    y0,
    mode,
    solve_kwargs,
    operating=None,
):
    """``(value, (m, k) Jacobian)`` of ``output_fn(solve(theta))`` using the
    STABLE method for ``mode``, shared by :meth:`dynamic_sensitivity` and
    :meth:`dynamic_dgsm`.

    The Jacobian is the total derivative, through the states and
    through what the output reads of the parameters itself (a stream's flow set
    by a pump parameter).

    Reverse mode differentiates the solve through the cap-free stable discrete
    adjoint. Forward mode integrates the augmented ``[y; S]`` variational system
    (:meth:`solve_sensitivity`) -- finite over long horizons where forward-mode
    ``jacfwd`` through the stiff solve goes non-finite -- and chains the
    full-state sensitivity through ``output_fn`` with one ``jax.linearize`` of
    the output map (no extra solve; :func:`output_sensitivity`). ``theta`` is the value of the screened
    parameters at the evaluation point (the nominal vector for a single
    sensitivity, or a Sobol sample for the DGSM screen).
    """
    wrt_j = jnp.asarray(wrt_idx)
    if mode == "forward":
        settings = PlantSensitivitySettings.from_keywords(
            solve_kwargs, what="forward-mode dynamic sensitivity"
        )
        full = params.at[wrt_j].set(theta)
        ts, ys, S_state = plant.solve_sensitivity(
            full,
            list(wrt_idx),
            t_span=t_span,
            t_eval=t_eval,
            y0=y0,
            operating=operating,
            settings=settings,
        )

        # The columns of S_state: the ``wrt`` parameters, then the operating
        # scales (nominal 1), which the streams read through the same design
        # override as the right-hand side.
        op_meta = tuple(plant._parse_operating(operating))
        n_wrt = int(wrt_j.shape[0])
        columns = jnp.concatenate([full[wrt_j], jnp.ones(len(op_meta))])

        def g(states, values):
            design = operating_design(op_meta, values[n_wrt:]) if op_meta else None
            sol = PlantSolution(
                t=ts,
                state=states,
                plant=plant,
                params=full.at[wrt_j].set(values[:n_wrt]),
                _design=design,
            )
            return jnp.atleast_1d(output_fn(sol))

        return output_sensitivity(g, ys, S_state, columns)
    if mode == "reverse":
        return _reverse_value_jac(
            plant,
            params,
            wrt_idx,
            output_fn=output_fn,
            t_span=t_span,
            t_eval=t_eval,
            y0=y0,
            solve_kwargs=solve_kwargs,
        )(theta)
    raise ValueError(f"mode must be 'reverse', 'forward', or 'auto'; got {mode!r}.")


def dynamic_sensitivity(
    plant,
    params: jnp.ndarray | None = None,
    *,
    output_fn: Callable,
    t_span: tuple,
    t_eval: jnp.ndarray | None = None,
    wrt: Sequence | None = None,
    operating: Sequence | None = None,
    mode: str = "reverse",
    y0: jnp.ndarray | None = None,
    elasticity: bool = False,
    **solve_kwargs,
) -> jnp.ndarray:
    """Sensitivity of a transient (time-window) output to the parameters.

    The sensitivity of a transient output -- the dynamic counterpart of
    :meth:`steady_state_sensitivity`, for outputs that depend on the trajectory
    rather than the operating point (an effluent time series, a window average,
    a peak). Unlike the steady-state case there is no implicit-function-theorem
    shortcut, so the cost is one stiff solve per direction; this wrapper's value
    is that it uses the **stable method for each AD direction** (the footgun it
    removes -- a naive differentiation of :meth:`solve` is non-finite on a stiff
    plant). **Reverse** mode differentiates the solve through the cap-free stable
    discrete adjoint. **Forward** mode integrates the augmented ``[y; S]``
    variational system (:meth:`solve_sensitivity`), whose step controller bounds
    ``S`` so it stays finite over long horizons where forward-mode ``jacfwd``
    through the solve goes non-finite, then chains the full-state sensitivity
    through ``output_fn``. Forward is also the **memory-light** direction over a
    long horizon: ``solve_sensitivity`` carries the parameter tangents in
    lockstep with the state, so its memory is independent of the integration
    length, whereas reverse mode stores the trajectory to replay it. Forward
    mode runs the solve with concrete parameters and its compiled-solve cache
    reuses the integrator compile across calls; reverse mode compiles the
    adjoint's value and Jacobian once per call.

    Parameters
    ----------
    params : jnp.ndarray, optional
        Plant parameters (defaults to :meth:`default_parameters`).
    output_fn : callable
        Maps the :class:`PlantSolution` to a length-``m`` vector of scalar
        outputs (e.g. ``lambda sol: sol.C_named("tank5", "SNO")`` for the
        effluent-nitrate trajectory, or a window average of it).
    t_span, t_eval :
        Integration interval and the times at which the trajectory is saved
        (passed straight to :meth:`solve`).
    wrt : sequence of int or str, optional
        Parameters to differentiate (flat indices or ``"<model>.<param>"``
        names; default every entry of ``params``). A kinetic-only ``params`` is
        padded with the flow setpoints' defaults, as :meth:`solve` pads it.
    mode : {"reverse", "forward", "auto"}
        AD direction. ``"reverse"`` (default; ``"auto"`` resolves to it) suits
        many parameters / few outputs and uses the stable discrete adjoint;
        ``"forward"`` suits few parameters / many outputs and uses the augmented
        variational solve (:meth:`solve_sensitivity`) -- finite and memory-light
        over long horizons. In forward mode ``**solve_kwargs`` are forwarded to
        :meth:`solve_sensitivity` (``max_steps``, ``dtmax``, ``factormax``,
        ``rtol``, ``atol``, ``sens_rtol``, ``param_scale``, ``sens_error_control``,
        ``corrector``),
        not to :meth:`solve`.
    y0 : jnp.ndarray, optional
        Initial plant state (e.g. a warm-start steady state).
    elasticity : bool
        If ``True`` return the dimensionless ``(dg/dtheta)(theta/g)``.
    **solve_kwargs
        Forwarded to :meth:`solve` in reverse mode. ``max_steps`` and
        ``factormax`` are taken as plain keywords in both modes (reverse mode
        passes them to :meth:`solve` as its ``integrator=``), so one call works
        whichever ``mode`` is chosen. ``dtmax`` is forward-only: the reverse
        mode's stable adjoint takes no step cap.

    Raises
    ------
    ValueError
        If ``dtmax`` is given in reverse mode, or ``operating`` in reverse mode;
        or if ``params`` or ``y0`` holds a NaN or an infinity (each entry is
        named, as :meth:`solve` names it).

    Returns
    -------
    jnp.ndarray
        ``(m, k)`` sensitivity of the ``m`` outputs to the ``k`` parameters.
    """
    params, wrt_idx = _params_and_wrt(plant, params, wrt)
    _refuse_switches(plant, wrt_idx)
    theta0 = params[jnp.asarray(wrt_idx, dtype=int)]
    n_op = len(plant._parse_operating(operating))
    # Operating-condition sensitivity rides the augmented variational solve, so
    # it is forward-mode only; default to forward when it is requested.
    chosen = ("forward" if n_op else "reverse") if mode == "auto" else mode
    if n_op and chosen != "forward":
        raise ValueError(
            "operating-condition sensitivity is available only in forward "
            "mode (the augmented variational solve); pass mode='forward'."
        )
    g, S = _dynamic_value_jac(
        plant,
        params,
        wrt_idx,
        theta0,
        output_fn=output_fn,
        t_span=t_span,
        t_eval=t_eval,
        y0=y0,
        mode=chosen,
        solve_kwargs=solve_kwargs,
        operating=operating,
    )
    if elasticity:
        theta_all = jnp.concatenate([theta0, jnp.ones(n_op)]) if n_op else theta0
        S = S * (theta_all[None, :] / g[:, None])
    return S


def dynamic_dgsm(
    plant,
    ranges,
    *,
    output_fn: Callable,
    t_span: tuple,
    t_eval: jnp.ndarray | None = None,
    wrt: Sequence | None = None,
    mode: str = "reverse",
    y0: jnp.ndarray | None = None,
    n_samples: int = 256,
    seed: int = 0,
    output_names: Sequence | None = None,
    inputs: InputDistribution = InputDistribution(),
    progress: int | None = None,
    **solve_kwargs,
) -> DynamicDGSMResult:
    """Derivative-based global sensitivity (DGSM) of a transient plant output.

    The dynamic counterpart of :meth:`steady_state_dgsm`: scrambled-Sobol QMC
    over the screened parameters, each sample's sensitivity from
    :meth:`dynamic_sensitivity` (differentiated through the dynamic solve, with
    the adjoint selected by ``mode``), aggregated to the Sobol total-index upper
    bound. The differentiated solve is compiled once and reused for every sample
    (reverse: one jitted adjoint per call; forward: the sensitivity solve's
    compiled-solve cache), but each sample is a full differentiated solve, so a dynamic
    screen is far heavier per sample than the steady-state one; use a modest
    ``n_samples`` / parameter count.

    Parameters mirror :meth:`steady_state_dgsm` (``ranges`` aligned with
    ``wrt``, ``output_fn`` mapping the :class:`PlantSolution` to ``m`` outputs,
    ``inputs=``:class:`~aquakin.InputDistribution` choosing uniform or
    Gaussian-prior inputs, with ``input_dist=`` / ``input_transforms=`` its
    deprecated spellings) plus ``t_span`` / ``t_eval`` for the window. With
    ``InputDistribution("normal")`` each sample's sensitivity is read in the
    calibration-transform space and the bound carries the Gaussian Poincare
    constant, as for the steady-state screen. Returns a
    :class:`DynamicDGSMResult` (``sobol_total_bound`` / ``std_error`` shape
    ``(m, k)``, ``.ranked(output)``, ``.convergence()``). A ``y0`` holding a
    NaN or an infinity is refused with a ``ValueError`` naming each entry, as
    :meth:`solve` refuses one.
    """
    inputs = _screen_inputs(inputs, solve_kwargs, "dynamic_dgsm")
    params, wrt_idx, ranges_arr, input_names = _resolve_screen(plant, wrt, ranges)
    _refuse_switches(plant, wrt_idx)
    lo, hi = ranges_arr[:, 0], ranges_arr[:, 1]
    chosen = "reverse" if mode == "auto" else mode

    kw = dict(output_fn=output_fn, t_span=t_span, t_eval=t_eval, y0=y0, solve_kwargs=solve_kwargs)
    if chosen == "reverse":
        # One jitted stable-adjoint value+Jacobian, compiled once for every sample.
        _per_sample = _reverse_value_jac(plant, params, wrt_idx, **kw)
    else:

        def _per_sample(z):
            # The augmented [y; S] variational solve at the Sobol sample z, with
            # concrete parameters; its compiled-solve cache serves every sample.
            return _dynamic_value_jac(plant, params, wrt_idx, z, mode=chosen, **kw)

    Z, n_drawn, poincare_const = _draw_plant_screen(
        params, wrt_idx, ranges_arr, inputs, n_samples, seed
    )
    outs, grads = [], []
    for i in range(n_drawn):
        g, S = _per_sample(Z[i])
        if poincare_const is not None:
            S = _in_transform_space(S, Z[i], inputs)
        outs.append(np.asarray(g))
        grads.append(np.asarray(S))
        _log_dgsm_progress("dynamic_dgsm", progress, i + 1, n_drawn)

    outputs = np.stack(outs)  # (N, m)
    grad_sq = np.stack(grads) ** 2  # (N, m, k)
    rng2 = np.asarray((hi - lo) ** 2)  # (k,)
    bound, se, nu, var, n_valid = _dgsm_aggregate(grad_sq, outputs, rng2, poincare=poincare_const)

    m = int(outputs.shape[1])
    if output_names is None:
        output_names = [f"output{i}" for i in range(m)]
    return DynamicDGSMResult(
        input_names=input_names,
        output_names=list(output_names),
        sobol_total_bound=jnp.asarray(bound),
        std_error=jnp.asarray(se),
        nu=jnp.asarray(nu),
        output_variance=jnp.asarray(var),
        ranges=ranges_arr,
        n_samples=int(n_drawn),
        seed=int(seed),
        grad_sq=jnp.asarray(grad_sq),
        outputs=jnp.asarray(outputs),
        n_valid=jnp.asarray(n_valid),
        poincare=(None if poincare_const is None else jnp.asarray(poincare_const)),
    )
