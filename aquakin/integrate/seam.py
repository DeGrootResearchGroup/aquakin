"""The private ``aquakin.integrate`` internals that the plant layer builds on.

``Plant.calibrate``, ``Plant.sample_posterior``, ``plant_fisher_information``
and ``plant_profile_likelihood`` reuse the reactor calibration machinery instead
of copying it: the problem resolution helpers, the shared fit driver, the
objective and multistart, the Fisher-information helpers, the profile sweep and
the design criteria. The plant's solves likewise reuse the reactor solve
driver, ``atol`` coercion and finite-entry check, the discrete adjoint's autonomization, the
biofilm's soluble mask, the DGSM aggregation and range validation, and the
species-by-name mixin.
Those pieces keep their leading underscore (they are not public API), and this
module names them in one place, so the contract between ``aquakin.integrate``
and ``aquakin.plant`` is a list someone can read rather than imports scattered
through the plant modules.

``aquakin.plant`` and ``aquakin.study`` import private names of
``aquakin.integrate`` only from here; ``tests/unit/test_integrate_seam.py``
checks that, and that every name listed here has a caller. Renaming or changing
one of these is a change to the plant layer too.
"""

from aquakin.integrate._solution import _HasNamedSpecies
from aquakin.integrate._solver import (
    _TIME_UNIT_SECONDS,
    _check_finite_entries,
    _coerce_atol,
    _run_diffeqsolve,
)
from aquakin.integrate.biofilm import _default_soluble_mask
from aquakin.integrate.calibration.config import _SweepPoint
from aquakin.integrate.calibration.coords import (
    _check_frees_something,
    _free_ic_fields,
    _ic_coordinate_names,
    _resolve_ic_coords,
    _simplex_pools,
)
from aquakin.integrate.calibration.driver import _check_start_args, _fit_ad_selectors, _run_fit
from aquakin.integrate.calibration.loss import (
    _build_loss,
    _build_residual,
    _check_sigma_arg,
    _coerce_sigma,
    _convert_observations,
    _data_mean_square,
    _is_sigma_estimate,
    _n_obs_per_output,
    _observation_unit_factors,
    _observed_counts,
    _sigma_in_model_units,
    _sigma_per_dataset,
)
from aquakin.integrate.calibration.multistart import _run_multistart
from aquakin.integrate.calibration.objective import _build_objective, _FitConfig
from aquakin.integrate.calibration.problem import (
    _array_digest,
    _CalibrationProblem,
    _check_dataset,
    _check_start_in_domain,
    _is_multi_dataset,
    _observation_record,
    _resolve_priors,
    _resolve_rate_bounds,
    _resolve_transforms,
)
from aquakin.integrate.calibration.sampling import (
    _check_fitted_on,
    _check_sampling_result,
    _run_sampler,
)
from aquakin.integrate.discrete_adjoint import _autonomize
from aquakin.integrate.experiment_design import (
    _LARGER_IS_BETTER,
    _check_criterion,
    _criterion,
    _subset_indices,
)
from aquakin.integrate.fisher import _information_priors, _observation_noise
from aquakin.integrate.global_sensitivity import _dgsm_aggregate, _validate_dgsm_ranges
from aquakin.integrate.profile import (
    _FULL_LAPLACE,
    _check_profile_args,
    _cold_starts,
    _Forwardable,
    _guarded,
    _point_optimizer,
    _PointProgress,
    _profile_result,
    _profile_sweep,
    _rate_prior,
    _threshold,
)

__all__ = [
    "_FULL_LAPLACE",
    "_LARGER_IS_BETTER",
    "_TIME_UNIT_SECONDS",
    "_CalibrationProblem",
    "_FitConfig",
    "_Forwardable",
    "_HasNamedSpecies",
    "_PointProgress",
    "_SweepPoint",
    "_array_digest",
    "_autonomize",
    "_build_loss",
    "_build_objective",
    "_build_residual",
    "_check_criterion",
    "_check_dataset",
    "_check_finite_entries",
    "_check_fitted_on",
    "_check_frees_something",
    "_check_profile_args",
    "_check_sampling_result",
    "_check_sigma_arg",
    "_check_start_args",
    "_check_start_in_domain",
    "_coerce_atol",
    "_coerce_sigma",
    "_cold_starts",
    "_convert_observations",
    "_criterion",
    "_data_mean_square",
    "_default_soluble_mask",
    "_dgsm_aggregate",
    "_fit_ad_selectors",
    "_free_ic_fields",
    "_guarded",
    "_ic_coordinate_names",
    "_information_priors",
    "_is_multi_dataset",
    "_is_sigma_estimate",
    "_n_obs_per_output",
    "_observation_noise",
    "_observation_record",
    "_observation_unit_factors",
    "_observed_counts",
    "_point_optimizer",
    "_profile_result",
    "_profile_sweep",
    "_rate_prior",
    "_resolve_ic_coords",
    "_resolve_priors",
    "_resolve_rate_bounds",
    "_resolve_transforms",
    "_run_diffeqsolve",
    "_run_fit",
    "_run_multistart",
    "_run_sampler",
    "_sigma_in_model_units",
    "_sigma_per_dataset",
    "_simplex_pools",
    "_subset_indices",
    "_threshold",
    "_validate_dgsm_ranges",
]
