"""aquakin: reactive scalar transport kinetics for aqueous environmental systems."""

import os as _os
import sys as _sys
import warnings as _warnings

# aquakin enables JAX 64-bit (x64) mode at import: the stiff implicit ODE solves
# need double precision (repeatedly forming small net differences in a stiff
# Newton step loses the accurate digits at float32). This mutates GLOBAL,
# process-wide JAX state -- any other JAX code in the same process will use
# float64 afterward. The behaviour is deliberate and documented, but to keep it
# from being a *silent* surprise we warn when we are overriding what looks like
# an explicit float32 preference: JAX was already imported (so other code may be
# relying on the default float32), or JAX_ENABLE_X64 is set to a false value.
_jax_already_imported = "jax" in _sys.modules

import jax

if not jax.config.jax_enable_x64:
    _env_x64 = _os.environ.get("JAX_ENABLE_X64", "").strip().lower()
    _overrides_explicit_choice = _jax_already_imported or _env_x64 in ("0", "false", "off", "no")
    if _overrides_explicit_choice:
        _warnings.warn(
            "aquakin is enabling JAX 64-bit (x64) mode, which it requires for "
            "stiff ODE integration. This is GLOBAL, process-wide JAX state: "
            "other JAX code in this process will now use float64. It overrides "
            "an apparent float32 preference (JAX was already imported, or "
            "JAX_ENABLE_X64 is set off). Enable x64 yourself before importing "
            "aquakin, or run aquakin in a separate process, to silence this.",
            stacklevel=2,
        )
    jax.config.update("jax_enable_x64", True)

# The second process-wide setting: one thread for the linear algebra of the
# implicit solves, unless the user set a thread count (aquakin/utils/blas_threads.py).
from aquakin.utils.blas_threads import limit_scipy_openblas as _limit_scipy_openblas

_limit_scipy_openblas()

import logging as _logging

# Library logging hygiene: attach a NullHandler to the package's root logger so
# aquakin never configures logging on the application's behalf (it emits nothing
# unless the caller opts in) and there is no "No handlers could be found" noise.
# Progress output -- e.g. the ``progress=`` sampling loops in
# ``plant.steady_state_dgsm`` / ``dynamic_dgsm`` -- is logged at INFO on child
# loggers; a caller sees it by enabling INFO, e.g.
# ``logging.basicConfig(level=logging.INFO)`` or
# ``logging.getLogger("aquakin").setLevel(logging.INFO)`` with a handler.
_logging.getLogger("aquakin").addHandler(_logging.NullHandler())

from aquakin.core.conditions import OperatingConditions, SpatialConditions
from aquakin.core.compiler import compile_model
from aquakin.core.model import CompiledModel
from aquakin.core.parameter_set import ParameterSet
from aquakin.core.nodes import ASTNode, RateFunction
from aquakin.core.parser import parse_rate_expression
from aquakin.core.absent_minerals import AbsentMineralWarning
from aquakin.core.negative_states import NegativeStateWarning
from aquakin.core.plausibility import ImplausibleConcentrationWarning
from aquakin.core.methanogens import DigesterTemperatureWarning, MethanogensNotGrowingWarning
from aquakin.core.populations import StoreLimitWarning
from aquakin.core.registry import register_rate_function, registered_rate_functions
from aquakin.integrate.batch import BatchReactor, BatchSolution
from aquakin.integrate.checks import CheckFinding, CheckReport, CheckWarning
from aquakin.integrate.biofilm import BiofilmReactor, BiofilmSolution
from aquakin.integrate.calibrate import (
    CalibrationResult,
    FreeICConfig,
    LaplaceConfig,
    OptimizerConfig,
    PredictiveBand,
    calibrate,
)
from aquakin.integrate.calibration.config import PriorConfig
from aquakin.integrate.profile import ProfileResult, SweepConfig, profile_likelihood
from aquakin.integrate.screen_inputs import InputDistribution
from aquakin.integrate.calibration.config import SamplerConfig
from aquakin.integrate.calibration.result import PosteriorSamples, load_calibration
from aquakin.integrate.calibration.sampling import sample_posterior
from aquakin.integrate.calibration.criteria import (
    ModelComparison,
    aic,
    aicc,
    bic,
    compare_models,
)
from aquakin.integrate.candidate_design import CandidateDesign, design_from_candidates
from aquakin.integrate.discrimination import (
    DesignConfig,
    optimize_discrimination,
    rank_discrimination,
)
from aquakin.integrate.experiment_design import (
    CandidateScore,
    ExperimentDesignResult,
    design_criterion,
    optimize_experiment,
    rank_experiments,
)
from aquakin.integrate.fisher import (
    Experiment,
    FisherInformation,
    fisher_information,
    fisher_information_from_fn,
)
from aquakin.integrate.identifiability import (
    EigenDirection,
    IdentifiabilityResult,
    identifiability,
)
from aquakin.integrate.cfd import CFDReactor
from aquakin.integrate.particle import (
    ParticleTrackReactor,
    Track,
    TrackSolution,
    integrate_ensemble,
)
from aquakin.integrate.discrete_adjoint import (
    AdjointTrajectory,
    esdirk_adjoint_solve,
    esdirk_adjoint_trajectory,
    implicit_euler_adjoint_solve,
)
from aquakin.integrate._common import (
    DifferentiationConfig,
    IntegratorConfig,
    check_finite_gradient,
    forward_adjoint,
)
from aquakin.integrate._config import SolverSettings
from aquakin.integrate.dispersed_flow import (
    AxialFlowSolution,
    AxialGeometry,
    DispersedFlowReactor,
    TanksInSeries,
)
from aquakin.integrate.forward_sensitivity import (
    ForwardSensitivityResult,
    SensitivityConfig,
    forward_sensitivity,
)
from aquakin.integrate.pfr import PFRSolution, PlugFlowReactor
from aquakin.integrate.sensitivity import SensitivityResult, sensitivity
from aquakin.integrate.fit import FitResult, fit
from aquakin.progress import Cancelled, Progress
from aquakin.integrate.global_sensitivity import DGSMResult, dgsm
from aquakin.integrate.events import Event, EventedResult, solve_with_events
from aquakin.integrate.design import Constraint, OptimizeResult, optimize_design
from aquakin.integrate.monte_carlo import MonteCarloResult, monte_carlo
from aquakin.integrate.variance_sensitivity import (
    BootstrapConfig,
    SobolResult,
    sobol_indices,
    sobol_indices_cost,
)
from aquakin.integrate.scenarios import (
    KPIComparison,
    ScenarioComparison,
    compare_scenarios,
    kpi_comparison,
)
from aquakin.plant import (
    ActivatedSludgeSizing,
    Aeration,
    AerationDesignPoint,
    AerationSystem,
    AlgebraicTemperature,
    BSM1Evaluation,
    BSM2Evaluation,
    CSTRUnit,
    CarbonFootprint,
    ChlorineContactUnit,
    ComponentBalance,
    CostFactors,
    IdentityTranslator,
    InfluentFractions,
    UnitScalingTranslator,
    InfluentSeries,
    MassBalance,
    NoDigesterError,
    NoModelError,
    OperatingCost,
    PlantUnitIssue,
    PlantUnitsReport,
    UnitsError,
    UnknownPortError,
    UnknownUnitError,
    WiringError,
    characterize_influent,
    fractionate,
    mass_balance,
    read_influent_csv,
    MixerUnit,
    Plant,
    PlantAdjointTrajectory,
    PlantCheck,
    PlantSolution,
    ResultsError,
    SavedResults,
    load_results,
    EvaluationSettings,
    Limit,
    PlantEvaluation,
    evaluate_plant,
    HeatBalanceTemperature,
    RatioSplitter,
    SetpointSplitter,
    SludgeMetrics,
    StateTranslator,
    Stream,
    TemperatureModel,
    ThresholdSplitter,
    UVUnit,
    Unit,
    aeration_energy,
    blower_airflow_total,
    blower_energy,
    blower_power_kw,
    carbon_footprint,
    carbon_mass,
    co2e_from_energy,
    ct_log_removal,
    ct_value,
    design_summary,
    derived_BOD,
    derived_COD,
    derived_TKN,
    derived_TSS,
    direct_n2o_emission,
    effluent_averages,
    effluent_quality_index,
    evaluate_bsm1,
    evaluate_bsm2,
    heating_energy,
    methane_to_co2e,
    mixing_energy,
    n2o_n_to_co2e,
    operating_cost,
    operational_cost_index,
    operational_cost_index_bsm2,
    pumping_energy,
    pumping_energy_bsm2,
    required_airflow,
    size_activated_sludge,
    sludge_metrics,
    stripped_n2o,
    t10_from_baffling,
    t10_from_rtd,
    time_average,
    uv_dose,
    uv_log_inactivation,
)
from aquakin.schema.loader import (
    clear_model_cache,
    load_model,
    load_model_from_file,
    parameter_sets,
)
from aquakin.schema.model_spec import ModelFileWarning, SpeciationUnitsWarning
from aquakin.schema.parameter_sets import ParameterSetWarning

# The utility helpers are aggregated by aquakin.utils (the single utility
# surface); the top-level namespace re-exports the curated model-analysis subset
# from there rather than reaching into utils.balance / .composition / .units.
from aquakin.utils import (
    ConservationAcknowledgementWarning,
    UnitsCoverage,
    UnitWarning,
    canonical_content,
    check_conservation,
    check_model_units,
    check_nitrogen,
    composition_table,
    conversion_factor,
    fit_dispersion,
    fit_tanks_in_series,
    parse_units,
    units_coverage,
    units_match,
)

__all__ = [
    "ASTNode",
    "AbsentMineralWarning",
    "ActivatedSludgeSizing",
    "AdjointTrajectory",
    "Aeration",
    "AerationDesignPoint",
    "AerationSystem",
    "AlgebraicTemperature",
    "AxialFlowSolution",
    "AxialGeometry",
    "BSM1Evaluation",
    "BSM2Evaluation",
    "BatchReactor",
    "BatchSolution",
    "BiofilmReactor",
    "BiofilmSolution",
    "BootstrapConfig",
    "CFDReactor",
    "CSTRUnit",
    "CalibrationResult",
    "Cancelled",
    "CandidateDesign",
    "CandidateScore",
    "CarbonFootprint",
    "CheckFinding",
    "CheckReport",
    "CheckWarning",
    "ChlorineContactUnit",
    "CompiledModel",
    "ComponentBalance",
    "ConservationAcknowledgementWarning",
    "Constraint",
    "CostFactors",
    "DGSMResult",
    "DesignConfig",
    "DifferentiationConfig",
    "DigesterTemperatureWarning",
    "DispersedFlowReactor",
    "EigenDirection",
    "EvaluationSettings",
    "Event",
    "EventedResult",
    "Experiment",
    "ExperimentDesignResult",
    "FisherInformation",
    "FitResult",
    "ForwardSensitivityResult",
    "FreeICConfig",
    "HeatBalanceTemperature",
    "IdentifiabilityResult",
    "IdentityTranslator",
    "ImplausibleConcentrationWarning",
    "InfluentFractions",
    "InfluentSeries",
    "InputDistribution",
    "IntegratorConfig",
    "KPIComparison",
    "LaplaceConfig",
    "Limit",
    "MassBalance",
    "MethanogensNotGrowingWarning",
    "MixerUnit",
    "ModelComparison",
    "ModelFileWarning",
    "MonteCarloResult",
    "NegativeStateWarning",
    "NoDigesterError",
    "NoModelError",
    "OperatingConditions",
    "OperatingCost",
    "OptimizeResult",
    "OptimizerConfig",
    "PFRSolution",
    "ParameterSet",
    "ParameterSetWarning",
    "ParticleTrackReactor",
    "Plant",
    "PlantAdjointTrajectory",
    "PlantCheck",
    "PlantEvaluation",
    "PlantSolution",
    "PlantUnitIssue",
    "PlantUnitsReport",
    "PlugFlowReactor",
    "PosteriorSamples",
    "PredictiveBand",
    "PriorConfig",
    "ProfileResult",
    "Progress",
    "RateFunction",
    "RatioSplitter",
    "ResultsError",
    "SamplerConfig",
    "SavedResults",
    "ScenarioComparison",
    "SensitivityConfig",
    "SensitivityResult",
    "SetpointSplitter",
    "SludgeMetrics",
    "SobolResult",
    "SolverSettings",
    "SpatialConditions",
    "SpeciationUnitsWarning",
    "StateTranslator",
    "StoreLimitWarning",
    "Stream",
    "SweepConfig",
    "TanksInSeries",
    "TemperatureModel",
    "ThresholdSplitter",
    "Track",
    "TrackSolution",
    "UVUnit",
    "Unit",
    "UnitScalingTranslator",
    "UnitWarning",
    "UnitsCoverage",
    "UnitsError",
    "UnknownPortError",
    "UnknownUnitError",
    "WiringError",
    "aeration_energy",
    "aic",
    "aicc",
    "bic",
    "blower_airflow_total",
    "blower_energy",
    "blower_power_kw",
    "calibrate",
    "canonical_content",
    "carbon_footprint",
    "carbon_mass",
    "characterize_influent",
    "check_conservation",
    "check_finite_gradient",
    "check_model_units",
    "check_nitrogen",
    "clear_model_cache",
    "co2e_from_energy",
    "compare_models",
    "compare_scenarios",
    "compile_model",
    "composition_table",
    "conversion_factor",
    "ct_log_removal",
    "ct_value",
    "derived_BOD",
    "derived_COD",
    "derived_TKN",
    "derived_TSS",
    "design_criterion",
    "design_from_candidates",
    "design_summary",
    "dgsm",
    "direct_n2o_emission",
    "effluent_averages",
    "effluent_quality_index",
    "esdirk_adjoint_solve",
    "esdirk_adjoint_trajectory",
    "evaluate_bsm1",
    "evaluate_bsm2",
    "evaluate_plant",
    "fisher_information",
    "fisher_information_from_fn",
    "fit",
    "fit_dispersion",
    "fit_tanks_in_series",
    "forward_adjoint",
    "forward_sensitivity",
    "fractionate",
    "heating_energy",
    "identifiability",
    "implicit_euler_adjoint_solve",
    "integrate_ensemble",
    "kpi_comparison",
    "load_calibration",
    "load_model",
    "load_model_from_file",
    "load_results",
    "mass_balance",
    "methane_to_co2e",
    "mixing_energy",
    "monte_carlo",
    "n2o_n_to_co2e",
    "operating_cost",
    "operational_cost_index",
    "operational_cost_index_bsm2",
    "optimize_design",
    "optimize_discrimination",
    "optimize_experiment",
    "parameter_sets",
    "parse_rate_expression",
    "parse_units",
    "profile_likelihood",
    "pumping_energy",
    "pumping_energy_bsm2",
    "rank_discrimination",
    "rank_experiments",
    "read_influent_csv",
    "register_rate_function",
    "registered_rate_functions",
    "required_airflow",
    "sample_posterior",
    "sensitivity",
    "size_activated_sludge",
    "sludge_metrics",
    "sobol_indices",
    "sobol_indices_cost",
    "solve_with_events",
    "stripped_n2o",
    "t10_from_baffling",
    "t10_from_rtd",
    "time_average",
    "units_coverage",
    "units_match",
    "uv_dose",
    "uv_log_inactivation",
]

__version__ = "0.7.0"
