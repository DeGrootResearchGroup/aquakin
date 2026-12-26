"""ODE integration over compiled reaction models (Diffrax-backed).

This subpackage is the **complete public integration surface**: reactors,
solutions, calibration/fitting, sensitivity (forward, adjoint, DGSM, profile),
events, design optimisation, Monte-Carlo and scenario comparison, and the
errors a solve raises (:class:`StepBudgetError`, :class:`StepCollapseError`).
The top-level ``aquakin`` namespace re-exports a curated subset for
convenience -- import the full set from ``aquakin.integrate`` (mirroring
``aquakin.plant``), or the common entry points from ``aquakin`` directly.
"""

from aquakin.integrate._common import (
    DifferentiationConfig,
    IntegratorConfig,
    check_finite_gradient,
    forward_adjoint,
)
from aquakin.integrate._config import SolverSettings
from aquakin.integrate._solver import StepBudgetError, StepCollapseError
from aquakin.integrate.batch import BatchReactor, BatchSolution
from aquakin.integrate.biofilm import BiofilmReactor, BiofilmSolution
from aquakin.integrate.calibrate import (
    CalibrationResult,
    FreeICConfig,
    LaplaceConfig,
    OptimizerConfig,
    PredictiveBand,
    calibrate,
)
from aquakin.integrate.cfd import CFDReactor
from aquakin.integrate.design import Constraint, OptimizeResult, optimize_design
from aquakin.integrate.dispersed_flow import (
    AxialFlowSolution,
    AxialGeometry,
    DispersedFlowReactor,
    TanksInSeries,
)
from aquakin.integrate.discrete_adjoint import (
    AdjointTrajectory,
    esdirk_adjoint_solve,
    esdirk_adjoint_trajectory,
    implicit_euler_adjoint_solve,
)
from aquakin.integrate.events import Event, EventedResult, solve_with_events
from aquakin.integrate.fit import FitResult, fit
from aquakin.integrate.forward_sensitivity import (
    ForwardSensitivityResult,
    SensitivityConfig,
    forward_sensitivity,
)
from aquakin.integrate.global_sensitivity import DGSMResult, dgsm
from aquakin.integrate.monte_carlo import MonteCarloResult, monte_carlo
from aquakin.integrate.particle import (
    ParticleTrackReactor,
    Track,
    TrackSolution,
    integrate_ensemble,
)
from aquakin.integrate.pfr import PFRSolution, PlugFlowReactor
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
from aquakin.integrate.scenarios import (
    KPIComparison,
    ScenarioComparison,
    compare_scenarios,
    kpi_comparison,
)
from aquakin.integrate.run_protocol import Dose, RunProtocol
from aquakin.integrate.varying_conditions import VaryingConditions
from aquakin.integrate.sensitivity import SensitivityResult, sensitivity
from aquakin.integrate.variance_sensitivity import (
    BootstrapConfig,
    SobolResult,
    sobol_indices,
    sobol_indices_cost,
)

__all__ = [
    "AdjointTrajectory",
    "AxialFlowSolution",
    "AxialGeometry",
    "BatchReactor",
    "BatchSolution",
    "BiofilmReactor",
    "BiofilmSolution",
    "BootstrapConfig",
    "CFDReactor",
    "CalibrationResult",
    "CandidateDesign",
    "CandidateScore",
    "Constraint",
    "DGSMResult",
    "DesignConfig",
    "DifferentiationConfig",
    "DispersedFlowReactor",
    "Dose",
    "EigenDirection",
    "Event",
    "EventedResult",
    "Experiment",
    "ExperimentDesignResult",
    "FisherInformation",
    "FitResult",
    "ForwardSensitivityResult",
    "FreeICConfig",
    "IdentifiabilityResult",
    "InputDistribution",
    "IntegratorConfig",
    "KPIComparison",
    "LaplaceConfig",
    "ModelComparison",
    "MonteCarloResult",
    "OptimizeResult",
    "OptimizerConfig",
    "PFRSolution",
    "ParticleTrackReactor",
    "PlugFlowReactor",
    "PosteriorSamples",
    "PredictiveBand",
    "PriorConfig",
    "ProfileResult",
    "RunProtocol",
    "SamplerConfig",
    "ScenarioComparison",
    "SensitivityConfig",
    "SensitivityResult",
    "SobolResult",
    "SolverSettings",
    "StepBudgetError",
    "StepCollapseError",
    "SweepConfig",
    "TanksInSeries",
    "Track",
    "TrackSolution",
    "VaryingConditions",
    "aic",
    "aicc",
    "bic",
    "calibrate",
    "check_finite_gradient",
    "compare_models",
    "compare_scenarios",
    "design_criterion",
    "design_from_candidates",
    "dgsm",
    "esdirk_adjoint_solve",
    "esdirk_adjoint_trajectory",
    "fisher_information",
    "fisher_information_from_fn",
    "fit",
    "forward_adjoint",
    "forward_sensitivity",
    "identifiability",
    "implicit_euler_adjoint_solve",
    "integrate_ensemble",
    "kpi_comparison",
    "load_calibration",
    "monte_carlo",
    "optimize_design",
    "optimize_discrimination",
    "optimize_experiment",
    "profile_likelihood",
    "rank_discrimination",
    "rank_experiments",
    "sample_posterior",
    "sensitivity",
    "sobol_indices",
    "sobol_indices_cost",
    "solve_with_events",
]
