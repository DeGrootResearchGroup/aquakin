"""Plant-wide simulation: compose kinetic reactors with non-reactive unit ops.

Provides the :class:`Plant` flowsheet that integrates a model of
:class:`Unit`-Protocol-conforming components (CSTRs, clarifiers, mixers,
splitters, controllers) under one monolithic Diffrax integration. The
plant graph supports recycles natively (recycle streams are functions of
current state, not future state, so no fixed-point iteration is needed).

BSM1 (Copp 2002 / Alex et al. 2008) is the first plant-wide validation
target — see :mod:`aquakin.plant.bsm.bsm1`.
"""

from aquakin.plant.aeration_system import (
    AerationDesignPoint,
    AerationSystem,
    blower_airflow_total,
    blower_energy,
    blower_power_kw,
    design_summary,
    required_airflow,
)
from aquakin.plant.balance import ComponentBalance, MassBalance, mass_balance
from aquakin.plant.calibrate import PlantObservable, calibrate_plant
from aquakin.plant.sensitivity_settings import PlantSensitivitySettings
from aquakin.plant.measures import (
    Measure,
    MeasureSyntaxError,
    channel_name,
    composition_expression,
    parse_measure,
)
from aquakin.plant.spec import (
    SpecError,
    SpecWarning,
    check_spec,
    load_spec_file,
    spec_changes,
    spec_fingerprint,
    spec_inputs,
    write_spec,
)
from aquakin.plant.identifiability import (
    NoiseConfig,
    SensorSet,
    plant_fisher_information,
    plant_profile_likelihood,
    plant_rank_sensor_sets,
)
from aquakin.plant.compiled import CompiledPlant
from aquakin.plant.control import ExpressionController, PIController
from aquakin.plant.activated_sludge import ActivatedSludgeTank, TankZone
from aquakin.plant.cstr import Aeration, CSTRUnit, oxygen_saturation
from aquakin.plant.disinfection import (
    ChlorineContactUnit,
    UVUnit,
    ct_log_removal,
    ct_value,
    t10_from_baffling,
    t10_from_rtd,
    uv_dose,
    uv_log_inactivation,
)
from aquakin.plant.dosing import DosingUnit, Reagent
from aquakin.plant.flow_setpoint import FlowParameterized, FlowSetpoint
from aquakin.plant.clarifier import IdealClarifier
from aquakin.plant.delay import HydraulicDelayUnit
from aquakin.plant.ifas import IFASUnit, MBBRUnit
from aquakin.plant.design import (
    ActivatedSludgeSizing,
    SludgeMetrics,
    size_activated_sludge,
    sludge_metrics,
)
from aquakin.plant.design_flow import DesignFlowWarning
from aquakin.plant.digester import ADM1DigesterUnit
from aquakin.plant.headspace import HeadspaceDigesterUnit
from aquakin.plant.errors import (
    NoDigesterError,
    NoModelError,
    UnitsError,
    UnknownPortError,
    UnknownUnitError,
    WiringError,
)
from aquakin.plant.characterize import (
    InfluentFractions,
    characterize_influent,
    fractionate,
)
from aquakin.plant.influent import (
    InfluentExpression,
    InfluentRangeWarning,
    InfluentSeries,
    read_influent_csv,
    read_influent_table,
    write_influent_table,
)
from aquakin.plant.interfaces import ADM1toASM1, ASM1toADM1
from aquakin.plant.mbr import MBRUnit
from aquakin.plant.mixer import (
    MixerUnit,
    RatioSplitter,
    SetpointSplitter,
    ThresholdSplitter,
)
from aquakin.plant.adjoint_trajectory import PlantAdjointTrajectory
from aquakin.plant.plant import (
    Connection,
    ParameterLayout,
    Plant,
    PlantCheck,
    PlantSolution,
    SteadyStateResult,
)
from aquakin.plant.primary_clarifier import PrimaryClarifier
from aquakin.plant.saved.common import ResultsError
from aquakin.plant.performance import (
    EvaluationSettings,
    Limit,
    LimitResult,
    PlantEvaluation,
    check_limit,
    evaluate_plant,
    plant_roles,
)
from aquakin.plant.charts import comparison_chart, compliance_chart, stream_chart
from aquakin.plant.saved.folder import SavedResults, load_results
from aquakin.plant.schedule import PiecewiseConstantSchedule
from aquakin.plant.sbr import SBRAeration, SBRPhase, SBRUnit, StorageReport, storage_report
from aquakin.plant.noise import NoiseRecord, read_noise_record, write_noise_record
from aquakin.plant.recorded_signal import (
    RecordedSignal,
    SignalRecord,
    read_signal_record,
    write_signal_record,
)
from aquakin.plant.sensor import Sensor
from aquakin.plant.separators import IdealThickener
from aquakin.plant.settling import (
    InterfaceSettling,
    LayeredSettling,
    SettlingModel,
)
from aquakin.plant.steady import PTCResult, ptc_forward, solve_steady_state
from aquakin.plant.storage import StorageTank
from aquakin.core.time_expr import (
    TimeExpressionError,
    compile_time_expression,
)
from aquakin.plant.streams import Stream, StreamSeries
from aquakin.plant.takacs import TakacsClarifier
from aquakin.plant.temperature import (
    AlgebraicTemperature,
    HeatBalanceTemperature,
    TemperatureModel,
)
from aquakin.plant.translators import (
    IdentityTranslator,
    ParameterizedTranslator,
    StateTranslator,
    UnitScalingTranslator,
)
from aquakin.plant.units import AssumedUnits, FlowContext, StatelessUnit, Unit
from aquakin.plant.units_check import PlantUnitIssue, PlantUnitsReport
from aquakin.plant.washed_out import WashedOutWarning
from aquakin.plant.metrics import (
    aeration_energy,
    carbon_mass,
    derived_BOD,
    derived_COD,
    derived_TKN,
    derived_TSS,
    effluent_averages,
    effluent_quality_index,
    heating_energy,
    mixing_energy,
    operational_cost_index,
    operational_cost_index_bsm2,
    pumping_energy,
    pumping_energy_bsm2,
    time_average,
)
from aquakin.plant.ghg import (
    CarbonFootprint,
    carbon_footprint,
    co2e_from_energy,
    methane_to_co2e,
    n2o_n_to_co2e,
    stripped_n2o,
)
from aquakin.plant.cost import CostFactors, OperatingCost, operating_cost

# Imported after the base units (they import the plant submodules above).
from aquakin.plant.a2o import (
    A2O_WARM_REACTOR_COMPOSITION,
    FerricDose,
    a2o_influent,
    a2o_warm_start,
    build_a2o,
)

# Imported last: the BSM evaluators pull in the bsm subpackage (build_bsm1 etc.),
# which imports the plant submodules above -- so the base units must load first.
from aquakin.plant.bsm.evaluation import (
    BSM1Evaluation,
    BSM2Evaluation,
    direct_n2o_emission,
    evaluate_bsm1,
    evaluate_bsm2,
)

__all__ = [
    "A2O_WARM_REACTOR_COMPOSITION",
    "ADM1DigesterUnit",
    "ADM1toASM1",
    "ASM1toADM1",
    "ActivatedSludgeSizing",
    "ActivatedSludgeTank",
    "Aeration",
    "AerationDesignPoint",
    "AerationSystem",
    "AlgebraicTemperature",
    "AssumedUnits",
    "BSM1Evaluation",
    "BSM2Evaluation",
    "CSTRUnit",
    "CarbonFootprint",
    "ChlorineContactUnit",
    "CompiledPlant",
    "ComponentBalance",
    "Connection",
    "CostFactors",
    "DesignFlowWarning",
    "DosingUnit",
    "EvaluationSettings",
    "ExpressionController",
    "FerricDose",
    "FlowContext",
    "FlowParameterized",
    "FlowSetpoint",
    "HeadspaceDigesterUnit",
    "HeatBalanceTemperature",
    "HydraulicDelayUnit",
    "IFASUnit",
    "IdealClarifier",
    "IdealThickener",
    "IdentityTranslator",
    "InfluentExpression",
    "InfluentFractions",
    "InfluentRangeWarning",
    "InfluentSeries",
    "InterfaceSettling",
    "LayeredSettling",
    "Limit",
    "LimitResult",
    "MBBRUnit",
    "MBRUnit",
    "MassBalance",
    "Measure",
    "MeasureSyntaxError",
    "MixerUnit",
    "NoDigesterError",
    "NoModelError",
    "NoiseConfig",
    "NoiseRecord",
    "OperatingCost",
    "PIController",
    "PTCResult",
    "ParameterLayout",
    "ParameterizedTranslator",
    "PiecewiseConstantSchedule",
    "Plant",
    "PlantAdjointTrajectory",
    "PlantCheck",
    "PlantEvaluation",
    "PlantObservable",
    "PlantSensitivitySettings",
    "PlantSolution",
    "PlantUnitIssue",
    "PlantUnitsReport",
    "PrimaryClarifier",
    "RatioSplitter",
    "Reagent",
    "RecordedSignal",
    "ResultsError",
    "SBRAeration",
    "SBRPhase",
    "SBRUnit",
    "SavedResults",
    "Sensor",
    "SensorSet",
    "SetpointSplitter",
    "SettlingModel",
    "SignalRecord",
    "SludgeMetrics",
    "SpecError",
    "SpecWarning",
    "StateTranslator",
    "StatelessUnit",
    "SteadyStateResult",
    "StorageReport",
    "StorageTank",
    "Stream",
    "StreamSeries",
    "TakacsClarifier",
    "TankZone",
    "TemperatureModel",
    "ThresholdSplitter",
    "TimeExpressionError",
    "UVUnit",
    "Unit",
    "UnitScalingTranslator",
    "UnitsError",
    "UnknownPortError",
    "UnknownUnitError",
    "WashedOutWarning",
    "WiringError",
    "a2o_influent",
    "a2o_warm_start",
    "aeration_energy",
    "blower_airflow_total",
    "blower_energy",
    "blower_power_kw",
    "build_a2o",
    "calibrate_plant",
    "carbon_footprint",
    "carbon_mass",
    "channel_name",
    "characterize_influent",
    "check_limit",
    "check_spec",
    "co2e_from_energy",
    "comparison_chart",
    "compile_time_expression",
    "compliance_chart",
    "composition_expression",
    "ct_log_removal",
    "ct_value",
    "derived_BOD",
    "derived_COD",
    "derived_TKN",
    "derived_TSS",
    "design_summary",
    "direct_n2o_emission",
    "effluent_averages",
    "effluent_quality_index",
    "evaluate_bsm1",
    "evaluate_bsm2",
    "evaluate_plant",
    "fractionate",
    "heating_energy",
    "load_results",
    "load_spec_file",
    "mass_balance",
    "methane_to_co2e",
    "mixing_energy",
    "n2o_n_to_co2e",
    "operating_cost",
    "operational_cost_index",
    "operational_cost_index_bsm2",
    "oxygen_saturation",
    "parse_measure",
    "plant_fisher_information",
    "plant_profile_likelihood",
    "plant_rank_sensor_sets",
    "plant_roles",
    "ptc_forward",
    "pumping_energy",
    "pumping_energy_bsm2",
    "read_influent_csv",
    "read_influent_table",
    "read_noise_record",
    "read_signal_record",
    "required_airflow",
    "size_activated_sludge",
    "sludge_metrics",
    "solve_steady_state",
    "spec_changes",
    "spec_fingerprint",
    "spec_inputs",
    "storage_report",
    "stream_chart",
    "stripped_n2o",
    "t10_from_baffling",
    "t10_from_rtd",
    "time_average",
    "uv_dose",
    "uv_log_inactivation",
    "write_influent_table",
    "write_noise_record",
    "write_signal_record",
    "write_spec",
]
