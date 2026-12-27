"""Public-API signature contract + calling-convention smoke (fast gate).

These guard the failure class behind the incident fixed in
``tests/integration/test_asm_family.py`` (a reactor ``solve`` signature changed
so ``params`` became keyword-only; the only tests exercising the old positional
convention were ``slow``-marked, so the break passed the PR fast gate and
surfaced only after merge). The tests here run in the **fast gate** and:

1. pin the public calling contract via :func:`inspect.signature` -- so any
   signature change to a hot method lights up the PR immediately, forcing the
   author to reconcile every caller (including ``slow``/``validation``-only
   ones) in the same change; and
2. execute the documented calling conventions on the tiny A->B model, so a
   break in how keyword arguments thread through is caught fast, not at merge.

They are deliberately cheap (the 2-species toy model), so they belong in the
fast gate where signature drift must be caught.
"""

import importlib
import inspect

import jax.numpy as jnp
import pytest

import aquakin
from aquakin.integrate.batch import BatchReactor
from aquakin.integrate.biofilm import BiofilmReactor
from aquakin.integrate.cfd import CFDReactor
from aquakin.integrate.dispersed_flow import DispersedFlowReactor, TanksInSeries
from aquakin.integrate.particle import ParticleTrackReactor
from aquakin.integrate.pfr import PlugFlowReactor
from aquakin.plant.plant import Plant

# Every reactor exposes solve(); these are the shipped reactor types.
_REACTORS = [
    BatchReactor,
    PlugFlowReactor,
    BiofilmReactor,
    ParticleTrackReactor,
    DispersedFlowReactor,
    TanksInSeries,
]
# solve_sensitivity is implemented on the continuous reactors only (not the
# Lagrangian particle-track reactor).
_SENS_REACTORS = [
    BatchReactor,
    PlugFlowReactor,
    BiofilmReactor,
    DispersedFlowReactor,
    TanksInSeries,
]


# The arguments of 0.6.0, in order, of the constructors that have gained one since.
_POSITIONAL_ORDER_0_6_0 = {
    "InfluentFractions": (
        "f_sccod f_scod f_su f_xu f_oho f_xe f_cu f_snh iN_sb iN_xb iN_xp caco3_eq default_alkalinity_mol"
    ),
    "SBRUnit": (
        "name model phases full_volume feed_flow decant_flow settling particulate_species initial_fraction "
        "conditions do_sat oxygen_species initial_concentrations cycle_origin input_port output_port feed "
        "storage_volume storage_initial_fraction storage_initial_concentrations overflow_port waste_flow waste_port"
    ),
    "TakacsClarifier": (
        "name model area height overflow_Q underflow_Q n_layers feed_layer init_underflow_Q init_feed_tss "
        "particulate_species settling_params tss_factors composition_mode soluble_holdup interface_flux "
        "input_port overflow_port underflow_port size_parameters constants"
    ),
    "InfluentExpression": "model Q composition T units time_unit clock",
}


@pytest.mark.parametrize("name", _POSITIONAL_ORDER_0_6_0)
def test_a_new_argument_comes_after_those_of_0_6_0(name):
    """A call by position written for 0.6.0 gives each value to the same argument: one
    added since then goes at the end, or every later value moves to the wrong one."""
    order = _POSITIONAL_ORDER_0_6_0[name].split()
    cls = getattr(importlib.import_module("aquakin.plant"), name)
    positional = [
        p.name
        for p in inspect.signature(cls).parameters.values()
        if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    ]
    assert positional[: len(order)] == order


@pytest.mark.parametrize("cls", _REACTORS)
def test_reactor_solve_keeps_params_keyword_only(cls):
    """The cross-reactor solve contract: ``C0`` is the leading positional and
    ``params`` is KEYWORD_ONLY. This is exactly the invariant whose violation
    caused the post-merge break -- a parameter vector passed positionally would
    otherwise land in a ``t_span``/``t_eval`` slot. Pinning it here makes any
    future reorder fail on the PR, not after merge."""
    params = inspect.signature(cls.solve).parameters
    assert "C0" in params and "params" in params, (
        f"{cls.__name__}.solve lost C0/params"
    )
    positional = [
        n for n, p in params.items()
        if n != "self"
        and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    assert positional and positional[0] == "C0", (
        f"{cls.__name__}.solve must take C0 first positionally; got {positional}"
    )
    assert params["params"].kind is inspect.Parameter.KEYWORD_ONLY, (
        f"{cls.__name__}.solve 'params' must stay KEYWORD_ONLY so it can never be "
        "filled by a stray positional argument"
    )


@pytest.mark.parametrize("cls", _SENS_REACTORS)
def test_reactor_solve_sensitivity_contract(cls):
    """solve_sensitivity keeps ``sens_params`` keyword-only and still takes
    ``C0``/``params``. ``params`` is now KEYWORD_ONLY too, harmonized with
    ``solve`` so it can never be filled by a stray positional argument (the same
    invariant, and the same failure class, as ``solve``)."""
    params = inspect.signature(cls.solve_sensitivity).parameters
    assert "C0" in params and "params" in params
    assert "sens_params" in params, f"{cls.__name__}.solve_sensitivity lost sens_params"
    assert params["sens_params"].kind is inspect.Parameter.KEYWORD_ONLY
    positional = [
        n for n, p in params.items()
        if n != "self"
        and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    assert positional and positional[0] == "C0", (
        f"{cls.__name__}.solve_sensitivity must take C0 first positionally; got {positional}"
    )
    assert params["params"].kind is inspect.Parameter.KEYWORD_ONLY, (
        f"{cls.__name__}.solve_sensitivity 'params' must stay KEYWORD_ONLY so it can "
        "never be filled by a stray positional argument (harmonized with solve)"
    )
    # Every reactor takes its sensitivity tolerances one way: a SensitivityConfig.
    assert params["options"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["options"].default == aquakin.SensitivityConfig()
    loose = {"sens_rtol", "sens_atol", "param_scale", "shared_factor"} & set(params)
    assert not loose, f"{cls.__name__}.solve_sensitivity takes {sorted(loose)} loose"


def test_plant_solve_contract():
    """Plant.solve keeps the surface a calibration / dynamic run depends on:
    ``t_span`` leads the positionals, ``params`` is accepted, and the
    operationally-important ``y0`` (warm start), ``integrator`` (step config) and
    ``diff`` (autodiff config) are KEYWORD_ONLY so they can't be shifted by a
    positional argument."""
    params = inspect.signature(Plant.solve).parameters
    for name in ("params", "t_span", "t_eval", "y0", "integrator", "diff"):
        assert name in params, f"Plant.solve lost '{name}'"
    positional = [
        n for n, p in params.items()
        if n != "self"
        and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    assert positional[0] == "t_span", (
        f"Plant.solve must take t_span first positionally; got {positional}"
    )
    for name in ("y0", "integrator", "diff"):
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY, (
            f"Plant.solve '{name}' must stay KEYWORD_ONLY"
        )


# Every reactor constructor, built on the tiny A->B model with ``**extra``
# keyword arguments (no solve, so building one costs nothing).
_COND = aquakin.SpatialConditions.uniform(1, T=293.15)
_TRACK = aquakin.Track(t=jnp.asarray([0.0, 1.0]), fields={"T": jnp.asarray([293.15, 293.15])})
_BUILDERS = {
    BatchReactor: lambda m, **kw: BatchReactor(m, _COND, **kw),
    PlugFlowReactor: lambda m, **kw: PlugFlowReactor(m, _COND, 3, 1.0, 1.0, **kw),
    BiofilmReactor: lambda m, **kw: BiofilmReactor(
        m, _COND, n_layers=2, thickness=8e-4, area_per_volume=50.0,
        diffusivity=1e-4, boundary_layer=1e-4, **kw,
    ),
    ParticleTrackReactor: lambda m, **kw: ParticleTrackReactor(m, _TRACK, **kw),
    CFDReactor: lambda m, **kw: CFDReactor(m, **kw),
    DispersedFlowReactor: lambda m, **kw: DispersedFlowReactor(
        m, _COND, aquakin.AxialGeometry(1.0, 5), 1.0, dispersion=0.01, **kw,
    ),
    TanksInSeries: lambda m, **kw: TanksInSeries(m, _COND, 5, 1.0, **kw),
}


@pytest.mark.parametrize("cls", list(_BUILDERS))
def test_reactor_takes_solver_settings_as_one_keyword(cls):
    """Every reactor takes its solver configuration as one keyword-only
    ``settings=SolverSettings()``, and none takes the loose ``rtol`` / ``atol``
    / ``integrator`` / ``diff`` keywords, so the two spellings cannot coexist."""
    params = inspect.signature(cls.__init__).parameters
    assert params["settings"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["settings"].default == aquakin.SolverSettings()
    loose = {"rtol", "atol", "integrator", "diff"} & set(params)
    assert not loose, f"{cls.__name__}.__init__ takes the loose keywords {sorted(loose)}"


@pytest.mark.parametrize("keyword", ["rtol", "atol", "integrator", "diff"])
@pytest.mark.parametrize("cls", list(_BUILDERS))
def test_reactor_rejects_loose_solver_keywords(simple_model, cls, keyword):
    """The loose spelling is a ``TypeError`` that says where the setting goes."""
    with pytest.raises(TypeError) as error:
        _BUILDERS[cls](simple_model, **{keyword: None})
    assert str(error.value) == (
        f"{cls.__name__}() takes {keyword} in settings=SolverSettings(...): "
        f"pass settings=aquakin.SolverSettings({keyword}=...)."
    )


def test_every_loose_solver_keyword_given_is_named(simple_model):
    with pytest.raises(TypeError, match=r"SolverSettings\(rtol=\.\.\., diff=\.\.\.\)\.$"):
        aquakin.BatchReactor(simple_model, None, diff=None, rtol=1e-8)
    with pytest.raises(TypeError, match=r"^integrate_ensemble\(\) takes atol in settings="):
        aquakin.integrate_ensemble(simple_model, {}, None, None, atol=1e-8)


def test_another_unknown_reactor_keyword_keeps_pythons_error(simple_model):
    with pytest.raises(TypeError, match="unexpected keyword argument 'tolerance'"):
        aquakin.BatchReactor(simple_model, None, tolerance=1e-8)


def test_integrate_ensemble_takes_solver_settings_as_one_keyword():
    """``integrate_ensemble`` passes one ``settings=`` to every track's reactor,
    with no loose ``rtol`` / ``atol`` / ``integrator`` / ``diff`` keywords."""
    params = inspect.signature(aquakin.integrate_ensemble).parameters
    assert params["settings"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["settings"].default == aquakin.SolverSettings()
    assert not {"rtol", "atol", "integrator", "diff"} & set(params)


@pytest.mark.parametrize("cls", list(_BUILDERS))
def test_reactor_reads_its_solver_settings(simple_model, cls):
    """The fields of ``settings`` reach the reactor's solver attributes."""
    integrator = aquakin.IntegratorConfig(order=5, dtmax=0.25, max_steps=1234)
    diff = aquakin.DifferentiationConfig(mode="forward", method="through_solve")
    r = _BUILDERS[cls](
        simple_model,
        settings=aquakin.SolverSettings(rtol=1e-9, atol=1e-11, integrator=integrator, diff=diff),
    )
    assert (r.rtol, r.order, r.dtmax, r.max_steps) == (1e-9, 5, 0.25, 1234)
    assert r.integrator is integrator and r.diff is diff
    assert type(r.adjoint).__name__ == "DirectAdjoint"
    assert jnp.all(jnp.asarray(r.atol) == 1e-11)


def test_every_reactor_has_check_gradient_finite():
    """All reactors expose the reverse-gradient finiteness guard (the
    GradientCheckMixin surface), so the DIY-loss footgun is guardable anywhere."""
    for cls in _REACTORS:
        assert hasattr(cls, "check_gradient_finite")


def test_batch_solve_documented_call_forms_execute(simple_model):
    """The documented BatchReactor.solve call forms actually run on the tiny
    A->B model -- a fast behavioural smoke that catches a kwarg no longer
    threading through (which a pure signature check would miss)."""
    cond = aquakin.SpatialConditions.uniform(1, T=293.15)
    r = BatchReactor(simple_model, cond)
    C0 = jnp.asarray([1.0, 0.0])
    p = simple_model.default_parameters()
    t_eval = jnp.linspace(0.0, 1.0, 3)
    # keyword params + keyword t_span/t_eval (the README/quickstart form)
    s1 = r.solve(C0, params=p, t_span=(0.0, 1.0), t_eval=t_eval)
    # positional t_span and t_eval, default params
    s2 = r.solve(C0, (0.0, 1.0), t_eval)
    assert jnp.all(jnp.isfinite(s1.C)) and jnp.all(jnp.isfinite(s2.C))
    # passing params positionally must be rejected (it is keyword-only) -- this is
    # precisely the call shape the post-merge incident used.
    with pytest.raises(TypeError, match="takes from 3 to 4 positional arguments"):
        r.solve(C0, p, (0.0, 1.0), t_eval)


def test_batch_solve_sensitivity_executes(simple_model):
    """solve_sensitivity runs with its documented (C0, t_span, t_eval,
    params=..., sens_params=...) form and returns a finite sensitivity of the
    right shape."""
    cond = aquakin.SpatialConditions.uniform(1, T=293.15)
    r = BatchReactor(simple_model, cond)
    C0 = jnp.asarray([1.0, 0.0])
    p = simple_model.default_parameters()
    sol, S = r.solve_sensitivity(
        C0, (0.0, 1.0), jnp.linspace(0.0, 1.0, 3), params=p, sens_params=[0],
    )
    assert S.shape == (3, simple_model.n_species, 1)
    assert jnp.all(jnp.isfinite(S))
    # params is keyword-only: passing it positionally now lands in the t_span
    # slot and must be rejected (the same guard as solve).
    with pytest.raises(TypeError, match="missing 1 required keyword-only argument: 'params'"):
        r.solve_sensitivity(C0, p, (0.0, 1.0), sens_params=[0])


# ---------------------------------------------------------------------------
# Public export-surface contract (issue #477)
#
# The package exposes a two-tier public API: the flat ``aquakin`` namespace is a
# *curated* set of the common entry points, and each domain subpackage
# (``aquakin.plant`` / ``aquakin.integrate`` / ``aquakin.utils``) is the
# *complete* surface for its domain. These tests pin that contract so the two
# tiers cannot silently drift apart (the incident that motivated them: a
# duplicate ``__all__`` entry, and ``aquakin.integrate`` exporting one reactor
# but not its siblings).
# ---------------------------------------------------------------------------

_SUBPACKAGES = ("aquakin.integrate", "aquakin.plant", "aquakin.utils")


def _all_names(module_name):
    mod = importlib.import_module(module_name)
    return mod, list(getattr(mod, "__all__", []))


@pytest.mark.parametrize("module_name", ("aquakin",) + _SUBPACKAGES)
def test_all_is_unique(module_name):
    """No ``__all__`` lists a name twice (the duplicate-entry footgun)."""
    _, names = _all_names(module_name)
    dupes = sorted({n for n in names if names.count(n) > 1})
    assert not dupes, f"{module_name}.__all__ has duplicate entries: {dupes}"


@pytest.mark.parametrize("module_name", ("aquakin",) + _SUBPACKAGES)
def test_all_entries_resolve(module_name):
    """Every advertised name is actually importable from that module."""
    mod, names = _all_names(module_name)
    missing = [n for n in names if not hasattr(mod, n)]
    assert not missing, f"{module_name}.__all__ names not present on the module: {missing}"


@pytest.mark.parametrize("subpackage", _SUBPACKAGES)
def test_top_level_exports_are_mirrored_by_their_subpackage(subpackage):
    """Every top-level export that *originates* in a domain subpackage is also
    listed in that subpackage's own ``__all__``.

    This is the completeness invariant: the flat namespace may carry only a
    subset, but a subpackage must never omit a name the top level re-exports
    from it (which is exactly how ``integrate`` came to export ``CFDReactor``
    but not ``BiofilmReactor``). The reverse is deliberately *not* required --
    a subpackage may expose more than the curated top level (e.g.
    ``aquakin.utils.to_latex`` or ``aquakin.plant.DosingUnit``).
    """
    sub, sub_all = _all_names(subpackage)
    sub_all = set(sub_all)
    prefix = subpackage + "."
    missing = []
    for name in aquakin.__all__:
        obj = getattr(aquakin, name)
        origin = getattr(obj, "__module__", "")
        if origin == subpackage or origin.startswith(prefix):
            if name not in sub_all:
                missing.append(name)
    assert not missing, (
        f"{subpackage}.__all__ is missing names the top level re-exports from "
        f"it: {sorted(missing)}"
    )


def test_every_catalogue_unit_class_is_exported_from_plant():
    """Each unit kind in the catalogue builds a class ``aquakin.plant`` exports.

    A user who builds a flowsheet from Python rather than a spec reaches the
    unit classes through ``aquakin.plant``; a catalogue kind whose class is
    missing there can be used from a spec but not imported by its public name.
    """
    import aquakin.plant
    from aquakin.plant.catalog import unit_kinds

    exported = set(aquakin.plant.__all__)
    missing = {}
    for kind_name, kind in unit_kinds().items():
        parts = kind.python_class.split(".")
        # The path is ``module.Class`` or ``module.Class.factory``: the class
        # name is the first segment after the longest importable module.
        for split in range(len(parts) - 1, 0, -1):
            try:
                importlib.import_module(".".join(parts[:split]))
            except ModuleNotFoundError:
                continue
            class_name = parts[split]
            break
        if class_name not in exported:
            missing[kind_name] = class_name
    assert not missing, f"catalogue unit classes not exported from aquakin.plant: {missing}"


@pytest.mark.parametrize(
    ("function", "name"),
    [
        (aquakin.calibrate, "calibrate"),
        (aquakin.profile_likelihood, "profile_likelihood"),
        (aquakin.fisher_information, "fisher_information"),
        (aquakin.rank_experiments, "rank_experiments"),
        (aquakin.optimize_experiment, "optimize_experiment"),
        (aquakin.plant.Plant.calibrate, "Plant.calibrate"),
        (aquakin.plant.plant_fisher_information, "plant_fisher_information"),
        (aquakin.plant.plant_rank_sensor_sets, "plant_rank_sensor_sets"),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_the_former_use_priors_names_its_replacement(function, name):
    """Every function that took ``use_priors=`` says how ``priors=`` spells it."""
    assert "priors" in inspect.signature(function).parameters
    with pytest.raises(TypeError) as error:
        function(None, use_priors=False)
    assert str(error.value) == (
        f"{name}() takes use_priors in priors=: pass priors=None for no priors, or "
        "priors=aquakin.PriorConfig() for the model's own "
        "(PriorConfig(extra={name: (mean, std)}, use_model=False) for only yours)."
    )
