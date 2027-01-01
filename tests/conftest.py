"""Shared pytest fixtures."""

import inspect
import os
from pathlib import Path

import pytest
from hypothesis import settings

import aquakin
from aquakin.core.rational import rational_system
from aquakin.integrate.calibration.config import _SweepPoint

from . import jit_maps, mem_watchdog
from .decay_fits import A0 as DECAY_A0
from .decay_fits import SIGMA as DECAY_SIGMA
from .decay_fits import K as DECAY_K

FIXTURES = Path(__file__).parent / "fixtures"
EXAMPLES = Path(__file__).parent.parent / "examples"

# Hypothesis profiles. The default is derandomized, so the fast gate draws the
# same examples on every run and a failure reproduces on any machine (a test
# that fails only sometimes is a bug, `.claude/rules/tests.md`); with a fixed
# seed there is nothing for the example database to replay, so it is off.
# ``pytest --hypothesis-profile=explore`` searches far more examples at random
# when hunting for a counterexample. No deadline in either: the first call of a
# JAX operation compiles it, so one example's time says nothing about the code.
settings.register_profile("default", derandomize=True, database=None, deadline=None, max_examples=50)
settings.register_profile("explore", max_examples=2000, deadline=None)
settings.load_profile("default")

# Each shipped model with a TSS state: that state's name and, per particulate,
# the parameter converting it to TSS (iTSS_* in ASM2d, iSS_* in ASM3).
TSS_FACTOR_PARAMS = {
    "asm3": ("XSS", {"XI": "iSS_XI", "XS": "iSS_XS", "XH": "iSS_BM", "XA": "iSS_BM",
                     "XSTO": "iSS_STO"}),
    "asm2d": ("XTSS", {"XI": "iTSS_XI", "XS": "iTSS_XS", "XH": "iTSS_BM", "XPAO": "iTSS_BM",
                       "XAUT": "iTSS_BM", "XPP": "iTSS_XPP", "XPHA": "iTSS_XPHA"}),
    "asm2d_tud": ("XTSS", {"XI": "iTSS_XI", "XS": "iTSS_XS", "XH": "iTSS_BM",
                           "XPAO": "iTSS_BM", "XA": "iTSS_BM", "XPP": "iTSS_PP",
                           "XPHA": "iTSS_PHA", "XGLY": "iTSS_GLY"}),
    "asm3_biop": ("XTSS", {"XI": "iTSS_XI", "XS": "iTSS_XS", "XH": "iTSS_BM",
                           "XPAO": "iTSS_BM", "XA": "iTSS_BM", "XPP": "iTSS_XPP",
                           "XPHA": "iTSS_XSTO", "XSTO": "iTSS_XSTO"}),
}

# Fire the memory watchdog at most once per worker process, so an over-limit
# shard reports a single clear failure at the crossing point rather than
# flooding the log with one failure per remaining test.
_watchdog_fired = False


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item, nextitem):
    """Run :func:`check_memory` once the item's own teardown has finished.

    Failing before that would leave the item half torn down, and pytest would
    then refuse the next test's setup ("previous item was not torn down
    properly"), blaming a second, innocent test for the same warning.
    """
    result = yield
    check_memory(item)
    return result


def check_memory(item):
    """Fail loudly when a shard's free memory hits the floor (see mem_watchdog).

    Runs after every test; a no-op unless ``AQUAKIN_TEST_MEM_WATCHDOG=1`` and
    the runner is genuinely low on memory. Turns the otherwise-silent OOM
    runner reclaim into a named failure.
    """
    global _watchdog_fired
    if _watchdog_fired or not mem_watchdog.watchdog_enabled():
        return
    available = mem_watchdog.mem_available_mb()
    floor = mem_watchdog.mem_floor_mb()
    if mem_watchdog.watchdog_should_fire(available, floor):
        _watchdog_fired = True
        pytest.fail(mem_watchdog.watchdog_message(item.nodeid, available, floor), pytrace=False)


@pytest.fixture(scope="module", autouse=True)
def _release_compiled_programs_after_each_module(request):
    """After each test module, drop JAX's compiled programs (see
    ``tests/jit_maps.py``), and fail the module if it ended holding most of
    the memory mappings a process may have.

    A worker otherwise keeps every program it has compiled, so its memory
    follows everything it has run and a shard of four workers outgrows a
    runner; released per module, a worker is bounded by its largest module.
    The mappings are counted before the release, so the check sees what the
    module itself built up (``jit_maps.module_mapping_problem``).
    """
    yield
    problem = jit_maps.module_mapping_problem(request.node.nodeid)
    jit_maps.release_compiled_programs()
    if problem is not None:
        pytest.fail(problem, pytrace=False)


@pytest.fixture(scope="session", autouse=True)
def _no_release_inside_a_module():
    """Turn off the release of traces a plant's compiles set off
    (``aquakin/integrate/trace_release.py``): it would fall in whichever test
    made the twentieth program, and a test that nothing compiles again would
    fail now and then. Every module's end releases them instead."""
    from aquakin.integrate import trace_release

    trace_release.PROGRAMS_BETWEEN = float("inf")
    trace_release.MAPS_SHARE = float("inf")


# The duration event JAX records for every XLA compilation.
_BACKEND_COMPILE = "/jax/core/compile/backend_compile_duration"


@pytest.fixture
def xla_compiles():
    """A list that gains one entry per XLA compilation while the test runs."""
    import jax

    compiles = []

    def listener(event, duration, **kwargs):
        if event == _BACKEND_COMPILE:
            compiles.append(duration)

    jax.monitoring.register_event_duration_secs_listener(listener)
    yield compiles
    jax.monitoring.unregister_event_duration_listener(listener)


@pytest.fixture(scope="session")
def simple_model():
    """Load the simple A -> B test model, once per session.

    The compiled-solve caches key on the model's identity, so one shared model
    lets every test reuse a solve another test already compiled. Do not mutate
    it: a test that needs to change the model loads its own copy.
    """
    return aquakin.load_model_from_file(FIXTURES / "simple_model.yaml")


@pytest.fixture(scope="module")
def chemostat_kg():
    """The Monod chemostat model with concentrations in kg/m3."""
    return aquakin.load_model_from_file(FIXTURES / "monod_chemostat_kg.yaml")


@pytest.fixture(scope="session")
def ozone_demand_model():
    """The worked example's model: a fast, limited ozone demand and a slow one."""
    return aquakin.load_model_from_file(EXAMPLES / "ozone_demand.yaml")


@pytest.fixture(scope="session")
def decay_with_prior():
    """The A -> B model with a declared prior far from its rate constant, once
    per session: the reactor and plant tests of when a declared prior applies."""
    return aquakin.load_model_from_file(FIXTURES / "decay_with_prior_model.yaml")


@pytest.fixture(scope="session")
def reference_one_model():
    """``A -> B`` at ``k [A]`` with both reference concentrations at 1, so the
    default ``atol`` of each species is ``rtol``, once per session (in
    ``simple_model`` B's reference is 0, and its tight floor controls the error
    of A as well). Do not mutate it."""
    return aquakin.load_model_from_file(FIXTURES / "decay_reference_one.yaml")


@pytest.fixture(scope="session")
def bounded_model():
    """The metal-phosphate minerals with the bounded driver, once per session.
    Do not mutate it."""
    return aquakin.load_model("precipitation_metal_phosphate_bounded")


@pytest.fixture(scope="session")
def temperature_decay_model():
    """A -> B at ``k [A] T / 293.15``: a model whose rate reads its condition,
    once per session (``T`` doubles as a rate multiplier along a track or axis)."""
    return aquakin.load_model_from_file(FIXTURES / "temperature_decay.yaml")


@pytest.fixture(scope="session")
def second_order():
    """The second-order decay model ``A -> B`` at rate ``k [A]^2``
    (``A = A0 / (1 + k A0 t)``), once per session. Do not mutate it."""
    return aquakin.load_model_from_file(FIXTURES / "second_order_decay.yaml")


@pytest.fixture(scope="session")
def math_functions_model():
    """The fixture model exercising exp / log / sqrt / min together, once per
    session. Do not mutate it."""
    return aquakin.load_model_from_file(FIXTURES / "math_functions_model.yaml")


@pytest.fixture(scope="session")
def power_exponent_model():
    """The fixture model whose powers have a parameter and a negated-literal
    exponent, once per session. Do not mutate it."""
    return aquakin.load_model_from_file(FIXTURES / "power_exponent_model.yaml")


@pytest.fixture(scope="session")
def stiff_sewer_model():
    """Load the stiff sewer sulfur-cycle test model, once per session.

    A WATS-based carbon and sulfur model with nitrate-driven sulfide oxidation
    and a positivity limiter: stiff enough that reverse-mode AD through an
    uncapped solve overflows, which is what the stable adjoints and the
    forward-sensitivity solve are tested against. It is a frozen test input,
    not a shipped model. Do not mutate it.
    """
    return aquakin.load_model_from_file(FIXTURES / "wats_sewer_khalil_paper_balanced.yaml")


@pytest.fixture(scope="session")
def bm3_biofilm_model():
    """Load the IWA Benchmark 3 biofilm test model, once per session.

    Three particulate species -- heterotrophs, nitrifiers and inerts -- sharing
    one film depth, over soluble substrate, ammonium and oxygen. It is the
    multispecies input both the IFAS mixing tests and the benchmark validation
    run on. It is a frozen test input, not a shipped model. Do not mutate it.
    """
    return aquakin.load_model_from_file(FIXTURES / "bm3_biofilm.yaml")


@pytest.fixture
def restored_model_cache():
    """Put ``load_model``'s cache back as the test found it.

    A test that calls ``clear_model_cache()`` uses this. The session model
    fixtures (``asm1``, ...) hold the objects the cache held, and a plant or
    spec read later in the same worker loads a model by name: left cleared, the
    cache hands it a second instance, which ``connect`` refuses (#1525).
    ``tests/unit/test_model_cache_isolation.py`` checks every caller uses it.
    """
    from aquakin.schema import loader

    saved = dict(loader._MODEL_CACHE)
    yield
    loader._MODEL_CACHE.clear()
    loader._MODEL_CACHE.update(saved)


# --- Models, conditions and reactors several test modules share -------------
# ``load_model`` caches by name, so the shipped-model fixtures return the one
# object every test of that name already shares; each keeps the scope the
# per-module copies it replaced had, so no test sees a different object.


@pytest.fixture(scope="session")
def asm1():
    """The shipped ASM1."""
    return aquakin.load_model("asm1")


@pytest.fixture(scope="session")
def asm1_kg(asm1):
    """ASM1 with its COD species declared in kgCOD/m3 (its nitrogen still in
    g N/m3): one physical system described on a second basis, for tests that
    a calculation reads the declared units."""
    import dataclasses

    cod = ("SI", "SS", "XI", "XS", "XB_H", "XB_A", "XP")
    units = {**asm1.species_units, **dict.fromkeys(cod, "kgCOD/m3")}
    return dataclasses.replace(asm1, name="asm1_kg", species_units=units)


@pytest.fixture(scope="session")
def adm1():
    """The shipped ADM1."""
    return aquakin.load_model("adm1")


@pytest.fixture(scope="session")
def wats_sewer():
    """The shipped WATS sewer model."""
    return aquakin.load_model("wats_sewer")


@pytest.fixture(scope="session")
def asm2d():
    """The shipped ASM2d."""
    return aquakin.load_model("asm2d")


@pytest.fixture(scope="session")
def asm2d_tud():
    """The shipped TU Delft ASM2d (Meijer 2004)."""
    return aquakin.load_model("asm2d_tud")


@pytest.fixture(scope="session")
def asm2d_chemp():
    """The shipped ASM2d with saturation-driven chemical-P precipitation."""
    return aquakin.load_model("asm2d_chemp")


@pytest.fixture(scope="session")
def struvite_calcite():
    """The shipped ``precipitation_struvite_calcite``."""
    return aquakin.load_model("precipitation_struvite_calcite")


@pytest.fixture(scope="session")
def struvite_calcite_unpaired(tmp_path_factory):
    """``precipitation_struvite_calcite`` without its ion pairs: the unpaired
    speciation its pairing is built on, for the tests of that speciation."""
    path = tmp_path_factory.mktemp("models") / "struvite_calcite_unpaired.yaml"
    path.write_text(
        "extends: precipitation_struvite_calcite\n"
        "model: {name: precipitation_struvite_calcite_unpaired, version: '1.0', "
        "description: The shipped model without ion pairs.}\n"
        "precipitation:\n  ion_pairs: null\n"
    )
    return aquakin.load_model_from_file(path)


@pytest.fixture(scope="session")
def metal_phosphate():
    """The shipped kinetic ``precipitation_metal_phosphate``."""
    return aquakin.load_model("precipitation_metal_phosphate")


@pytest.fixture(scope="session")
def asm3():
    """The shipped ASM3."""
    return aquakin.load_model("asm3")


@pytest.fixture(scope="session")
def asm3_koch():
    """ASM3 loaded with Koch et al.'s (2000) published parameter set."""
    return aquakin.load_model("asm3", parameter_set="koch_2000")


@pytest.fixture(scope="session")
def asm3_biop():
    """The shipped ASM3 with the EAWAG Bio-P module."""
    return aquakin.load_model("asm3_biop")


@pytest.fixture(scope="session")
def nitrogen_hydrolysis():
    """``nitrogen_hydrolysis.yaml`` as an exact rational system, measured
    through ``TKN = N + iX X + iI I``, which its hydrolysis conserves."""
    model = aquakin.load_model_from_file(FIXTURES / "nitrogen_hydrolysis.yaml")
    return rational_system(model, observables={"TKN": "[N] + iX*[X] + iI*[I]"})


@pytest.fixture(scope="session")
def asm3_2step():
    """The shipped two-step nitrification and denitrification ASM3."""
    return aquakin.load_model("asm3_2step")


@pytest.fixture(scope="session")
def asm3_2step_n2o():
    """The shipped two-step-nitrification ASM3 with N2O."""
    return aquakin.load_model("asm3_2step_n2o")


@pytest.fixture(scope="session")
def asm3_2step_n2o_nhx():
    """The shipped asm3_2step_n2o with ammonia oxidation on total ammonium."""
    return aquakin.load_model("asm3_2step_n2o_nhx")


@pytest.fixture(scope="session")
def asmn_n2o():
    """The shipped ASMN with the two-pathway AOB N2O model."""
    return aquakin.load_model("asmn_n2o")


@pytest.fixture(scope="session")
def ozone_bromate():
    """The shipped ozone / bromate model."""
    return aquakin.load_model("ozone_bromate")


@pytest.fixture(scope="session")
def uv_h2o2():
    """The shipped UV/H2O2 model."""
    return aquakin.load_model("uv_h2o2")


@pytest.fixture(scope="module")
def bsm2_asm1():
    """ASM1 with its temperature corrections referenced to BSM2's 15 °C. Built
    once per module: it is a new object each time, as each BSM2 module's own
    copy was."""
    from aquakin.plant.bsm.bsm2 import bsm2_asm1_model

    return bsm2_asm1_model()


@pytest.fixture(scope="module")
def plantwide_core():
    """The plant-wide core model from the examples, once per module (a file
    load is not cached)."""
    return aquakin.load_model_from_file(EXAMPLES / "plantwide" / "models" / "plantwide_core.yaml")


@pytest.fixture(scope="module")
def catalogue_models():
    """The models the catalogue cases name (``tests.catalog_cases.MODEL_FILES``),
    loaded once per module (a file load is not cached)."""
    from aquakin.plant.catalog import load_model_file
    from tests.catalog_cases import MODEL_FILES

    return {k: load_model_file(v) for k, v in MODEL_FILES.items()}


@pytest.fixture(scope="module")
def uniform_conditions():
    """One-location conditions at 293.15 K."""
    return aquakin.SpatialConditions.uniform(T=293.15)


@pytest.fixture(scope="module")
def shared_decay_reactor(simple_model):
    """A batch reactor on the A -> B model, shared by a module's tests (so they
    share its compiled solves)."""
    return aquakin.BatchReactor(simple_model, simple_model.default_conditions())


@pytest.fixture(scope="session")
def zero_order_pair_model():
    """The two independent zero-order productions ``B = k1 t``, ``D = k2 t``
    (linear in the parameters, closed-form least squares), once per session."""
    return aquakin.load_model_from_file(FIXTURES / "zero_order_pair.yaml")


@pytest.fixture(scope="module")
def zero_order_pair(zero_order_pair_model):
    """``(model, reactor)`` for :func:`zero_order_pair_model`; read only."""
    model = zero_order_pair_model
    return model, aquakin.BatchReactor(model, model.default_conditions())


@pytest.fixture(scope="module")
def two_rate_reactor():
    """A batch reactor on ``A -> B`` at the rate ``(k1 + k2) [A]``, of which only the sum
    is seen; read only."""
    model = aquakin.load_model_from_file(FIXTURES / "two_rate_decay.yaml")
    return aquakin.BatchReactor(model, model.default_conditions())


@pytest.fixture
def decay_reactor(simple_model):
    """A batch reactor on the A -> B model, new for each test (its compiled
    solves are its own)."""
    return aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))


@pytest.fixture(scope="module")
def decay_params(simple_model):
    """The A -> B model's parameters at the decay fits' true rate constant."""
    return simple_model.default_parameters().at[0].set(DECAY_K)


@pytest.fixture(scope="session")
def decay_fit(simple_model):
    """Fit k and A0 of A -> B to noise-free observations of A alone.

    Returns ``fit(laplace, *, free_ic=True, n_datasets=1, ic_prior_log_std=None,
    priors=None, a0_start=1.0) -> (result, t_obs)``, memoized on its arguments
    so tests asking for the same fit share one ``calibrate`` call, in any test
    file (the session scope). The tests only read the result
    (``dataclasses.replace`` makes a copy), so sharing it cannot leak a change
    from one test into another. The fits also share one ``_SweepPoint.compiled_cache``,
    so fits that differ only in their Laplace settings, which are not part of
    the compiled objective's key, compile the objective once."""
    import jax.numpy as jnp

    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    true_params = simple_model.default_parameters().at[0].set(DECAY_K)
    t_obs = jnp.linspace(0.5, 12.0, 25)
    sol = reactor.solve(
        jnp.asarray([DECAY_A0, 0.0]), params=true_params, t_span=(0.0, 12.0), t_eval=t_obs
    )
    obs = sol.C_named("A")
    fits = {}
    compiled = {}

    def fit(
        laplace, *, free_ic=True, n_datasets=1, ic_prior_log_std=None, priors=None, a0_start=1.0
    ):
        key = (
            laplace,
            free_ic,
            n_datasets,
            ic_prior_log_std,
            None if priors is None else tuple(sorted(priors.items())),
            a0_start,
        )
        if key not in fits:
            C0 = jnp.asarray([a0_start, 0.0])
            fits[key] = aquakin.calibrate(
                reactor,
                [C0] * n_datasets if n_datasets > 1 else C0,
                observations=[obs] * n_datasets if n_datasets > 1 else obs,
                t_obs=[t_obs] * n_datasets if n_datasets > 1 else t_obs,
                free_params=["A_to_B.k"],
                transforms={"A_to_B.k": "positive_log"},
                observed_species=["A"],
                loss="nll",
                sigma=jnp.asarray(DECAY_SIGMA),
                priors=aquakin.PriorConfig(extra=priors),
                laplace=laplace,
                free_ic=(
                    aquakin.FreeICConfig(["A"], bounds=(0.1, 10.0), prior_log_std=ic_prior_log_std)
                    if free_ic
                    else None
                ),
                optimizer=aquakin.OptimizerConfig(method="gauss_newton"),
                _sweep_point=_SweepPoint(compiled),
            )
        return fits[key], t_obs

    return fit


@pytest.fixture
def make_cstr_plant(simple_model):
    """Build a one-tank plant: a CSTR (V = 100) on the A -> B decay model, fed
    Q = 10 of A = 1 through the influent port ``feed``. Each call returns a new
    plant, with its own caches.

    Small enough to compile and solve in seconds, with a closed-form solution
    (``dA/dt = 0.1 (1 - A) - k A``) and a two-state Jacobian whose only
    off-diagonal entry is the A -> B coupling ``k``.

    ``make(aeration=...)`` gives the tank an :class:`~aquakin.plant.Aeration`
    (on species ``A``, the model having no oxygen), for a plant whose tank is
    actuated through the signal bus.
    """
    import jax.numpy as jnp

    from aquakin.plant import CSTRUnit, Plant
    from aquakin.plant.influent import InfluentSeries

    def make(aeration=None):
        plant = Plant("single_cstr", time_unit="s")
        plant.add_unit(
            CSTRUnit(
                name="tank",
                model=simple_model,
                volume=100.0,
                input_port_names=["inlet"],
                conditions={"T": 293.15},
                aeration=aeration,
            )
        )
        influent = InfluentSeries(
            t=jnp.asarray([0.0, 100.0]),
            Q=jnp.asarray([10.0, 10.0]),
            C=jnp.asarray([[1.0, 0.0], [1.0, 0.0]]),
            model=simple_model,
        )
        plant.add_influent("feed", influent, to="tank.inlet")
        return plant

    return make


@pytest.fixture(scope="session")
def monod_biofilm_model():
    """A Monod biofilm: soluble substrate ``SS`` used by attached biomass
    ``XB``, both in plain g/m3 (no COD declared); loaded once."""
    return aquakin.load_model_from_file(FIXTURES / "monod_biofilm.yaml")


@pytest.fixture(scope="session")
def sbr_model():
    """The A -> B decay model with a COD content on both species (so a plant's
    mass balance can be read), for the small SBR plant; loaded once."""
    return aquakin.load_model_from_file(FIXTURES / "sbr_decay_model.yaml")


#: The small SBR's fill-only feed: 10 m3/s during the first 5 s of each 27 s
#: cycle and nothing otherwise (``step`` is 1 from zero up).
SMALL_SBR_FILL_ONLY_Q = "10*(1 - step(mod(t, 27) - 5))"
#: The same volume per cycle, arriving continuously (50 m3 over 27 s).
SMALL_SBR_CONTINUOUS_Q = 50.0 / 27.0


@pytest.fixture(scope="session")
def make_small_sbr_plant(sbr_model):
    """Build a one-SBR plant on the A -> B decay model (in seconds, B taken as
    the settling particulate): a heel of 50 m3 and 50 m3 fed and decanted each
    27 s cycle of fill / react / settle / decant / idle. Each call returns a new
    plant; it compiles and solves in seconds.

    ``make(feed="batch")`` feeds 10 m3/s of A = 1 during the fill phase only,
    so the tank fills to 100 m3 and decants back to 50 m3. ``feed="continuous"``
    and ``feed="storage"`` (a 60 m3 holding volume, half full) feed the same
    50 m3 per cycle continuously. Keyword arguments replace the SBR's settings;
    ``Q=`` replaces the influent's flow (a number or an expression of time) and
    ``phases=`` the cycle.
    """
    from aquakin.plant import InterfaceSettling, Plant, SBRPhase, SBRUnit
    from aquakin.plant.influent import InfluentExpression

    def make(feed="batch", Q=None, phases=None, **settings):
        phases = phases or [
            SBRPhase("fill", 5.0, feed=True),
            SBRPhase("react", 10.0, mixed=True),
            SBRPhase("settle", 5.0, settle=True),
            SBRPhase("decant", 5.0, decant=True),
            SBRPhase("idle", 2.0),
        ]
        by_mode = {
            "batch": ({"feed_flow": 10.0}, SMALL_SBR_FILL_ONLY_Q),
            "continuous": ({"feed_flow": None}, SMALL_SBR_CONTINUOUS_Q),
            "storage": ({"feed_flow": 10.0, "storage_volume": 60.0}, SMALL_SBR_CONTINUOUS_Q),
        }
        own, default_Q = by_mode[feed]
        sbr = SBRUnit(
            "sbr",
            sbr_model,
            phases,
            **{
                "full_volume": 100.0,
                "decant_flow": 10.0,
                "settling": InterfaceSettling(v_settle=2.0, area=10.0, remix_rate=1.0),
                "particulate_species": ["B"],
                "initial_fraction": 0.5,
                "conditions": {"T": 293.15},
                "feed": feed,
                **own,
                **settings,
            },
        )
        plant = Plant("small_sbr", time_unit="s")
        plant.add_unit(sbr)
        influent = InfluentExpression(
            sbr_model, Q=default_Q if Q is None else Q, composition={"A": 1.0}
        )
        plant.add_influent("feed", influent, to="sbr.feed")
        return plant

    return make


@pytest.fixture
def cstr_plant(make_cstr_plant):
    """One plant from :func:`make_cstr_plant`."""
    return make_cstr_plant()


# --- Tiering: defer full-plant integration tests to the merge-only `slow` job --
#
# Compiling a stiff solve dominates the test cost; building + integrating the
# full BSM2 plant costs ~30 s to compile, which no caching removes (each is a
# distinct configuration). To keep the PR fast-gate cheap, every test that
# requests one of these "build + solve a full plant" *module fixtures* is marked
# ``slow`` here, so it runs only in the merge-to-main `slow` job. The PR gate
# keeps the cheap coverage of those features -- the unit-level logic tests
# (controller math, storage regimes, schedule, delay, metric kernels), the plant
# *assembly* / flow-resolution checks, and the small-plant smokes in
# test_plant_assembly -- which is where a developer's bug surfaces fastest.
#
# To defer a new plant-solving test, give it (or have it use) one of these
# fixtures, or add its fixture here. An entry is ``<file>::<name>``, the file
# where the fixture is defined, relative to the repository root: a fixture of
# the same name defined elsewhere, or a parametrize argname, is not the slow
# one and leaves a test in the fast tier. A heavy test that does NOT use a
# fixture (e.g. a parametrized ``jax.grad`` check) carries an explicit
# ``@pytest.mark.slow`` in its own file instead.
_SLOW_PLANT_FIXTURES = frozenset({
    "tests/integration/test_bsm2.py::steady",  # open-loop steady-state solve
    "tests/integration/conftest.py::bsm2_open_loop_10d",  # shared 10-day open-loop BSM2 solve
    "tests/integration/test_bsm2_evaluation.py::evaluated",  # EQI/OCI on a solved plant
    "tests/integration/test_bsm2_storage.py::storage_run",
    "tests/integration/test_bsm2_control.py::closed_sol",  # DO closed-loop solve
    "tests/integration/test_bsm2_control.py::open_sol",  # open-loop contrast solve
    "tests/integration/test_bsm2_reject_control.py::control_run",
    "tests/integration/test_bsm2_wastage.py::wastage_run",
    "tests/integration/test_bsm2_hydraulic_delay.py::delay_run",
    "tests/integration/test_bsm2_bypass.py::bypass_run",
    "tests/integration/test_profile.py::growth_setup",  # calibrate + profile_likelihood
})


def fixture_keys(item, root: Path) -> set[str]:
    """``<file>::<name>`` of each fixture a test uses, where it is defined.

    The definition in effect is the last of a name's definitions (a module's
    fixture overrides a conftest's of the same name). A parametrize argname
    is a pseudo-fixture defined inside pytest, outside ``root``, so its key
    matches no entry of :data:`_SLOW_PLANT_FIXTURES`.

    Parameters
    ----------
    item : pytest.Item
        A collected test.
    root : Path
        The repository root the keys' files are relative to.

    Returns
    -------
    set[str]
        One key per fixture name the test requests.
    """
    keys = set()
    info = getattr(item, "_fixtureinfo", None)  # absent on a non-function item
    for name, defs in (info.name2fixturedefs.items() if info else ()):
        source = Path(inspect.getsourcefile(defs[-1].func) or "").resolve()
        keys.add(f"{os.path.relpath(source, root.resolve()).replace(os.sep, '/')}::{name}")
    return keys


def pytest_collection_modifyitems(config, items):
    """Mark any test using a full-plant-solving fixture ``slow`` (see above)."""
    slow = pytest.mark.slow
    root = Path(config.rootpath)
    for item in items:
        if _SLOW_PLANT_FIXTURES & fixture_keys(item, root):
            item.add_marker(slow)


def study_project(tmp_path):
    """A one-tank project with one simulate study, written with aquakin."""
    import aquakin
    from aquakin.plant import CSTRUnit, InfluentSeries, Plant

    m = aquakin.load_model("asm1")
    p = Plant("tank")
    p.add_unit(CSTRUnit("tank", m, 1000.0, ["in"], conditions={"T": 293.15}))
    p.add_influent("feed", InfluentSeries.constant(m, Q=2000.0, SS=60.0, SNH=30.0), to="tank.in")
    project = tmp_path / "project"
    p.to_spec(project / "flowsheet.yaml")
    study = project / "studies" / "short"
    study.mkdir(parents=True)
    (study / "study.yaml").write_text(
        "study:\n  kind: simulate\n  description: half a day\n"
        "  time: {t_span: [0, 0.5], t_eval: {start: 0, stop: 0.5, num: 3}}\n"
        "  streams: [tank]\n"
    )
    return project


@pytest.fixture
def short_study(tmp_path):
    """The one-tank project's (:func:`study_project`) ``short`` study folder."""
    return study_project(tmp_path) / "studies" / "short"


#: A second program that holds a study's run lock until its input closes,
#: reporting progress at each line it reads ("cancelled" once it is stopped).
_HOLD = """
import sys
from pathlib import Path
from aquakin.progress import Cancelled, Progress
from aquakin.study.running import RunLock
with RunLock(Path(sys.argv[1])) as run:
    run.report(Progress("fit", 3, 10, "step 3"))
    print("held", flush=True)
    for line in sys.stdin:
        try:
            run.report(Progress("fit", 4, 10, "step 4"))
        except Cancelled:
            print("cancelled", flush=True)
            break
        print("reported", flush=True)
"""


@pytest.fixture
def hold_run():
    """``hold_run(folder) -> Popen``: another process holding a study's run lock
    (``aquakin/study/running.py``) at a first progress report, "step 3".

    Each line written to its input makes it report again: it answers
    "reported", or "cancelled" once the study was cancelled (and then ends).
    Closing its input ends the run. Every holder is ended at the test's end.
    """
    import subprocess
    import sys

    started = []

    def hold(folder):
        proc = subprocess.Popen(
            [sys.executable, "-c", _HOLD, str(folder)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        started.append(proc)
        assert proc.stdout.readline() == "held\n"
        return proc

    yield hold
    for proc in started:
        if not proc.stdin.closed:
            proc.stdin.close()  # ends a holder still running; a closed one has gone
        proc.wait(60)
        proc.stdout.close()


@pytest.fixture(scope="module")
def shared_cstr_plant(simple_model):
    """The one-tank plant of :func:`make_cstr_plant`, shared by a module's
    tests (so they share its compiled solves). Do not mutate it."""
    from .helpers import single_cstr_plant

    return single_cstr_plant(simple_model)
