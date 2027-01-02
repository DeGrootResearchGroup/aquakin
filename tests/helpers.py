"""Plain helper functions several test modules share.

Fixtures live in ``conftest.py``; a function a test calls directly lives here,
so it is written once (``tests/unit/test_shared_fixtures.py`` fails on a copy).
"""

import io
import json
import os
import subprocess
import sys
import textwrap
import warnings
from fractions import Fraction
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import yaml

import aquakin
from aquakin.core.rational import RationalSystem
from aquakin.core.rational_expr import ONE, Const, Symbol, add, divide, mul, neg
from aquakin.plant import CSTRUnit, Plant
from aquakin.plant._constants import lumped_tss_weights
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.streams import Stream

ROOT = Path(__file__).resolve().parents[1]

FORWARD_MODE_MAX_STEPS = 4096
"""``max_steps`` for a small test reactor differentiated in forward mode through
its solve. The forward-capable adjoint (``DirectAdjoint``) compiles a program
that grows with ``max_steps``: a Gauss-Newton fit of the A -> B decay model
compiles in about 10 s at 4096 and 19 s at the default 100 000, with the same
result. The small models these tests solve take far fewer steps, and a solve
that needed more fails with a max-steps error instead of returning a wrong
value. The library default stays: some real models need it."""


#: Seconds in a day: what a rate per second is multiplied by to give one per day.
SECONDS_PER_DAY = 86400.0

#: A :class:`~aquakin.BiofilmReactor`'s settings that are stated per day.
_BIOFILM_PER_DAY = ("diffusivity", "boundary_diffusivity", "k_att", "k_det", "dilution_rate")


def per_day(settings: dict) -> dict:
    """Biofilm settings with the transport ones, given per second, put per day.

    For a test on a seconds-clock model, whose transport is chosen beside its
    rate constants, while the reactor takes these settings per day.
    """
    return {
        k: v * SECONDS_PER_DAY if k in _BIOFILM_PER_DAY and v is not None else v
        for k, v in settings.items()
    }


class FeedTemperatureDigester(CSTRUnit):
    """A tank that keeps the headspace ``adm1`` carries and, unlike the heated
    digesters, runs at its feed's temperature. No shipped unit does both; it is
    for tests of how such a digester is read."""

    keeps_model_headspace = True


def tank_class(model):
    """The class of a stirred tank that runs ``model``: a shipped ``CSTRUnit``,
    which refuses a model that carries its headspace, or the class above."""
    carries_gas = "gas" in model.species_phases.values()
    return FeedTemperatureDigester if carries_gas else CSTRUnit


def inlet_stream(model, Q):
    """A unit's ``in`` port fed ``Q`` of ``model``'s default concentrations."""
    return {"in": Stream(Q=jnp.asarray(float(Q)), C=model.default_concentrations(), model=model)}


def model_parameters(model, values):
    """``model``'s default parameters with the constants ``values``."""
    params = model.default_parameters()
    for name, value in values.items():
        params = params.at[model.param_index[name]].set(value)
    return params


def constant_feed(net, *, Q=10.0, C=(1.0, 0.0), t_end=100.0):
    """A two-sample influent holding flow ``Q`` and concentrations ``C`` to ``t_end``."""
    return InfluentSeries(
        t=jnp.asarray([0.0, t_end]),
        Q=jnp.asarray([Q, Q]),
        C=jnp.asarray([list(C), list(C)]),
        model=net,
    )


def single_cstr_plant(net):
    """The one-tank plant of ``make_cstr_plant`` (``conftest.py``) on any
    two-species model ``net``: a CSTR (V = 100) fed Q = 10 of ``[1, 0]``."""
    plant = Plant("single_cstr", time_unit="s")
    plant.add_unit(
        CSTRUnit(
            name="tank",
            model=net,
            volume=100.0,
            input_port_names=["inlet"],
            conditions={"T": 293.15},
        )
    )
    influent = InfluentSeries(
        t=jnp.asarray([0.0, 100.0]),
        Q=jnp.asarray([10.0, 10.0]),
        C=jnp.asarray([[1.0, 0.0], [1.0, 0.0]]),
        model=net,
    )
    plant.add_influent("feed", influent, to="tank.inlet")
    return plant


def count_calls(monkeypatch, owner, name):
    """Count every call to the method ``owner.name`` from now on (restored by
    ``monkeypatch``); returns the list each call's arguments are appended to.

    A post-processing step that evaluates once over the whole time grid (one
    ``jax.vmap``) calls it a fixed number of times whatever the number of save
    times; one that loops over the save times calls it once per time.
    """
    calls = []
    original = getattr(owner, name)

    def counting(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, counting)
    return calls


def held_solution(plant, n_t, t_end=1.0, y0=None):
    """A plant solution holding ``y0`` (the plant's initial state by default)
    at ``n_t`` save times evenly spread over ``[0, t_end]``: something to
    post-process at any number of save times without solving."""
    from aquakin.plant.results import PlantSolution

    y0 = plant.initial_state() if y0 is None else jnp.asarray(y0)
    t = jnp.linspace(0.0, t_end, n_t)
    return PlantSolution(t=t, state=jnp.tile(y0, (n_t, 1)), plant=plant, params=plant.default_parameters())


def dosed_tank_plant(asm1):
    """An aerated ASM1 tank fed a time-varying influent through a feedback
    carbon dose: the influent varies over ``[0, 1]`` and the dose flow is a
    control signal, so post-processing rebuilds both at every save time.

    Returns ``(plant, ts, Q, C)``: the plant, with ``tank.out`` registered as
    its effluent, and the influent's sample times, flows and concentrations.
    """
    from aquakin.plant import Aeration, DosingUnit, Reagent

    ts = np.linspace(0.0, 1.0, 9)
    C0 = np.asarray(asm1.concentrations({"SS": 60.0, "SNH": 20.0, "SNO": 5.0}, base="zero"))
    Q = 1000.0 * (1.0 + 0.3 * np.sin(2 * np.pi * ts))
    C = C0[None, :] * (1.0 + 0.2 * np.cos(2 * np.pi * ts))[:, None]
    plant = Plant("dosed_tank", time_unit="d")
    plant.add_unit(
        DosingUnit(
            "carbon",
            Reagent.from_species(asm1, SS=4e5),
            setpoint=1.0,
            measured_species="SNO",
            sensor="tank",
            flow_max=10.0,
        )
    )
    plant.add_unit(
        CSTRUnit(
            "tank",
            asm1,
            1000.0,
            ["in"],
            conditions={"T": 293.15},
            aeration=Aeration(kla=120.0, do_sat=8.0),
        )
    )
    series = InfluentSeries(t=jnp.asarray(ts), Q=jnp.asarray(Q), C=jnp.asarray(C), model=asm1)
    plant.add_influent("feed", series, to="carbon.in")
    plant.connect("carbon", "tank")
    plant.register_stream("effluent", "tank.out")
    return plant, ts, Q, C


def reject_colored_pattern(monkeypatch):
    """Cut a plant's probed and structural sparsity patterns to the diagonal:
    the coloured Jacobian then misses every off-diagonal coupling (a tank's
    A -> B, say), and the guard against the dense Jacobian rejects it."""
    from aquakin.integrate import colored_jacobian
    from aquakin.plant.colored import ColoredJacobianManager

    monkeypatch.setattr(
        colored_jacobian,
        "jacobian_sparsity_pattern",
        lambda rhs, y0, **kw: np.eye(jnp.asarray(y0).shape[0], dtype=bool),
    )
    monkeypatch.setattr(
        ColoredJacobianManager,
        "_structural_plant_pattern",
        lambda self, coupling_mask=None: np.zeros_like(coupling_mask, dtype=bool),
    )


def cstr(name, model, volume=1000.0):
    """A CSTR with one ``inlet`` port at ``model``'s default conditions."""
    return CSTRUnit(
        name,
        model,
        volume=volume,
        input_port_names=["inlet"],
        conditions=model.condition_defaults(),
    )


def batch_reactor(model):
    """A one-location batch reactor on ``model`` at 293.15 K."""
    conditions = aquakin.SpatialConditions.uniform(1, T=293.15)
    return aquakin.BatchReactor(model, conditions)


def decay_observations(model):
    """``C0``, zero observations of every species at three times, and the
    times: the shapes a calibration's argument checks read, with no data."""
    C0 = jnp.array([1.0, 0.0])
    t_obs = jnp.array([0.0, 1.0, 2.0])
    obs = jnp.zeros((3, model.n_species))
    return C0, obs, t_obs


def oh_radical_atol(model):
    """Per-species absolute tolerances with the hydroxyl radical (~1e-12 M) at 1e-20."""
    return model.atol({"OH": 1e-20}, default=1e-12)


def write_yaml(tmp_path, body: str):
    """Write a dedented YAML body to ``net.yaml`` in ``tmp_path``."""
    p = tmp_path / "net.yaml"
    p.write_text(textwrap.dedent(body))
    return p


def serve_lines(*requests) -> list[dict]:
    """Run the editor worker's ``serve`` loop on ``requests`` and return its replies."""
    from aquakin.__main__ import serve

    out = io.StringIO()
    serve(io.StringIO("".join(json.dumps(r) + "\n" for r in requests)), out)
    return [json.loads(line) for line in out.getvalue().splitlines()]


def git(repo, *args):
    """Run ``git -C repo *args`` and return its stripped output."""
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def git_commit(repo, message):
    """Commit nothing with ``message`` in ``repo``; return the new commit's id."""
    git(repo, "commit", "-q", "--allow-empty", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def count_lines(text):
    """The number of lines in ``text``, ignoring blank lines at its end."""
    return len(text.rstrip().splitlines())


def gauss_newton_through_solve_fit(simple_model, mode, param):
    """A Gauss-Newton ``method="through_solve"`` fit of the decay plant's rate
    constant ``param`` to noise-free ``B(t)``, in AD mode ``mode``: the plant,
    the true parameters, the observation times, the data and the fit's
    keyword arguments.

    The data come from a concrete solve of the same plant over the fit's span
    ``(t_obs[0], t_obs[-1])``, passed as ``t_span``, saved on a denser grid that holds ``t_obs``, so
    the compiled solve the fit needs (keyed by the number of save times) is
    first built inside the traced start-gradient Jacobian, after a concrete
    solve has run. That cached solve once closed over an array made inside the
    Jacobian's trace, and every residual call after the first failed with an
    XLA argument-count mismatch."""
    plant = single_cstr_plant(simple_model)
    base = plant.default_parameters()
    t_dense = jnp.linspace(1.0, 20.0, 77)
    t_obs = t_dense[::19]
    sol = plant.solve(t_span=(1.0, 20.0), t_eval=t_dense, params=base)
    obs_B = np.asarray(plant.stream(sol, "tank", base).C_named("B"))[::19]
    fit = dict(
        target="tank",
        observed_channels=["B"],
        t_span=(1.0, 20.0),
        transforms={param: "positive_log"},
        priors=None,
        optimizer=aquakin.OptimizerConfig(method="gauss_newton"),
        diff=aquakin.DifferentiationConfig(mode=mode, method="through_solve"),
    )
    return plant, base, t_obs, obs_B, fit


def random_states(model, n_per_species, zero_share, seed=0):
    """Seeded non-negative states of ``model`` and which entries are zero.

    Each species is drawn on a log scale from 1e-3 to 10 times its default
    concentration (1 where the default is zero), a random ``zero_share`` of
    the entries is set to exactly zero, and block ``i`` of ``n_per_species``
    states has species ``i`` among the zeros. A lumped suspended-solids state
    (``XTSS``) is never zeroed: it is set from the particulates, as the
    reactions keep it.

    Returns
    -------
    C : np.ndarray
        Shape ``(n_per_species * n_species, n_species)``.
    zero : np.ndarray of bool
        The same shape: which entries of ``C`` were set to zero.
    """
    rng = np.random.default_rng(seed)
    default = np.asarray(model.default_concentrations())
    scale = np.where(default > 0, default, 1.0)
    n = model.n_species
    C = scale * 10.0 ** rng.uniform(-3.0, 1.0, size=(n_per_species * n, n))
    zero = rng.random(C.shape) < zero_share
    zero[np.arange(n_per_species * n), np.repeat(np.arange(n), n_per_species)] = True
    tss = [model.species_index[model.lumped_tss]] if model.lumped_tss else []
    zero[:, tss] = False
    C[zero] = 0.0
    if tss:
        weights = lumped_tss_weights(model)
        C[:, tss[0]] = sum(w * C[:, model.species_index[s]] for s, w in weights.items())
    return C, zero


def model_files():
    """The shipped and example model files, repository-relative: every YAML
    document under ``aquakin/models``, the project templates (``aquakin/projects``)
    and ``examples`` with a ``model:`` block (a flowsheet or study file has none)."""
    paths = (
        sorted(ROOT.glob("aquakin/models/*.yaml"))
        + sorted(ROOT.glob("aquakin/projects/**/*.yaml"))
        + sorted(ROOT.glob("examples/**/*.yaml"))
    )
    return [
        p.relative_to(ROOT).as_posix()
        for p in paths
        if isinstance(doc := yaml.safe_load(p.read_text()), dict) and "model" in doc
    ]


def load_model_file(path):
    """The model of a :func:`model_files` entry: a shipped model by name (so the
    cached model is reused), an example model from its file."""
    if path.startswith("aquakin/models/"):
        return aquakin.load_model(Path(path).stem)
    return aquakin.load_model_from_file(ROOT / path)


#: N2's COD per g N relative to ammonium, the reference of the composition
#: tables: three electrons per N, 8 g COD per electron-mole, 14 g N per mole.
#: A nitrogen species below it is more oxidized than N2.
N2_COD_PER_N = -24.0 / 14.0


def with_solids_state(model, C):
    """Concentrations ``C``, ``(n_species,)``, with the model's solids state
    (``XTSS`` / ``XSS``) set to the TSS of its particulates, as a real sludge's
    is: started at zero beside them, it goes negative as they decay."""
    from aquakin.plant._constants import lumped_tss_weights

    weights = lumped_tss_weights(model)
    w = jnp.asarray([weights.get(s, 0.0) for s in model.species])
    return C.at[model.species_index[model.lumped_tss]].set(C @ w)


def published_set(model, name):
    """A shipped published parameter set, by its model and name."""
    return next(s for s in aquakin.parameter_sets(model) if s.name == name)


def published_values(model, name):
    """The values of a published parameter set as the paper gives them, at the
    temperature it gives them for: ``{parameter: value}``."""
    return {k: v.value for k, v in published_set(model, name).values.items()}


def write_study(project: Path, name: str, study: dict) -> Path:
    """Write ``studies/<name>/study.yaml`` of ``project`` holding ``study`` and
    return the study folder."""
    folder = project / "studies" / name
    folder.mkdir(parents=True)
    (folder / "study.yaml").write_text(yaml.safe_dump({"study": study}))
    return folder


# --- hand-built exact rational systems (core/rational.py) -------------------


def exact_state(name):
    """The state symbol ``name`` of a rational expression."""
    return Symbol("state", name)


def exact_param(name):
    """The parameter symbol ``name`` of a rational expression."""
    return Symbol("parameter", name)


def hand_system(name, states, parameters, rhs, *, rates=None, stoichiometry=None):
    """A RationalSystem built by hand.

    By default one pseudo-reaction per state carries that state's right-hand
    side; give ``rates`` and ``stoichiometry`` (shape ``(n_reactions,
    n_species)``) to build the system from reactions instead, with ``rhs``
    their product.
    """
    if rates is None:
        rates = rhs
        stoichiometry = tuple(
            tuple(ONE if i == j else Const(Fraction(0)) for j in range(len(states)))
            for i in range(len(states))
        )
    return RationalSystem(
        model_name=name,
        states=tuple(states),
        parameters=tuple(parameters),
        reaction_names=tuple(f"r{i}" for i in range(len(rates))),
        rates=tuple(rates),
        stoichiometry=tuple(tuple(row) for row in stoichiometry),
        rhs=tuple(rhs),
        conditions={},
        known_parameters={},
        substitutions={},
    )


def monod_system():
    """Batch Monod growth, ``S' = -g / Y``, ``X' = g``, ``g = mu S X / (K + S)``,
    written as one pseudo-reaction per state."""
    S, X = exact_state("S"), exact_state("X")
    mu, K, Y = exact_param("mu"), exact_param("K"), exact_param("Y")
    growth = divide(mul(mu, S, X), add(K, S))
    return hand_system("monod", ["S", "X"], ["mu", "K", "Y"], [neg(divide(growth, Y)), growth])



def default_param(model, name):
    """The default value of parameter ``name`` of ``model``, as a float."""
    return float(model.default_parameters()[model.param_index[name]])


def run_in_ascii_locale(
    script: str, folder: Path, *args: str, unset: tuple[str, ...] = ()
) -> subprocess.CompletedProcess:
    """Run ``script`` in a Python process whose locale encoding is ASCII.

    A text file opened without ``encoding=`` is read or written in the locale
    encoding, which is not UTF-8 on many machines (Windows, a bare ``C``
    locale); such a process shows the difference. The script imports the
    package of this checkout, whatever copy of aquakin is installed, and its
    output is read back as UTF-8.

    Parameters
    ----------
    script : str
        The Python source to run, written to ``folder``.
    folder : Path
        A scratch folder for the script.
    *args : str
        Command-line arguments for the script.
    unset : tuple of str
        Environment variables to remove for the run (``XDG_DATA_HOME``, say,
        for a script that must fall back to its default folder).

    Returns
    -------
    subprocess.CompletedProcess
        The finished process, with ``stdout`` and ``stderr`` as text.
    """
    path = folder / "ascii_locale.py"
    path.write_text(script, encoding="utf-8")
    env = {**os.environ, "LC_ALL": "C", "LANG": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), *filter(None, [os.environ.get("PYTHONPATH")])])
    for name in unset:
        env.pop(name, None)
    return subprocess.run(
        [sys.executable, str(path), *args],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def chained_expressions_model(links: int, width: int, rate: str) -> str:
    """The YAML of a model whose named expressions ``e0 .. e<links-1>`` chain.

    ``e0`` is a sum of ``width`` copies of ``[A]`` (a tree ``width`` levels
    deep) and each later one adds ``width - 1`` more to the one before, so each
    is within ``MAX_DEPTH`` on its own while the chain inlines deeper.

    Parameters
    ----------
    links : int
        How many named expressions the chain has.
    width : int
        How many terms each expression adds.
    rate : str
        The rate expression of the model's one reaction, ``R`` (``A -> ``,
        with the rate constant ``k = 0.1``).

    Returns
    -------
    str
        The model file's text.
    """
    terms = " + ".join(["[A]"] * (width - 1))
    lines = [f'  e0: "[A] + {terms}"']
    lines += [f'  e{i}: "e{i - 1} + {terms}"' for i in range(1, links)]
    return (
        "model: {name: b, description: d}\n"
        "species:\n  - {name: A, units: mol/L, default_concentration: 1.0}\n"
        "conditions: []\nexpressions:\n"
        + "\n".join(lines)
        + f"""
reactions:
  - name: R
    rate: "{rate}"
    parameters: {{k: {{value: 0.1}}}}
    stoichiometry: {{A: -1}}
"""
    )


def write_benchmark_values_as_own(flowsheet):
    """Rewrite a copy of the BSM1 project's ``flowsheet`` as one saved from
    ``build_bsm1(load_model("asm1"))``: the shipped model without a parameter
    set, the benchmark's constants listed as the flowsheet's own values, and
    the tanks at the model's 20 degC."""
    from aquakin.plant.bsm.bsm2 import BSM2_ASM1_PARAMETERS

    spec = yaml.safe_load(flowsheet.read_text())
    spec["models"]["asm1"] = {"source": "shipped", "parameters": dict(BSM2_ASM1_PARAMETERS)}
    for unit in spec["units"].values():
        if "T" in (unit.get("conditions") or {}):
            unit["conditions"]["T"] = 293.15
    flowsheet.write_text(yaml.safe_dump(spec, sort_keys=False))


def result_and_warnings(call):
    """What ``call`` returned, and every warning of a check or of a run."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    wanted = (aquakin.CheckWarning, RuntimeWarning)
    return result, [w for w in caught if issubclass(w.category, wanted)]
