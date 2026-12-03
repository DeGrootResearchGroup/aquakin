"""Plain helper functions several test modules share.

Fixtures live in ``conftest.py``; a function a test calls directly lives here,
so it is written once (``tests/unit/test_shared_fixtures.py`` fails on a copy).
"""

import io
import json
import subprocess
import textwrap
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import yaml

import aquakin
from aquakin.plant import CSTRUnit, Plant
from aquakin.plant._constants import LUMPED_TSS_SPECIES, lumped_tss_weights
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


def inlet_stream(model, Q):
    """A unit's ``in`` port fed ``Q`` of ``model``'s default concentrations."""
    return {"in": Stream(Q=jnp.asarray(float(Q)), C=model.default_concentrations(), model=model)}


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
    tss = [i for i, s in enumerate(model.species) if s in LUMPED_TSS_SPECIES]
    zero[:, tss] = False
    C[zero] = 0.0
    if tss:
        weights = lumped_tss_weights(model)
        C[:, tss[0]] = sum(w * C[:, model.species_index[s]] for s, w in weights.items())
    return C, zero


def model_files():
    """The shipped and example model files, repository-relative: every YAML
    document under ``aquakin/models`` and ``examples`` with a ``model:`` block
    (a flowsheet or study file has none)."""
    paths = sorted(ROOT.glob("aquakin/models/*.yaml")) + sorted(ROOT.glob("examples/**/*.yaml"))
    return [
        p.relative_to(ROOT).as_posix()
        for p in paths
        if isinstance(doc := yaml.safe_load(p.read_text()), dict) and "model" in doc
    ]
