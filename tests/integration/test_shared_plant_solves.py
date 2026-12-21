"""Plants rebuilt from one spec share their compiled solves, and only they do.

A study run, or the editor's worker, rebuilds its plant from the spec on every
run; each rebuilt plant used to compile its solve again. A plant built by
``Plant.from_spec`` now shares its compiled forward and steady-state solves
with every plant built from a spec of the same fingerprint, as built (model and
table content included). These tests count XLA compilations, check a shared
program's results bit for bit against a plant that compiled its own, and check
that specs that differ in anything the program bakes in, and a plant changed
after it was built, never share.
"""

import jax
import numpy as np
import pytest
import yaml

from aquakin.plant import Plant
from aquakin.plant import solve_cache as solve_cache_mod
from aquakin.plant.solve_cache import SolveCache, clear_shared, shared_size
from aquakin.plant.spec import spec_fingerprint
from aquakin.study import run_study

T_SPAN = (0.0, 20.0)
T_EVAL = np.linspace(0.0, 20.0, 5)


@pytest.fixture
def compiled_names():
    """A list that gains the name of each program XLA compiles while the test
    runs (``jit(rhs_y)``, say), read from JAX's own compile log."""
    import logging

    names = []

    class Names(logging.Handler):
        def emit(self, record):
            message = record.getMessage()
            if message.startswith("Finished XLA compilation of "):
                names.append(message.split()[4])

    handler = Names()
    logger = logging.getLogger("jax")
    logger.addHandler(handler)
    with jax.log_compiles(True):
        yield names
    logger.removeHandler(handler)


@pytest.fixture(autouse=True)
def _empty_shared_store():
    """Each test starts and ends with nothing shared, so no test sees another's
    programs."""
    clear_shared()
    yield
    clear_shared()


@pytest.fixture
def project(tmp_path, make_cstr_plant):
    """The one-tank plant of ``make_cstr_plant`` written as a project folder (its
    model a file under ``models/``, so every ``from_spec`` loads it afresh)."""
    folder = tmp_path / "project"
    make_cstr_plant().to_spec(folder / "flowsheet.yaml")
    return folder


def _edited(project, tmp_path, name, edit):
    """A copy of ``project`` with ``edit(spec, folder)`` applied to its spec."""
    import shutil

    folder = tmp_path / name
    shutil.copytree(project, folder)
    path = folder / "flowsheet.yaml"
    spec = yaml.safe_load(path.read_text())
    edit(spec, folder)
    path.write_text(yaml.safe_dump(spec, sort_keys=False))
    return folder


def _solve(plant):
    sol = plant.solve(T_SPAN, t_eval=T_EVAL, rtol=1e-8, atol=1e-10)
    return np.asarray(sol.state)


def _fed_from_a_table(a_end):
    """An edit feeding the tank from ``data/feed.csv``, whose A rises from 1 to
    ``a_end`` over the solve: two such projects differ only in the table's bytes."""

    def edit(spec, folder):
        (folder / "data").mkdir(exist_ok=True)
        (folder / "data" / "feed.csv").write_text(f"t,Q,A,B\n0,10,1,0\n20,10,{a_end},0\n")
        spec["units"]["feed"] |= {"Q": None, "composition": {}, "series": "data/feed.csv"}

    return edit


def test_influent_tables_that_differ_never_share(project, tmp_path, xla_compiles):
    """Two projects whose specs are the same text but whose influent tables
    differ compile one program each, and each gives its own table's result; a
    third with the first one's table compiles nothing."""
    one = _solve(
        Plant.from_spec(
            _edited(project, tmp_path, "one", _fed_from_a_table(2.0)) / "flowsheet.yaml"
        )
    )
    two_folder = _edited(project, tmp_path, "two", _fed_from_a_table(3.0))
    one_spec, two_spec = tmp_path / "one" / "flowsheet.yaml", two_folder / "flowsheet.yaml"
    assert two_spec.read_text() == one_spec.read_text()
    assert spec_fingerprint(two_spec) != spec_fingerprint(one_spec)
    before = len(xla_compiles)
    two = _solve(Plant.from_spec(two_folder / "flowsheet.yaml"))
    assert len(xla_compiles) > before
    assert two[-1, 0] > one[-1, 0]  # more A fed

    before = len(xla_compiles)
    again = _edited(project, tmp_path, "again", _fed_from_a_table(2.0))
    np.testing.assert_array_equal(_solve(Plant.from_spec(again / "flowsheet.yaml")), one)
    assert len(xla_compiles) == before


def _events(plant):
    from aquakin import Event

    refill = Event(at_times=[10.0], apply=lambda t, y, a: y.at[0].set(1.0), name="refill")
    sol = plant.solve(T_SPAN, t_eval=T_EVAL, events=[refill], rtol=1e-8, atol=1e-10)
    return np.asarray(sol.state)


def _forward_fast(plant):
    sol = plant.solve(T_SPAN, t_eval=T_EVAL, forward_fast=True, rtol=1e-8, atol=1e-10)
    return np.asarray(sol.state)


def _steady(plant):
    return np.asarray(plant.steady_state().state)


def _sensitivity(plant):
    _, ys, S = plant.solve_sensitivity(
        plant.default_parameters(), ["simple_decay.A_to_B.k"], t_span=T_SPAN, t_eval=T_EVAL
    )
    return np.concatenate([np.asarray(ys).ravel(), np.asarray(S).ravel()])


# The coloured-Jacobian pattern of the lean forward solve and of the staggered
# sensitivity is probed once per plant (a few milliseconds' compile of the
# plant's right-hand side): it is the plant's own, not part of the shared solve.
_PER_PLANT = {"jit(rhs_y)"}


@pytest.mark.parametrize(
    "run",
    [_solve, _events, _forward_fast, _steady, _sensitivity],
    ids=lambda f: f.__name__.strip("_"),
)
def test_a_rebuilt_plant_reuses_the_compiled_solve_bit_for_bit(project, run, compiled_names):
    """A second plant built from the same spec (its model file loaded again, so
    a different model object) compiles no solve -- dynamic, with located
    events, the lean forward solve, a steady state or a forward sensitivity --
    and its result equals, bit for bit, that of a plant that compiled its own
    program with nothing shared. The plant's identity is the spec's own
    fingerprint."""
    path = project / "flowsheet.yaml"
    first = Plant.from_spec(path)
    assert first._solve_cache.shared_as == (Plant, spec_fingerprint(path))
    run(first)
    assert shared_size() == 1

    second = Plant.from_spec(path)
    assert second.units["tank"].model is not first.units["tank"].model
    before = len(compiled_names)
    shared = run(second)
    assert set(compiled_names[before:]) <= _PER_PLANT

    clear_shared()
    fresh = run(Plant.from_spec(path))
    assert set(compiled_names[before:]) - _PER_PLANT  # it compiled its own solve
    np.testing.assert_array_equal(shared, fresh)


def test_a_shipped_model_is_fingerprinted_as_loaded(tmp_path):
    """A plant on a shipped model is identified by the spec's fingerprint, the
    model digested as ``load_model`` loaded it."""
    from aquakin import load_model
    from aquakin.plant import CSTRUnit, InfluentSeries

    m = load_model("asm1")
    p = Plant("tank", time_unit="d")
    p.add_unit(CSTRUnit("tank", m, 1000.0, ["in"], conditions={"T": 293.15}))
    p.add_influent("feed", InfluentSeries.constant(m, Q=2000.0, SS=60.0), to="tank.in")
    path = tmp_path / "flowsheet.yaml"
    p.to_spec(path)
    built = Plant.from_spec(path)
    assert built._solve_cache.shared_as == (Plant, spec_fingerprint(path))


def test_the_shared_solve_is_the_closed_form(project):
    """The shared program solves the tank: dA/dt = 0.1 (1 - A) - 0.1 A from
    A = 1, for the plant that compiled it and for a rebuilt one."""
    a = 0.5 + 0.5 * np.exp(-0.2 * T_EVAL)
    for _ in range(2):
        np.testing.assert_allclose(
            _solve(Plant.from_spec(project / "flowsheet.yaml"))[:, 0], a, rtol=1e-6
        )


def _set_volume(spec, folder):
    spec["units"]["tank"]["volume"] = 50.0


def _set_feed(spec, folder):
    spec["units"]["feed"]["composition"]["A"] = 2.0


def _set_rate(spec, folder):
    path = next((folder / "models").glob("*.yaml"))
    path.write_text(path.read_text().replace("value: 0.1", "value: 0.3"))
    for ref in spec["models"].values():
        ref.pop("sha256")  # the edit is deliberate: no warning that the file changed


@pytest.mark.parametrize("edit", [_set_volume, _set_feed, _set_rate], ids=lambda f: f.__name__)
def test_specs_that_differ_in_what_is_compiled_never_share(project, tmp_path, edit, xla_compiles):
    """A spec that differs in a setting, an influent value or its model file's
    content (each a constant of the compiled program) compiles its own solve,
    and gives the result of a plant built from it with nothing shared, not the
    original plant's."""
    original = _solve(Plant.from_spec(project / "flowsheet.yaml"))
    other = _edited(project, tmp_path, "other", edit)
    before = len(xla_compiles)
    changed = _solve(Plant.from_spec(other / "flowsheet.yaml"))
    assert len(xla_compiles) > before
    assert not np.array_equal(changed, original)

    clear_shared()
    np.testing.assert_array_equal(changed, _solve(Plant.from_spec(other / "flowsheet.yaml")))


def test_where_the_files_sit_and_the_plant_name_do_not_stop_sharing(
    project, tmp_path, xla_compiles
):
    """A copy of the project in another folder under another plant name is the
    same plant: it compiles nothing."""

    def rename(spec, folder):
        spec["name"] = "renamed"

    _solve(Plant.from_spec(project / "flowsheet.yaml"))
    other = _edited(project, tmp_path, "elsewhere", rename)
    before = len(xla_compiles)
    _solve(Plant.from_spec(other / "flowsheet.yaml"))
    assert len(xla_compiles) == before


def test_a_plant_changed_after_it_was_built_stops_sharing(project, xla_compiles):
    """A plant changed after ``from_spec`` (a unit added) neither reads nor
    publishes shared programs, and the programs it published before the change
    are withdrawn, so a later plant of the spec compiles its own; the later
    plant's result equals a fresh compile's."""
    from aquakin.plant import CSTRUnit

    first = Plant.from_spec(project / "flowsheet.yaml")
    unchanged = _solve(first)
    assert shared_size() == 1

    first.add_unit(
        CSTRUnit("spare", first.units["tank"].model, 10.0, ["inlet"], conditions={"T": 293.15})
    )
    assert shared_size() == 0
    first.connect("tank.out", "spare.inlet")
    before = len(xla_compiles)
    _solve(first)
    assert len(xla_compiles) > before
    assert shared_size() == 0  # a changed plant publishes nothing

    before = len(xla_compiles)
    later = _solve(Plant.from_spec(project / "flowsheet.yaml"))
    assert len(xla_compiles) > before
    np.testing.assert_array_equal(later, unchanged)


def _tank(volume, A_feed=1.0):
    """The tank's closed form at ``T_EVAL`` for a volume and a feed:
    dA/dt = (Q/V) (A_feed - A) - k A from A = 1, with Q = 10 and k = 0.1."""
    q, k = 10.0 / volume, 0.1
    a_star = q * A_feed / (q + k)
    return a_star + (1.0 - a_star) * np.exp(-(q + k) * T_EVAL)


def test_a_unit_edited_before_the_first_solve_is_solved_and_not_shared(project):
    """A from-spec plant whose tank volume is set by attribute before its first
    solve solves the edited tank, and publishes nothing: an untouched plant of
    the same spec built afterwards solves the spec's tank (#1330). Both steady
    states are the closed form ``A* = q / (q + k)``."""
    edited = Plant.from_spec(project / "flowsheet.yaml")
    edited.units["tank"].volume = 400.0
    np.testing.assert_allclose(_solve(edited)[:, 0], _tank(400.0), rtol=1e-6)
    untouched = Plant.from_spec(project / "flowsheet.yaml")
    np.testing.assert_allclose(_solve(untouched)[:, 0], _tank(100.0), rtol=1e-6)
    assert float(edited.steady_state().state[0]) == pytest.approx(0.2, rel=1e-5)
    assert float(untouched.steady_state().state[0]) == pytest.approx(0.5, rel=1e-5)


def test_a_unit_edited_after_a_solve_is_solved_with_the_edit(project, xla_compiles):
    """A tank volume set by attribute after a solve is in the next solve at the
    same settings (it compiles again), and the plant stops sharing: a plant of
    the same spec built afterwards still solves the spec's tank."""
    plant = Plant.from_spec(project / "flowsheet.yaml")
    np.testing.assert_allclose(_solve(plant)[:, 0], _tank(100.0), rtol=1e-6)
    plant.units["tank"].volume = 400.0
    before = len(xla_compiles)
    np.testing.assert_allclose(_solve(plant)[:, 0], _tank(400.0), rtol=1e-6)
    assert len(xla_compiles) > before
    assert shared_size() == 0
    later = Plant.from_spec(project / "flowsheet.yaml")
    np.testing.assert_allclose(_solve(later)[:, 0], _tank(100.0), rtol=1e-6)


def test_an_influent_replaced_after_a_solve_is_solved(make_cstr_plant, simple_model):
    """An influent replaced in ``plant.influents`` after a solve feeds the next
    one: the tank follows the closed form for the new feed concentration."""
    from tests.helpers import constant_feed

    plant = make_cstr_plant()
    np.testing.assert_allclose(_solve(plant)[:, 0], _tank(100.0), rtol=1e-6)
    plant.influents["feed"] = constant_feed(simple_model, C=(3.0, 0.0))
    np.testing.assert_allclose(_solve(plant)[:, 0], _tank(100.0, A_feed=3.0), rtol=1e-6)


def test_an_influent_replaced_before_the_first_solve_is_solved(make_cstr_plant, simple_model):
    """An influent replaced in ``plant.influents`` before the plant's first
    solve feeds it (#1364): the tank follows the closed form for the new feed
    concentration, and the steady state is ``A* = q A_feed / (q + k)`` = 1.5."""
    from tests.helpers import constant_feed

    plant = make_cstr_plant()
    plant.influents["feed"] = constant_feed(simple_model, C=(3.0, 0.0))
    np.testing.assert_allclose(_solve(plant)[:, 0], _tank(100.0, A_feed=3.0), rtol=1e-6)
    assert float(plant.steady_state().state[0]) == pytest.approx(1.5, rel=1e-5)


@pytest.mark.parametrize("solved_first", [False, True], ids=["before", "after"])
def test_an_influent_replaced_is_put_on_the_plants_clock(simple_model, solved_first):
    """A replacement on the model's clock (seconds) fed to a plant on minutes is
    re-expressed on the plant's clock, before or after a solve: its 10 m³/s is
    600 m³/min, so the tank follows the seconds closed form at ``T_EVAL / 60``
    minutes (read as 10 m³/min, it would not)."""
    from aquakin.plant import CSTRUnit
    from tests.helpers import constant_feed

    plant = Plant("minutes", time_unit="min")
    plant.add_unit(
        CSTRUnit(
            name="tank",
            model=simple_model,
            volume=100.0,
            input_port_names=["inlet"],
            conditions={"T": 293.15},
        )
    )
    plant.add_influent("feed", constant_feed(simple_model), to="tank.inlet")
    minutes = (T_SPAN[0] / 60.0, T_SPAN[1] / 60.0)
    if solved_first:
        plant.solve(minutes)
    plant.influents["feed"] = constant_feed(simple_model, C=(3.0, 0.0))
    sol = plant.solve(minutes, t_eval=T_EVAL / 60.0, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(np.asarray(sol.state)[:, 0], _tank(100.0, A_feed=3.0), rtol=1e-6)
    assert float(plant.influents["feed"].at(0.0).Q) == pytest.approx(600.0, rel=1e-12)


def test_an_influent_replaced_before_the_first_solve_is_not_shared(project, simple_model):
    """A from-spec plant whose influent is replaced before its first solve
    solves the replacement, not the program another plant of its spec
    published, and publishes nothing: a later plant of the spec still solves
    the spec's feed."""
    from tests.helpers import constant_feed

    first = Plant.from_spec(project / "flowsheet.yaml")
    np.testing.assert_allclose(_solve(first)[:, 0], _tank(100.0), rtol=1e-6)
    edited = Plant.from_spec(project / "flowsheet.yaml")
    edited.influents["feed"] = constant_feed(edited.influents["feed"].model, C=(3.0, 0.0))
    np.testing.assert_allclose(_solve(edited)[:, 0], _tank(100.0, A_feed=3.0), rtol=1e-6)
    later = Plant.from_spec(project / "flowsheet.yaml")
    np.testing.assert_allclose(_solve(later)[:, 0], _tank(100.0), rtol=1e-6)


def test_an_influent_replaced_before_writing_the_spec_is_written(
    make_cstr_plant, simple_model, tmp_path
):
    """The spec of a plant whose influent was replaced (and never solved)
    holds the replacement: the plant built from it solves the new feed."""
    from tests.helpers import constant_feed

    plant = make_cstr_plant()
    plant.influents["feed"] = constant_feed(simple_model, C=(3.0, 0.0))
    plant.to_spec(tmp_path / "flowsheet.yaml")
    rebuilt = Plant.from_spec(tmp_path / "flowsheet.yaml")
    np.testing.assert_allclose(_solve(rebuilt)[:, 0], _tank(100.0, A_feed=3.0), rtol=1e-6)


def test_a_condition_set_in_place_after_a_solve_compiles_again(make_cstr_plant, xla_compiles):
    """An item of a unit's ``conditions`` dict set in place is a constant of the
    compiled program, so the next solve compiles again (the decay rate does not
    read ``T``, so the closed form is unchanged); a solve of the untouched plant
    compiles nothing."""
    plant = make_cstr_plant()
    _solve(plant)
    before = len(xla_compiles)
    _solve(plant)
    assert len(xla_compiles) == before
    plant.units["tank"].conditions["T"] = 303.15
    np.testing.assert_allclose(_solve(plant)[:, 0], _tank(100.0), rtol=1e-6)
    assert len(xla_compiles) > before


def test_a_plant_whose_temperature_is_set_does_not_read_shared_programs(project, xla_compiles):
    """``set_temperature`` changes a constant of the compiled program, so a
    plant built from the spec and then given another temperature compiles its
    own solve rather than reusing the unchanged plant's."""
    _solve(Plant.from_spec(project / "flowsheet.yaml"))
    warmer = Plant.from_spec(project / "flowsheet.yaml").set_temperature(30.0)
    before = len(xla_compiles)
    _solve(warmer)
    assert len(xla_compiles) > before
    assert warmer.units["tank"].conditions["T"] == pytest.approx(303.15)


def test_the_shared_store_keeps_the_most_recently_used_programs(monkeypatch):
    """Past ``SHARED_LIMIT`` the least recently used program is dropped; a
    program read is the most recently used."""
    monkeypatch.setattr(solve_cache_mod, "SHARED_LIMIT", 2)
    cache = SolveCache()
    cache.share_as("plant")
    cache.put("jit", "a", 1)
    cache.put("jit", "b", 2)
    reader = SolveCache()
    reader.share_as("plant")
    assert reader.get("jit", "a") == 1  # now "b" is the least recently used
    cache.put("steady_jit", "c", 3)
    assert shared_size() == 2
    assert reader.get("jit", "b") is None
    assert (reader.get("jit", "a"), reader.get("steady_jit", "c")) == (1, 3)
    assert reader.jit == {}  # read, not copied: a withdrawn program is never reused
    assert reader.get("jit", None) is None


def test_only_the_solve_stores_are_shared():
    """The continuation and arclength kernels close over a known solution's
    scale that their keys omit, so they cannot be published."""
    cache = SolveCache()
    with pytest.raises(ValueError, match="no shared store 'continuation_kernels'"):
        cache.put("continuation_kernels", "k", 1)


def test_a_second_study_run_compiles_nothing_and_writes_the_same_results(project, xla_compiles):
    """Running a dynamic simulation study again (the plant rebuilt from its
    spec) compiles nothing and writes byte-identical results."""
    folder = project / "studies" / "short"
    folder.mkdir(parents=True)
    study = {
        "kind": "simulate",
        "time": {"t_span": [0, 20], "t_eval": {"start": 0, "stop": 20, "num": 5}},
        "streams": ["tank.out"],
    }
    (folder / "study.yaml").write_text(yaml.safe_dump({"study": study}))
    run_study(folder)
    first = (folder / "results" / "streams.csv").read_bytes()
    before = len(xla_compiles)
    run_study(folder, replace=True)
    assert len(xla_compiles) == before
    assert (folder / "results" / "streams.csv").read_bytes() == first


@pytest.mark.parametrize("solved_first", [False, True], ids=["before", "after"])
def test_an_influent_deleted_from_the_plant_is_refused(make_cstr_plant, solved_first, tmp_path):
    """Deleting an influent from ``plant.influents`` is refused by the next solve
    and by ``to_spec`` (#1412), naming the feed and ``remove_influent``.
    Before the first solve the feed used to come back and drive the solve;
    after one, the solve failed with ``KeyError: (None, 'feed')``."""
    from aquakin.plant.errors import WiringError

    plant = make_cstr_plant()
    if solved_first:
        _solve(plant)
    del plant.influents["feed"]
    advice = r"'feed' was deleted from plant\.influents.*plant\.remove_influent\('feed'\)"
    with pytest.raises(WiringError, match=advice):
        _solve(plant)
    with pytest.raises(WiringError, match=advice):
        plant.to_spec(tmp_path / "flowsheet.yaml")


def _two_fed_tank(simple_model):
    """The single-CSTR tank (V = 100) with a second inlet: ``feed`` gives
    Q = 10 of A = 1, ``extra`` Q = 10 of A = 3."""
    from aquakin.plant import CSTRUnit
    from tests.helpers import constant_feed

    plant = Plant("two_fed", time_unit="s")
    plant.add_unit(CSTRUnit(name="tank", model=simple_model, volume=100.0,
                            input_port_names=["inlet", "inlet2"], conditions={"T": 293.15}))
    plant.add_influent("feed", constant_feed(simple_model), to="tank.inlet")
    plant.add_influent("extra", constant_feed(simple_model, C=(3.0, 0.0)), to="tank.inlet2")
    return plant


def _two_fed(a_extra):
    """The two-fed tank's closed form at ``T_EVAL``: q = 0.2, k = 0.1, the
    mixed feed A = (1 + a_extra) / 2."""
    q, k, a_feed = 0.2, 0.1, (1.0 + a_extra) / 2.0
    a_star = q * a_feed / (q + k)
    return a_star + (1.0 - a_star) * np.exp(-(q + k) * T_EVAL)


def _rewire_extra(plant, simple_model, a=5.0):
    """Wire a replacement for ``extra``: Q = 10 of A = ``a`` into ``tank.inlet2``."""
    from tests.helpers import constant_feed

    plant.add_influent("swap", constant_feed(simple_model, C=(a, 0.0)), to="tank.inlet2")


@pytest.mark.parametrize("solved_first", [False, True], ids=["before", "after"])
def test_a_removed_influent_replaced_by_another_feeds_the_new_one(simple_model, solved_first):
    """``remove_influent`` takes the feed and its wiring (#1412), so a
    replacement can be wired to the port it fed: the tank then follows the
    closed form of the new feed, before a solve or after one (no compiled
    program of the old plant is reused), and the plant no longer names it."""
    plant = _two_fed_tank(simple_model)
    if solved_first:
        np.testing.assert_allclose(_solve(plant)[:, 0], _two_fed(3.0), rtol=1e-6)
    plant.remove_influent("extra")
    assert list(plant.influents) == ["feed"]
    assert not any(c.from_port == "extra" for c in plant.connections)
    _rewire_extra(plant, simple_model)
    np.testing.assert_allclose(_solve(plant)[:, 0], _two_fed(5.0), rtol=1e-6)


def test_a_removed_influent_is_not_written_to_the_spec(simple_model, tmp_path):
    """The spec of a plant whose influent was removed and replaced names
    neither the old feed nor its connection, and the plant built from it
    solves the replacement."""
    plant = _two_fed_tank(simple_model)
    plant.remove_influent("extra")
    _rewire_extra(plant, simple_model)
    spec = plant.to_spec(tmp_path / "flowsheet.yaml")
    assert "extra" not in spec["units"] and "swap" in spec["units"]
    assert not any("extra" in str(c) for c in spec["connections"])
    rebuilt = Plant.from_spec(tmp_path / "flowsheet.yaml")
    np.testing.assert_allclose(_solve(rebuilt)[:, 0], _two_fed(5.0), rtol=1e-6)


def test_following_the_deleted_influent_advice_removes_the_feed(simple_model):
    """The refusal's advice, ``plant.remove_influent(name)``, works after the
    entry was already deleted, and a replacement wired there is solved."""
    plant = _two_fed_tank(simple_model)
    _solve(plant)
    del plant.influents["extra"]
    plant.remove_influent("extra")
    _rewire_extra(plant, simple_model)
    np.testing.assert_allclose(_solve(plant)[:, 0], _two_fed(5.0), rtol=1e-6)


def test_a_port_left_unfed_by_a_removal_is_refused(simple_model):
    """A feed is removed to be replaced (owner's decision on #1412): until
    one is, the port it fed is unfed, which ``plant.check()`` reports as an
    error and a solve refuses, each naming the port."""
    from aquakin.plant.errors import WiringError

    plant = _two_fed_tank(simple_model)
    _solve(plant)
    plant.remove_influent("extra")
    report = plant.check()
    assert not report.ok
    assert report.unfed_ports == ["tank.inlet2"]
    with pytest.raises(WiringError, match=r"input ports nothing feeds: \['tank\.inlet2'\]"):
        _solve(plant)


def test_removing_an_unknown_influent_is_refused(make_cstr_plant):
    """An influent the plant lacks is the plant's not-found error, with a hint."""
    from aquakin.plant.errors import UnknownUnitError

    plant = make_cstr_plant()
    with pytest.raises(UnknownUnitError, match=r"Unknown influent 'fed'.*\['feed'\].*Did you mean: feed"):
        plant.remove_influent("fed")
