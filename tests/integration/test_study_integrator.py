"""A flowsheet study's ``integrator:`` block: checked when the study is read,
handed to every solve of its analysis, and part of its fingerprint only when
given."""

import hashlib
import json

import numpy as np
import pytest
import yaml

import aquakin
from aquakin.plant import Plant, plant_fisher_information
from aquakin.study import StudyError, check_study, run_study
from aquakin.study.integrator import design_arguments, fit_arguments, solve_arguments
from aquakin.study.study import _check_kind, _Study, _study_fingerprint
from tests.helpers import write_study
from tests.integration.test_study import DYNAMIC, FIT, _plant_project


@pytest.fixture
def project(tmp_path):
    return _plant_project(tmp_path / "project")


FISHER = {
    "kind": "fisher",
    "free": ["asm1_local.muH", "asm1_local.KS"],
    "observables": [{"stream": "effluent", "channels": ["SS", "COD"]}],
    "t_obs": [0.1, 0.2, 0.3],
    "t_span": [0, 0.3],
    "sigma": 1,
}


def _study(settings):
    study = _Study.model_validate(settings)
    _check_kind(study, "here")
    return study


def test_the_settings_become_each_analysis_arguments():
    given = {
        "rtol": 1e-8,
        "atol": 1e-10,
        "order": 5,
        "factormax": 2,
        "dtmax": 0.5,
        "max_steps": 1.0e8,
        "colored_jacobian": False,
        "adjoint_max_steps": 2000,
    }
    steps = {k: v for k, v in given.items() if k not in ("rtol", "atol")}
    fit = fit_arguments(_study({**FIT, "kind": "calibrate", "integrator": steps}))
    assert set(fit) == {"integrator", "diff"}
    assert fit["integrator"] == aquakin.IntegratorConfig(
        order=5, factormax=2.0, dtmax=0.5, max_steps=100_000_000, colored_jacobian=False
    )
    assert fit["diff"] == aquakin.DifferentiationConfig(adjoint_max_steps=2000)

    dynamic = {**DYNAMIC, "integrator": {"max_steps": 100000000}}
    assert solve_arguments(_study(dynamic)) == {
        "integrator": aquakin.IntegratorConfig(max_steps=100_000_000)
    }

    forward = {k: given[k] for k in ("rtol", "atol", "factormax", "dtmax", "max_steps")}
    assert design_arguments(_study({**FISHER, "integrator": forward})) == {
        "sensitivity_options": {**forward, "factormax": 2.0, "max_steps": 100_000_000}
    }
    reverse = design_arguments(_study({**FISHER, "sensitivity": "reverse", "integrator": given}))
    assert reverse["sensitivity_options"] == {"rtol": 1e-8, "atol": 1e-10}
    assert reverse["integrator"] == fit["integrator"] and reverse["diff"] == fit["diff"]

    # Without the block every analysis keeps its own defaults.
    for args in (solve_arguments, fit_arguments, design_arguments):
        assert args(_study(FISHER)) == {}


@pytest.mark.parametrize(
    ("study", "message"),
    [
        (
            {"kind": "simulate", "streams": ["effluent"], "integrator": {"rtol": 1e-8}},
            "integrator settings are for a run in time",
        ),
        (
            {**DYNAMIC, "integrator": {"adjoint_max_steps": 10}},
            "a simulate study computes no gradient",
        ),
        (
            {**FISHER, "integrator": {"order": 5, "colored_jacobian": True}},
            r"a forward sensitivity takes the integrator settings rtol, atol, factormax, "
            r"dtmax and max_steps; order and colored_jacobian are settings of sensitivity: "
            r"reverse",
        ),
        (
            {**FIT, "kind": "calibrate", "integrator": {"rtol": 1e-8, "atol": 1e-9}},
            "a calibrate study's fit solves the plant to its default tolerances; rtol and "
            "atol cannot be set for it yet",
        ),
        ({**DYNAMIC, "integrator": {"rtol": -1}}, "integrator.rtol must be positive"),
        ({**DYNAMIC, "integrator": {"max_steps": 0}}, "integrator.max_steps must be positive"),
        ({**DYNAMIC, "integrator": {"max_step": 10}}, "integrator.max_step"),
        ({**DYNAMIC, "integrator": {"order": 4}}, "integrator.order"),
        ({**DYNAMIC, "integrator": {"max_steps": 1.5}}, "integrator.max_steps"),
        (
            {"kind": "evaluate", "simulation": "run", "integrator": {"rtol": 1e-8}},
            "with that study's integrator settings; it takes none of its own",
        ),
        (
            {"kind": "posterior", "fit": "fit", "integrator": {"rtol": 1e-8}},
            "with that study's integrator settings; it takes none of its own",
        ),
        (
            {
                "kind": "fisher",
                "reactor": {"model": "first_order_decay"},
                "experiments": [{"initial": {"A": 1.0}}],
                "observed": ["A"],
                "free": ["k"],
                "t_obs": [1.0],
                "sigma": 0.1,
                "integrator": {"rtol": 1e-8},
            },
            "a reactor study gives its integrator settings in its reactor: block",
        ),
    ],
)
def test_integrator_settings_a_study_cannot_use_are_refused(project, study, message):
    folder = write_study(project, "bad", study)
    with pytest.raises(StudyError, match=message):
        check_study(folder)


def test_a_study_without_integrator_settings_keeps_its_fingerprint(project):
    """The fingerprint of a study that gives no integrator is the one it had
    before studies took one, so upgrading leaves its results current."""
    folder = write_study(project, "plain", DYNAMIC)
    study = _Study.model_validate(DYNAMIC)
    settings = study.model_dump(mode="json")
    del settings["integrator"]
    text = json.dumps({"study": settings}, sort_keys=True, separators=(",", ":"))
    assert _study_fingerprint(folder, study) == hashlib.sha256(text.encode()).hexdigest()
    given = _Study.model_validate({**DYNAMIC, "integrator": {"max_steps": 5000}})
    assert _study_fingerprint(folder, given) != _study_fingerprint(folder, study)


def test_changing_the_integrator_makes_the_results_stale(project):
    folder = write_study(project, "run", DYNAMIC)
    run_study(folder)
    assert check_study(folder).state == "fresh"
    (folder / "study.yaml").write_text(
        yaml.safe_dump({"study": {**DYNAMIC, "integrator": {"rtol": 1e-8}}})
    )
    assert check_study(folder).state == "stale"


def _spy(monkeypatch, owner, name):
    """Record the keyword arguments of every call of ``owner.name``, then call it."""
    calls = []
    original = getattr(owner, name)

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, spy)
    return calls


def test_a_dynamic_simulation_solves_with_the_studys_integrator(project, monkeypatch):
    calls = _spy(monkeypatch, Plant, "solve")
    integrator = {"rtol": 1e-8, "atol": 1e-9, "max_steps": 100000000}
    folder = write_study(project, "run", {**DYNAMIC, "integrator": integrator})
    assert run_study(folder).state == "fresh"
    (kwargs,) = calls
    assert (kwargs["rtol"], kwargs["atol"]) == (1e-8, 1e-9)
    assert kwargs["integrator"] == aquakin.IntegratorConfig(max_steps=100_000_000)


def test_a_dynamic_simulation_with_too_few_steps_fails(project):
    folder = write_study(project, "run", {**DYNAMIC, "integrator": {"max_steps": 2}})
    with pytest.raises(RuntimeError, match=r"step budget \(max_steps=2\)"):
        run_study(folder)


def test_a_fisher_study_hands_its_integrator_to_the_sensitivity_solve(project, monkeypatch):
    import aquakin.plant as plant_module

    calls = _spy(monkeypatch, plant_module, "plant_fisher_information")
    folder = write_study(
        project, "fisher", {**FISHER, "integrator": {"rtol": 1e-9, "max_steps": 50000}}
    )
    run_study(folder)
    assert calls[0]["sensitivity_options"] == {"rtol": 1e-9, "max_steps": 50000}


def test_a_reverse_fisher_information_solves_to_the_options_tolerances(project, monkeypatch):
    """In the reverse mode the sensitivity options' tolerances are plant.solve's,
    so the two modes solve the plant to the same tolerance."""
    plant = Plant.from_spec(project / "flowsheet.yaml")
    calls = _spy(monkeypatch, Plant, "solve")
    args = ([("effluent", ["SS"])], np.asarray([0.1, 0.2]), ["asm1_local.muH"])
    reverse = plant_fisher_information(
        plant,
        *args,
        sigma=1.0,
        t_span=(0.0, 0.2),
        mode="reverse",
        sensitivity_options={"rtol": 1e-9, "atol": 1e-10},
    )
    assert {(c["rtol"], c["atol"]) for c in calls} == {(1e-9, 1e-10)}
    forward = plant_fisher_information(
        plant, *args, sigma=1.0, t_span=(0.0, 0.2), sensitivity_options={"rtol": 1e-9, "atol": 1e-10}
    )
    np.testing.assert_allclose(reverse.matrix, forward.matrix, rtol=1e-5)


def test_a_calibration_solves_with_the_studys_integrator(project, monkeypatch):
    """Every solve of the fit, and the saved fitted run, take the study's settings."""
    from aquakin.study import write_trajectory

    calls = _spy(monkeypatch, Plant, "solve")
    folder = project / "studies" / "fit"
    folder.mkdir(parents=True)
    t = np.linspace(0.1, 0.5, 5)
    write_trajectory(folder / "data.csv", t, {"effluent.SNH": 1.0 + t, "effluent.SS": 2.0 + t})
    integrator = {"max_steps": 20000, "order": 5, "adjoint_max_steps": 20000}
    study = {**FIT, "kind": "calibrate", "max_iter": 2, "integrator": integrator}
    (folder / "study.yaml").write_text(yaml.safe_dump({"study": study}))
    run_study(folder)
    assert calls
    for kwargs in calls:
        assert kwargs["integrator"].max_steps == 20000 and kwargs["integrator"].order == 5
    differentiated = [c for c in calls if "diff" in c]
    assert differentiated and all(c["diff"].adjoint_max_steps == 20000 for c in differentiated)
