"""Compare the SBML files of ``scripts/sbml_export.py`` with aquakin's own values.

It needs no aquakin, so that nothing but the SBML file reaches the simulators:

    pip install python-libsbml libroadrunner copasi-basico scipy
    python scripts/sbml_compare.py OUT [MODEL ...]

For each file it prints whether libSBML finds it consistent (units and modelling
practice aside) and the largest relative difference in ``dC/dt`` over the
reference cases in libRoadRunner (RR) and COPASI. The implicit equations of a
``residual`` file are solved here, with SciPy, from the values RR gives them. An
``algebraic`` file is only offered to both simulators, to show what each does.
It exits with status 1 if a file is inconsistent or a difference exceeds 1e-6.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import COPASI
import libsbml
import numpy as np
import roadrunner
from scipy.optimize import least_squares

TOLERANCE = 1e-6


def difference(found, expected) -> float:
    """The largest relative difference, a rate under 1e-9 of the largest being
    compared with that instead of with itself."""
    found, expected = np.asarray(found), np.asarray(expected)
    scale = np.abs(expected) + 1e-9 * np.abs(expected).max() + 1e-300
    return float(np.max(np.abs(found - expected) / scale))


def inconsistencies(document) -> list[str]:
    for category in (
        libsbml.LIBSBML_CAT_UNITS_CONSISTENCY,
        libsbml.LIBSBML_CAT_MODELING_PRACTICE,
    ):
        document.setConsistencyChecks(category, False)
    document.checkConsistency()
    errors = [document.getError(i) for i in range(document.getNumErrors())]
    return [e.getMessage().strip() for e in errors if e.getSeverity() >= libsbml.LIBSBML_SEV_ERROR]


def solve_residuals(runner, unknowns: dict[str, float]) -> float:
    """Set the unknowns to the root of the file's residuals; the largest left."""
    count = len(unknowns)

    def residuals(values):
        for name, value in zip(unknowns, values, strict=True):
            runner[name] = value
        found = [runner[f"residual_{k}"] for k in range(count)]
        return np.nan_to_num(found, nan=1e3, posinf=1e3, neginf=-1e3)

    tight = dict(xtol=1e-15, ftol=1e-15, gtol=1e-15, x_scale="jac")
    guess = np.array(list(unknowns.values()))
    runs = [least_squares(residuals, guess * s, **tight) for s in (1.0, 0.5, 1.5, 3.0)]
    best = min(runs, key=lambda r: np.abs(r.fun).max())
    return float(np.abs(residuals(best.x)).max())


def roadrunner_rates(path: Path, reference: dict, form: str) -> tuple[list, float]:
    """``dC/dt`` of every case, and the largest residual left in any."""
    runner = roadrunner.RoadRunner(str(path))
    rates, left = [], 0.0
    for case in reference["cases"]:
        for name, value in case["constants"].items():
            runner[name] = value
        for s, value in zip(reference["species"], case["state"], strict=True):
            runner[f"[{s}]"] = value
        if form == "residual":
            left = max(left, solve_residuals(runner, reference["unknowns"]))
        elif form == "differentiated":
            runner["pH_unknown"] = case["pH"]
        rates.append([runner[f"{s}'"] for s in reference["species"]])
    return rates, left


def copasi_rates(path: Path, reference: dict, form: str) -> list:
    """``dC/dt`` of every case, each from a file with that case's values in it."""
    rates = []
    for case in reference["cases"]:
        document = libsbml.readSBMLFromFile(str(path))
        model = document.getModel()
        values = dict(case["constants"])
        if form == "differentiated":
            values["pH_unknown"] = case["pH"]
        for name, value in values.items():
            model.getParameter(name).setValue(value)
        for s, value in zip(reference["species"], case["state"], strict=True):
            model.getSpecies(s).setInitialConcentration(value)
        data = COPASI.CRootContainer.addDatamodel()
        if not data.importSBMLFromString(libsbml.writeSBMLToString(document)):
            raise RuntimeError(COPASI.CCopasiMessage.getAllMessageText())
        loaded = data.getModel()
        loaded.applyInitialValues()
        container = loaded.getMathContainer()
        container.updateSimulatedValues(False)
        container.updateTransientDataValues()
        container.pushAllTransientValues()
        species = [loaded.getMetabolite(i) for i in range(loaded.getNumMetabs())]
        by_id = {m.getSBMLId(): m.getConcentrationRate() for m in species}
        rates.append([by_id[s] for s in reference["species"]])
        COPASI.CRootContainer.removeDatamodel(data)
    return rates


def run_difference(path: Path, reference: dict, form: str) -> float:
    """The largest difference of a batch run in RR, over each species' maximum."""
    runner = roadrunner.RoadRunner(str(path))
    runner.integrator.relative_tolerance = 1e-10
    runner.integrator.absolute_tolerance = 1e-13
    runner.integrator.maximum_num_steps = 200_000
    if form == "differentiated":
        runner["init(pH_unknown)"] = reference["cases"][0]["pH"]
    runner.timeCourseSelections = [f"[{s}]" for s in reference["species"]]
    expected = np.asarray(reference["run"]["states"])
    found = np.asarray(runner.simulate(0, reference["run"]["end"], len(expected)))
    largest = np.maximum(np.abs(expected).max(axis=0), 1e-6)
    return float((np.abs(found - expected).max(axis=0) / largest).max())


def algebraic_support(path: Path) -> str:
    """What each simulator does with a file that has algebraic rules."""
    try:
        roadrunner.RoadRunner(str(path))
        first = "RR loads it"
    except RuntimeError as error:
        first = "RR refuses: " + str(error).strip().split(".")[0]
    COPASI.CCopasiMessage.clearDeque()
    data = COPASI.CRootContainer.addDatamodel()
    loaded = data.importSBML(str(path))
    lines = COPASI.CCopasiMessage.getAllMessageText().splitlines()
    said = next((line.strip() for line in lines if "algebraic" in line), "no message")
    COPASI.CRootContainer.removeDatamodel(data)
    return f"{first}; COPASI loads it: {loaded}, {said}"


def compare(out: Path, name: str) -> bool:
    """Print one line per file of the model; whether all of them agree."""
    reference = json.loads((out / f"{name}.json").read_text())
    expected = [case["dCdt"] for case in reference["cases"]]
    agree = True

    def worst(rates) -> float:
        return max(difference(a, b) for a, b in zip(rates, expected, strict=True))

    for form in reference["forms"]:
        path = out / f"{name}.{form}.xml"
        errors = inconsistencies(libsbml.readSBMLFromFile(str(path)))
        line = [f"{name:42s} {form:15s}", "consistent" if not errors else errors[0]]
        found = []
        if form == "algebraic":
            line.append(algebraic_support(path))
        else:
            rates, left = roadrunner_rates(path, reference, form)
            found.append(worst(rates))
            line.append(f"RR {found[-1]:.0e}")
            if form == "residual":
                line.append(f"{len(reference['unknowns'])} unknowns, residual {left:.0e}")
            else:
                found.append(worst(copasi_rates(path, reference, form)))
                line.append(f"COPASI {found[-1]:.0e}")
                if "run" in reference:
                    found.append(run_difference(path, reference, form))
                    line.append(f"run {found[-1]:.0e}")
        agree = agree and not errors and all(d < TOLERANCE for d in found)
        print(" | ".join(line), flush=True)
    return agree


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("models", nargs="*")
    args = parser.parse_args()
    roadrunner.Logger.disableConsoleLogging()
    names = args.models or sorted(p.stem for p in args.out.glob("*.json"))
    agree = [compare(args.out, name) for name in names]
    return 0 if all(agree) else 1


if __name__ == "__main__":
    sys.exit(main())
