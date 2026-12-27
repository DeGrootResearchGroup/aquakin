"""Record QSDsan's process rates and matrices for ASM1 and ADM1.

QSDsan (https://github.com/QSD-Group/QSDsan, University of Illinois/NCSA Open
Source License) is an independent open-source simulator. This script runs its
models at the constants and states in ``tests/published/qsdsan.json`` and writes
what it computes back into that file, which ``tests/unit/test_qsdsan_rates.py``
compares with the shipped ``asm1`` and ``adm1``. Only results are recorded: none
of QSDsan's code or data is copied here.

It needs QSDsan and EXPOsan, which are not dependencies of aquakin, so run it
in an environment of its own (aquakin is not imported)::

    python -m venv qsdsan-env
    qsdsan-env/bin/pip install qsdsan==1.5.5 exposan==1.5.5
    qsdsan-env/bin/python scripts/record_qsdsan.py
"""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

import exposan
import numpy as np
from qsdsan import process_models

RECORD = Path(__file__).resolve().parents[1] / "tests" / "published" / "qsdsan.json"


def molar_mass(component) -> float:
    """Grams of the measured element or COD in one mole of ``component``."""
    return float(component.chem_MW / component.i_mass)


def matrix(model) -> list:
    """The model's stoichiometry, processes by components, as nested lists."""
    return model.stoichio_eval().astype(float).tolist()


def record_asm1(case: dict) -> dict:
    """ASM1 with the process table EXPOsan's BSM1 uses, per set of constants."""
    table = Path(exposan.__file__).parent / "bsm1" / "data" / "_asm1.tsv"
    results = {}
    for name, constants in case["constants"].items():
        components = process_models.create_asm1_cmps()
        model = process_models.ASM1(path=str(table), **constants)
        rates = []
        for state in case["states"]:
            c = np.zeros(len(components.IDs) + 1)
            for species, value in state.items():
                c[components.index(species)] = value
            rates.append(model.rate_function(c).tolist())
        results[name] = {"rates": rates, "matrix": matrix(model)}
    return {
        "processes": list(model.IDs),
        "components": list(components.IDs),
        "molar_mass": {s: molar_mass(components[s]) for s in ("S_NH", "S_ALK")},
        "results": results,
    }


def record_adm1(case: dict) -> dict:
    """ADM1's rates at the case's own pH, and the pH QSDsan solves."""
    molar = ("S_va", "S_bu", "S_pro", "S_ac", "S_h2", "S_ch4", "S_IC", "S_IN")
    results = {}
    for name, constants in case["constants"].items():
        components = process_models.create_adm1_cmps()
        model = process_models.ADM1(**constants)
        mass = {s: molar_mass(components[s]) for s in molar}
        parameters = model.rate_function.params
        rates, solved = [], []
        for state in case["states"]:
            c = np.zeros(len(components.IDs) + 5)
            for species, value in state["liquid"].items():
                in_moles = species in ("S_IC", "S_IN")
                c[components.index(species)] = value * (mass[species] if in_moles else 1.0)
            n = len(components.IDs)
            c[n : n + 3] = state["gas"]
            c[-1] = case["T"]
            model.rate_function(c)
            solved.append(float(parameters["root"].data["pH"]))
            rates.append(model.flex_rhos(c, parameters, h=10.0 ** -state["pH"]).tolist())
        results[name] = {"rates": rates, "pH": solved, "matrix": matrix(model)}
    return {
        "processes": list(model.IDs),
        "components": list(components.IDs),
        "molar_mass": mass,
        "carbon": {s: float(components[s].i_C) for s in components.IDs},
        "Ka": [float(k) for k in parameters["Ka"]],
        "henry": [float(k) for k in parameters["KH"]],
        "results": results,
    }


def main() -> None:
    data = json.loads(RECORD.read_text())
    data["versions"] = {p: version(p) for p in ("qsdsan", "exposan")}
    data["asm1"].update(record_asm1(data["asm1"]))
    data["adm1"].update(record_adm1(data["adm1"]))
    RECORD.write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main()
