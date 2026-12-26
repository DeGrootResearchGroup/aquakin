"""The first use of a model in a process may be inside a caller's ``jax.jit``
(#2010).

A model, and the composition table one model takes from another, are compiled on
first use and kept. Compiled on the values of a trace, they fail there or in the
next call that reads them. Each case runs in a process of its own, since any
earlier use would have compiled them already.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]

_START = """
import jax, yaml
import aquakin
from aquakin.schema.loader import shipped_model_data

def steady(model):
    reactor = aquakin.TanksInSeries(model, model.default_conditions(), 3, 1.0)
    inlet = model.default_concentrations()
    return lambda p: reactor.steady_state(inlet, params=p).C[-1].sum()
"""

_COMPARE = """
p = model.default_parameters()
inside = float(jax.jit(steady(model))(p))
outside = float(steady(model)(p))
assert abs(inside / outside - 1.0) < 1e-9, (inside, outside)
"""

_CASES = {
    # Its species are compared with every shipped model's, compiled for it.
    "a model file of its own": """
model = aquakin.load_model_from_file("tests/fixtures/simple_model.yaml")
""" + _COMPARE,
    # asm1's species without its contents, so asm1's table is compiled for it.
    "a file that takes a shipped model's composition": """
data = shipped_model_data("asm1")
data["model"]["name"] = "asm1_copy"
for species in data["species"]:
    for key in ("composition", "excluded_from_lab_cod", "nitrogen_form", "dissolved_gas"):
        species.pop(key, None)
path = f"{tmp}/copy.yaml"
with open(path, "w", encoding="utf-8") as f:
    yaml.safe_dump(data, f)
model = aquakin.load_model_from_file(path)
""" + _COMPARE,
    # The model loaded inside the trace is the one the cache gives afterwards.
    "a shipped model loaded inside the trace": """
def total(x):
    return x * aquakin.load_model("asm1").default_parameters().sum()

inside = float(jax.jit(total)(1.0))
model = aquakin.load_model("asm1")
assert abs(inside - float(model.default_parameters().sum())) < 1e-9
assert float(steady(model)(model.default_parameters())) > 0.0
""",
}


@pytest.mark.parametrize("case", _CASES)
def test_the_first_use_of_a_model_may_be_inside_jit(case, tmp_path):
    script = f"tmp = {str(tmp_path)!r}\n{_START}{_CASES[case]}"
    run = subprocess.run([sys.executable, "-W", "ignore", "-c", script], cwd=ROOT,
                         env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True,
                         timeout=600)
    assert run.returncode == 0, run.stderr[-2000:]
