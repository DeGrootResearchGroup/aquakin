"""Every parameter value in a model file names its literature source.

A parameter's ``reference:`` (or the file's ``parameters_reference:``, which
covers every parameter declared in the same file that gives none of its own)
says where its ``value`` comes from, so the number can be checked against its
source when the model is reviewed. The shipped models and the example models
are checked; test fixtures are not.

Most parameters predate the key, so the parameters without a source are counted
per file and held to ``RECORDED_UNSOURCED``: a new model, or a parameter added
to an old one, must name its source, and a file whose count falls must have its
entry lowered (``tests/ratchet.py``).
"""

from pathlib import Path

import yaml

import aquakin
from tests.ratchet import ratchet_problems

ROOT = Path(__file__).resolve().parents[2]

#: Model file -> parameters it declares with no source. Lower an entry when
#: sources are added; never raise one (``scripts/check_test_integrity.py``
#: refuses it without the owner's ``test-weakening-approved``).
RECORDED_UNSOURCED = {
    "aquakin/models/adm1.yaml": 89,
    "aquakin/models/asm1.yaml": 19,
    "aquakin/models/asm1_ammonia_limitation.yaml": 1,
    "aquakin/models/asm2d.yaml": 71,
    "aquakin/models/asm2d_chemp.yaml": 3,
    "aquakin/models/asm2d_tud.yaml": 78,
    "aquakin/models/asm3.yaml": 41,
    "aquakin/models/asm3_2step.yaml": 49,
    "aquakin/models/asm3_2step_anammox.yaml": 7,
    "aquakin/models/asm3_2step_comammox.yaml": 5,
    "aquakin/models/asm3_2step_n2o.yaml": 17,
    "aquakin/models/asm3_biop.yaml": 69,
    "aquakin/models/ozone_bromate.yaml": 7,
    "aquakin/models/precipitation_metal_phosphate.yaml": 4,
    "aquakin/models/precipitation_metal_phosphate_bounded.yaml": 4,
    "aquakin/models/precipitation_metal_phosphate_equilibrium.yaml": 1,
    "aquakin/models/precipitation_struvite_calcite.yaml": 2,
    "aquakin/models/uv_h2o2.yaml": 3,
    "aquakin/models/wats_sewer.yaml": 42,
    "examples/ozone_demand.yaml": 2,
    "examples/plantwide/models/plantwide_bio_p.yaml": 55,
    "examples/plantwide/models/plantwide_core.yaml": 54,
    "examples/plantwide/models/plantwide_nitrite.yaml": 25,
    "examples/projects/bsm2/models/asm1_bsm2.yaml": 19,
}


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


def declared_parameters(doc):
    """``(name, entry)`` for every parameter a model file declares itself:
    model-level, reaction-local, and each mineral's ``rate_constant``."""
    found = list((doc.get("parameters") or {}).items())
    for reaction in doc.get("reactions") or []:
        prefix = f"{reaction.get('name')}."
        found += [(prefix + n, e) for n, e in (reaction.get("parameters") or {}).items()]
    for mineral in (doc.get("precipitation") or {}).get("minerals") or []:
        if mineral.get("rate_constant") is not None:
            found.append((f"{mineral.get('name')}.rate_constant", mineral["rate_constant"]))
    return found


def unsourced(doc):
    """The parameters a model file declares without a source of their own and
    without a ``parameters_reference`` to fall back on."""
    if str(doc.get("parameters_reference") or "").strip():
        return []
    return [
        name
        for name, entry in declared_parameters(doc)
        if not str((entry or {}).get("reference") or "").strip()
    ]


def test_every_parameter_names_its_source_or_is_recorded():
    counts = {}
    for path in model_files():
        missing = unsourced(yaml.safe_load((ROOT / path).read_text()))
        if missing:
            counts[path] = len(missing)
    problems = ratchet_problems(
        counts,
        RECORDED_UNSOURCED,
        table="RECORDED_UNSOURCED in tests/unit/test_parameter_sources.py",
        too_many=lambda path, now, allowed: (
            f"{path} declares {now} parameters with no source, more than its recorded "
            f"{allowed}: give each new parameter a `reference:` (or the file a "
            "`parameters_reference:`) naming where its value comes from."
        ),
    )
    assert problems == []


def test_the_shipped_and_example_models_are_found():
    files = model_files()
    assert "aquakin/models/asm1.yaml" in files
    assert "examples/plantwide/models/plantwide_core.yaml" in files
    assert "examples/projects/bsm2/flowsheet.yaml" not in files


_MODEL = """
model: {name: m}
species: [{name: A}]
parameters:
  k: {value: 1.0}
  K2: {value: 2.0, reference: "Gujer (2006)"}
  K3: {value: 3.0, reference: "   "}
reactions:
  - name: r
    rate: "k*[A]"
    parameters: {kr: {value: 1.0}}
    stoichiometry: {A: -1}
precipitation:
  minerals:
    - {name: M, rate_constant: {value: 20.0}}
"""


def test_a_parameter_without_a_source_is_counted_wherever_it_is_declared():
    """Model-level, reaction-local and a mineral's rate constant; a blank
    reference is no reference."""
    assert unsourced(yaml.safe_load(_MODEL)) == ["k", "K3", "r.kr", "M.rate_constant"]


def test_the_file_default_covers_every_parameter():
    doc = yaml.safe_load(_MODEL)
    doc["parameters_reference"] = "Henze et al. (1987)"
    assert unsourced(doc) == []
    doc["parameters_reference"] = "  "
    assert len(unsourced(doc)) == 4


def test_the_schema_accepts_both_keys(tmp_path):
    path = tmp_path / "m.yaml"
    path.write_text(
        "parameters_reference: 'Henze et al. (1987)'\n"
        + _MODEL.replace("precipitation:\n  minerals:\n    - {name: M, rate_constant: {value: 20.0}}\n", "")
    )
    model = aquakin.load_model_from_file(path)
    assert sorted(model.param_index) == ["K2", "K3", "k", "r.kr"]
