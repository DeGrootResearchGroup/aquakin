"""Every shipped model has a declared validation against published data.

``CLAUDE.md`` asks each built-in model for a validation test against literature
data. A validation test declares the shipped models it validates with
``@pytest.mark.validates(*models, source=..., against=...)``
(``tests/validation_coverage.py`` explains the declaration and the checks).
This module holds the declarations to their rules, and ratchets the shipped
models no accepted declaration names: the recorded debt may only shrink, so a
new shipped model needs its validation (or the owner's approval of an entry).
"""

import textwrap
from pathlib import Path

import pytest

import aquakin
import aquakin.schema.loader
from tests.ratchet import ratchet_problems
from tests.validation_coverage import (
    ACCEPTED,
    BENCHMARK_ONLY,
    FULL,
    KINDS,
    LEVELS,
    NO_COMPARISON,
    NOT_VERIFIED,
    LoadRecorder,
    evidence_levels,
    models_in,
    scan_source,
    scan_validation_marks,
    scan_verification_marks,
    shipped_models,
    uncompared_counts,
    undeclared_modules,
    unloaded_models,
    unmarked_rhs_modules,
    unverified_counts,
    verification_levels,
)

VALIDATION_CONFTEST = Path(__file__).parents[1] / "validation" / "conftest.py"

# Shipped models with no counted comparison, measured or benchmark, each with
# the reason. Delete an entry when its model gains one. Never add one without the
# owner's approval. A benchmark is verification, not validation: asm1, asm2d and
# adm1 stay off this list only through their benchmarks (BSM1, BSM2, BSM1-P) and
# have no counted measured comparison; their level says so (BENCHMARK_ONLY).
RECORDED_NO_COMPARISON = {
    # Its BSM1 file compares it with asm1 only and says it is not a validation
    # against measured data: no published data set isolates the heterotroph
    # ammonium switch (#1630, step 5).
    "aquakin/models/asm1_ammonia_limitation.yaml": 1,
    # Only the strengite / Fe(OH)3 coexistence line, a closed form from published
    # solubility products, which the owner ruled is not a validation (#1630): it
    # shows the model implements its constants, not that it matches measured data.
    "aquakin/models/asm2d_chemp.yaml": 1,
    # Only the Rieger 2001 calibration check: the shipped model misses its data.
    "aquakin/models/asm3_biop.yaml": 1,
    # Only the coexistence closed form, as for asm2d_chemp; its test also has an
    # xfail case (#1660), which no declaration may carry.
    "aquakin/models/precipitation_metal_phosphate.yaml": 1,
    # As for precipitation_metal_phosphate.
    "aquakin/models/precipitation_metal_phosphate_bounded.yaml": 1,
    # Only the coexistence closed form (declared against="closed_form").
    "aquakin/models/precipitation_metal_phosphate_equilibrium.yaml": 1,
}

# Shipped models with no counted verification (a ``verifies`` mark), each with
# the reason. Delete an entry when its model gains one. Never add one without the
# owner's approval.
RECORDED_UNVERIFIED: dict[str, int] = {}

# Validation modules that validate no shipped model, each with the reason. A
# new module declares what it validates instead (tests/validation_coverage.py).
NOT_A_MODEL_VALIDATION = {
    "tests/validation/test_asm1_ammonia_limitation_bsm1.py": (
        "compares the variant with asm1 on BSM1; no data isolates the switch (#1630, step 5)"
    ),
    "tests/validation/test_asm2d_tud_holten.py": "a recorded finding, no comparison passes",
    "tests/validation/test_asm1_zele_petersen.py": (
        "partial: sludge, solids and mean effluent match; NH4 removal and the ammonium dynamics miss (#1630)"
    ),
    "tests/validation/test_asm3_biop_delft_haarlem.py": (
        "partial checks: the anaerobic plateau, poly-P and aerobic PHA at 8 d, and the Haarlem "
        "P/HAc range match; the full comparison doesn't (#1630)"
    ),
    "tests/validation/test_asm3_biop_makinia_batch.py": (
        "partial checks: the 10-20 degC slope of the specific nitrification rate matches, and "
        "a weak 21 degC nitrate uptake check passes; the absolute rates are undetermined (#1630)"
    ),
    "tests/validation/test_adm1_izzett_retention.py": (
        "a laboratory test that misses: methane and alkalinity are predicted, effluent COD, VFA and pH are not (#1742)"
    ),
    "tests/validation/test_adm1_siegrist_step.py": (
        "partial: gas and acetate after a step in load are predicted, propionate is not (#1742)"
    ),
    "tests/validation/test_biofilm_analytical.py": "the biofilm solver against analytical solutions",
    "tests/validation/test_bm1_biofilm_benchmark.py": "the biofilm solver against the IWA BM1 benchmark",
    "tests/validation/test_bm3_biofilm_benchmark.py": "the biofilm solver against the IWA BM3 benchmark",
    "tests/validation/test_n2o_pocquet_sbr.py": (
        "no rule against the measurements passes; recorded, not evidence (#1630, step 7)"
    ),
    "tests/validation/test_plantwide_bio_p_a2o.py": "a generated plant-wide model, not a shipped one",
    "tests/validation/test_plantwide_bio_p_full_scale.py": "a recorded finding about a plant-wide model, not a shipped one",
    "tests/validation/test_plantwide_bio_p_competition.py": "a generated plant-wide model, not a shipped one",
    "tests/validation/test_plantwide_core_bsm1.py": "a generated plant-wide model, not a shipped one",
    "tests/validation/test_plantwide_core_digester.py": "a generated plant-wide model, not a shipped one",
    "tests/validation/test_plantwide_nitrite_bsm1.py": "a generated plant-wide model, not a shipped one",
    "tests/validation/test_primclar_vs_bsm2_reference.py": "the primary clarifier unit against BSM2",
    "tests/validation/test_takacs_vs_bsm1_reference.py": "the Takacs settler unit against BSM1",
    "tests/validation/test_uv_h2o2_audenaert.py": (
        "every rule against the measurements misses, as the published model does; recorded, "
        "not evidence (#1630, step 7)"
    ),
}

SHIPPED = ("asm1", "adm1")


def _scan(body):
    """The declarations and problems of a test module with ``body``."""
    return scan_source(textwrap.dedent(body), "tests/validation/test_x.py", SHIPPED)


def test_every_validates_mark_follows_the_rules():
    """No ``validates`` mark in ``tests/validation`` breaks a rule of the declaration."""
    _, problems = scan_validation_marks()
    assert problems == []


def test_unvalidated_shipped_models_only_shrink():
    """The shipped models no accepted declaration names (neither measured nor
    benchmark) are exactly the recorded ones."""
    declarations, _ = scan_validation_marks()
    counts = uncompared_counts(declarations, shipped_models())

    def too_many(path, now, allowed):
        return (
            f"{path} has no validation test: add one against published data and mark it "
            f"@pytest.mark.validates (tests/validation_coverage.py)."
        )

    problems = ratchet_problems(
        counts,
        RECORDED_NO_COMPARISON,
        table="RECORDED_NO_COMPARISON in test_validation_coverage.py",
        too_many=too_many,
    )
    assert problems == []


def test_every_validation_module_says_what_it_validates():
    """Each validation module declares a model, holds only calibration checks, or
    is listed as validating no shipped model; the list has no stale entry."""
    undeclared = undeclared_modules()
    new = sorted(set(undeclared) - set(NOT_A_MODEL_VALIDATION))
    stale = sorted(set(NOT_A_MODEL_VALIDATION) - set(undeclared))
    assert not new, (
        f"{new} validate no declared model: mark each validation test with "
        f"@pytest.mark.validates (tests/validation_coverage.py), or, if the module "
        f"validates no shipped model, list it with the reason in NOT_A_MODEL_VALIDATION."
    )
    assert not stale, f"delete these NOT_A_MODEL_VALIDATION entries: {stale}"


def test_a_module_of_calibration_checks_alone_needs_no_declaration(tmp_path):
    """A module of calibration checks needs no mark; one with any other test does."""
    (tmp_path / "test_calib.py").write_text("def test_calibration_check_a(): pass\n")
    (tmp_path / "test_new.py").write_text(
        "def test_calibration_check_a(): pass\n\ndef test_matches_the_data(): pass\n"
    )
    (tmp_path / "test_marked.py").write_text(
        "import pytest\n\n@pytest.mark.validates('asm1', source='B', against='benchmark', "
        "parameters='shipped')\ndef test_a(): pass\n"
    )
    found = undeclared_modules(directory=tmp_path, root=tmp_path)
    assert found == ["test_new.py"]


def test_a_well_formed_declaration_is_found_with_its_source():
    """A function mark under a module ``validation`` mark is one declaration."""
    found, problems = _scan(
        """
        import pytest
        pytestmark = pytest.mark.validation

        @pytest.mark.validates(
            "asm1", "adm1", source="Alex 2008, Table 3", against="independent_data", parameters="published"
        )
        def test_effluent():
            pass

        def test_not_declared():
            pass
        """
    )
    assert problems == []
    assert found == [
        (
            "tests/validation/test_x.py::test_effluent",
            ["asm1", "adm1"],
            "Alex 2008, Table 3",
            "independent_data",
            "published",
        )
    ]


def test_a_class_validation_mark_counts_for_its_methods():
    """A ``validation`` mark on the class applies to a declared method."""
    found, problems = _scan(
        """
        import pytest

        @pytest.mark.validation
        class TestPlant:
            @pytest.mark.validates("asm1", source="BSM1", against="benchmark", parameters="shipped")
            def test_effluent(self):
                pass
        """
    )
    assert problems == []
    assert [f[0] for f in found] == ["tests/validation/test_x.py::test_effluent"]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            """
            @pytest.mark.validates("asm1", source="BSM1", against="independent_data", parameters="shipped")
            def test_a(): pass
            """,
            "test_a: a validates mark on a test without the validation mark",
        ),
        (
            """
            @pytest.mark.validation
            @pytest.mark.validates("asm1", source="BSM1", against="independent_data", parameters="shipped")
            def test_calibration_check_a(): pass
            """,
            "a calibration check is not a validation",
        ),
        (
            """
            @pytest.mark.validation
            @pytest.mark.xfail(strict=True, reason="#1")
            @pytest.mark.validates("asm1", source="BSM1", against="independent_data", parameters="shipped")
            def test_a(): pass
            """,
            "a test that may fail (xfail) is not a validation",
        ),
        (
            """
            MAY_STALL = pytest.mark.xfail(strict=False, reason="#1")

            @pytest.mark.validation
            @pytest.mark.parametrize("x", [1, pytest.param(2, marks=MAY_STALL)])
            @pytest.mark.validates("asm1", source="BSM1", against="independent_data", parameters="shipped")
            def test_a(x): pass
            """,
            "a test that may fail (xfail) is not a validation",
        ),
        (
            """
            @pytest.mark.validation
            @pytest.mark.parametrize("x", [pytest.param(2, marks=[pytest.mark.xfail])])
            @pytest.mark.validates("asm1", source="BSM1", against="independent_data", parameters="shipped")
            def test_a(x): pass
            """,
            "a test that may fail (xfail) is not a validation",
        ),
        (
            """
            @pytest.mark.validation
            @pytest.mark.validates("asm9", source="BSM1", against="independent_data", parameters="shipped")
            def test_a(): pass
            """,
            "validates ['asm9'], which are not shipped models",
        ),
        (
            """
            @pytest.mark.validation
            @pytest.mark.validates("asm1", source="  ", against="independent_data", parameters="shipped")
            def test_a(): pass
            """,
            "has an empty source=",
        ),
        (
            """
            @pytest.mark.validation
            @pytest.mark.validates("asm1", source="BSM1", against="our own output", parameters="shipped")
            def test_a(): pass
            """,
            "has against='our own output', not one of",
        ),
        (
            """
            @pytest.mark.validation
            @pytest.mark.validates("asm1", source="BSM1", against="independent_data", parameters="tuned")
            def test_a(): pass
            """,
            "has parameters='tuned', not one of ['published', 'shipped']",
        ),
        (
            """
            @pytest.mark.validation
            @pytest.mark.validates("asm1", source="BSM1")
            def test_a(): pass
            """,
            "takes exactly the keywords source=, against= and parameters=",
        ),
        (
            """
            @pytest.mark.validation
            @pytest.mark.validates(MODEL, source="BSM1", against="independent_data", parameters="shipped")
            def test_a(): pass
            """,
            "must name its models as string literals",
        ),
        (
            """
            @pytest.mark.validation
            @pytest.mark.validates(source="BSM1", against="independent_data", parameters="shipped")
            def test_a(): pass
            """,
            "must name its models as string literals",
        ),
        (
            """
            @pytest.mark.validation
            @pytest.mark.validates("asm1", source=SOURCE, against="independent_data", parameters="shipped")
            def test_a(): pass
            """,
            "must give source= as a string literal",
        ),
        (
            """
            @pytest.mark.validation
            @pytest.mark.validates
            def test_a(): pass
            """,
            "is not called with the models it validates",
        ),
        (
            """
            pytestmark = [
                pytest.mark.validation,
                pytest.mark.validates("asm1", source="B", against="independent_data", parameters="shipped"),
            ]

            def test_a(): pass
            """,
            "put the validates mark on each test, not on the module",
        ),
    ],
)
def test_a_declaration_breaking_a_rule_is_refused(body, message):
    """Each rule of the declaration refuses the mark that breaks it, by message."""
    found, problems = _scan("import pytest\n" + textwrap.dedent(body))
    assert found == []
    assert len(problems) == 1
    assert message in problems[0]


def test_a_models_level_is_its_best_counted_declaration():
    """A model's evidence level is the best counted ``against=`` among its
    declarations; a benchmark alone is reported as verification with no counted
    measured comparison; ``closed_form`` counts for nothing, so a model with only
    that has no comparison, and only such a model is counted as missing."""
    assert LEVELS == ("independent_data", "source_data", "benchmark")
    assert ACCEPTED == set(LEVELS) == set(KINDS) - {"closed_form"}
    declarations = [
        ("t::a", ["asm1"], "BSM1", "benchmark", "published"),
        ("t::b", ["asm1", "asm3"], "Koch", "source_data", "published"),
        ("t::c", ["asm3"], "BSM1", "benchmark", "shipped"),
        ("t::d", ["adm1"], "Ksp", "closed_form", "shipped"),
        ("t::e", ["asm2d"], "Wols", "independent_data", "shipped"),
        ("t::f", ["asm2d"], "Wols", "source_data", "shipped"),
        ("t::g", ["bsm"], "BSM2", "benchmark", "shipped"),
    ]
    shipped = ["adm1", "asm1", "asm2d", "asm3", "bsm", "uv"]
    assert evidence_levels(declarations, shipped) == {
        "adm1": NO_COMPARISON,
        "asm1": "source_data",
        "asm2d": "independent_data",
        "asm3": "source_data",
        "bsm": BENCHMARK_ONLY,
        "uv": NO_COMPARISON,
    }
    assert uncompared_counts(declarations, shipped) == {
        "aquakin/models/adm1.yaml": 1,
        "aquakin/models/uv.yaml": 1,
    }


def test_the_recorder_credits_a_load_to_the_file_on_the_stack(tmp_path):
    """A load through ``aquakin`` or ``aquakin.schema.loader`` is credited to the
    calling file in the recorder's directory, and uninstall restores the loaders."""
    originals = (aquakin.load_model, aquakin.schema.loader.load_model)
    recorder = LoadRecorder(directory=tmp_path).install()
    try:
        assert recorder.loaded_by(__file__) == set()
        helper = tmp_path / "helper.py"
        helper.write_text("import aquakin.schema.loader\n\ndef load():\n    return aquakin.schema.loader.load_model('adm1')\n")
        namespace = {}
        exec(compile(helper.read_text(), str(helper), "exec"), namespace)
        model = namespace["load"]()
        aquakin.load_model("asm1")
    finally:
        recorder.uninstall()
    assert model.name == "adm1"
    assert recorder.loaded_by(helper) == {"adm1"}
    assert recorder.loaded_by(__file__) == set()
    assert (aquakin.load_model, aquakin.schema.loader.load_model) == originals


def test_a_declared_model_counts_as_used_from_a_fixture_or_a_load():
    """A declared model is used when a fixture value is that model or a loader
    returned it; the names neither covers are reported."""
    asm1 = aquakin.load_model("asm1")
    used = models_in([asm1, 3.0, "asm3"]) | {"adm1"}
    assert used == {"asm1", "adm1"}
    assert unloaded_models(["asm1", "adm1", "asm3"], used) == ["asm3"]
    assert unloaded_models(["asm1"], set()) == ["asm1"]


def test_a_test_written_extends_file_stands_for_its_nearest_shipped_model(tmp_path):
    """A file a test writes with ``extends:`` stands for the shipped model it
    extends (its own name too); a file extending a shipped variant stands for that
    variant, not for the variant's base; a shipped variant loaded by name stands
    only for itself."""
    from tests.helpers import write_yaml
    from tests.validation_coverage import credited_models

    body = 'extends: {base}\nmodel: {{name: {name}, version: "1.0"}}\n'
    direct = aquakin.load_model_from_file(
        write_yaml(tmp_path, body.format(base="asm1", name="asm1_lab"))
    )
    (tmp_path / "v").mkdir()
    via_variant = aquakin.load_model_from_file(
        write_yaml(tmp_path / "v", body.format(base="asm1_ammonia_limitation", name="lab"))
    )
    assert credited_models(direct) == {"asm1_lab", "asm1"}
    assert credited_models(via_variant) == {"lab", "asm1_ammonia_limitation"}
    assert credited_models(aquakin.load_model("asm1_ammonia_limitation")) == {
        "asm1_ammonia_limitation"
    }
    assert unloaded_models(["asm1"], models_in([direct])) == []


# --- verification (#1739, step 5) ----------------------------------------------


def test_every_verifies_mark_follows_the_rules():
    """No ``verifies`` mark in ``tests/unit`` or ``tests/validation`` breaks a rule."""
    _, problems = scan_verification_marks()
    assert problems == []


def test_unverified_shipped_models_only_shrink():
    """The shipped models no ``verifies`` mark names are exactly the recorded ones."""
    verifications, _ = scan_verification_marks()
    counts = unverified_counts(verifications, shipped_models())

    def too_many(path, now, allowed):
        return (
            f"{path} has no verification: check it rate by rate against its published "
            f"equations, or against a benchmark, and mark the test @pytest.mark.verifies "
            f"(tests/validation_coverage.py)."
        )

    problems = ratchet_problems(
        counts, RECORDED_UNVERIFIED, table="RECORDED_UNVERIFIED in test_validation_coverage.py",
        too_many=too_many,
    )
    assert problems == []


def test_every_published_rhs_module_says_what_it_verifies():
    """Each ``tests/unit/test_*_published_rhs.py`` carries a ``verifies`` mark."""
    assert unmarked_rhs_modules() == []


def test_a_published_rhs_module_without_a_mark_is_found(tmp_path):
    (tmp_path / "test_x_published_rhs.py").write_text("def test_a(): pass\n")
    (tmp_path / "test_y_published_rhs.py").write_text(
        "import pytest\n\n@pytest.mark.verifies('asm1', source='S', against='benchmark', "
        "scope='full')\ndef test_a(): pass\n"
    )
    assert unmarked_rhs_modules(tmp_path, tmp_path) == ["test_x_published_rhs.py"]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("@pytest.mark.verifies('asm1', source='S', against='benchmark', scope='full')\n"
         "def test_calibration_check_a(): pass\n", "a calibration check is not a verification"),
        ("@pytest.mark.xfail\n@pytest.mark.verifies('asm1', source='S', against='benchmark', "
         "scope='full')\ndef test_a(): pass\n", "a test that may fail (xfail) is not a verification"),
        ("@pytest.mark.verifies('asm1', source='S', against='closed_form', scope='full')\n"
         "def test_a(): pass\n", "has against='closed_form'"),
        ("@pytest.mark.verifies('asm1', source='S', against='benchmark', scope='partial: ')\n"
         "def test_a(): pass\n", "has scope='partial:'"),
        ("@pytest.mark.verifies('asm1', source='S', against='benchmark', scope='most')\n"
         "def test_a(): pass\n", "has scope='most'"),
        ("@pytest.mark.verifies('asm1', source='S', against='benchmark')\n"
         "def test_a(): pass\n", "takes exactly the keywords source=, against= and scope="),
        ("@pytest.mark.verifies('nope', source='S', against='benchmark', scope='full')\n"
         "def test_a(): pass\n", "which are not shipped models"),
        ("pytestmark = pytest.mark.verifies('asm1', source='S', against='benchmark', scope='full')\n"
         "def test_a(): pass\n", "put the verifies mark on each test, not on the module"),
    ],
)
def test_a_verifies_mark_breaking_a_rule_is_refused(body, message):
    declarations, problems = scan_source("import pytest\n" + body, "t.py", ["asm1"], "verifies")
    assert declarations == []
    assert len(problems) == 1 and message in problems[0], problems


def test_a_verifies_mark_needs_no_validation_mark_and_keeps_its_scope():
    body = (
        "import pytest\n\n@pytest.mark.verifies('asm1', 'adm1', source='BSM2', against='benchmark', "
        "scope='partial: the digester only')\ndef test_a(): pass\n"
    )
    declarations, problems = scan_source(body, "t.py", ["asm1", "adm1"], "verifies")
    assert problems == []
    assert declarations == [("t.py::test_a", ["asm1", "adm1"], "BSM2", "benchmark", "partial: the digester only")]


def test_a_models_verification_is_full_if_any_mark_is():
    """A full mark wins; otherwise the partial scopes are joined; a model with
    no mark is not verified and is the only one counted as missing."""
    verifications = [
        ("t::a", ["asm1"], "S", "benchmark", "partial: b"),
        ("t::b", ["asm1"], "S", "published_equations", FULL),
        ("t::c", ["asm3"], "S", "published_equations", "partial: z"),
        ("t::d", ["asm3"], "S", "another_model", "partial: a"),
        ("t::e", ["asm3"], "S", "another_model", "partial: a"),
    ]
    shipped = ["asm1", "asm3", "uv"]
    assert verification_levels(verifications, shipped) == {
        "asm1": FULL, "asm3": "partial: a; partial: z", "uv": NOT_VERIFIED,
    }
    assert unverified_counts(verifications, shipped) == {"aquakin/models/uv.yaml": 1}


_CASE_MARKED = """
import pytest

import aquakin

pytestmark = pytest.mark.validation

CASES = [
    pytest.param("asm1", marks=pytest.mark.validates(
        "asm1", source="S", against="benchmark", parameters="shipped")),
    pytest.param("asm3", marks=pytest.mark.validates(
        "asm3", source="S", against="benchmark", parameters="shipped")),
]


@pytest.mark.parametrize("name", CASES)
def test_loads_its_model(name):
    aquakin.load_model(name)
"""

_WRONG_CASE = """
import pytest

import aquakin

pytestmark = pytest.mark.validation


@pytest.mark.parametrize("name", [
    pytest.param("asm1", marks=pytest.mark.validates(
        "asm1", source="S", against="benchmark", parameters="shipped")),
    pytest.param("asm3", marks=pytest.mark.validates(
        "asm2d", source="S", against="benchmark", parameters="shipped")),
])
def test_loads_a_model(name):
    aquakin.load_model(name)
"""


def _run_validation_conftest(tmp_path, *args):
    import subprocess
    import sys

    (tmp_path / "conftest.py").write_text(VALIDATION_CONFTEST.read_text())
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rE", *args],
        cwd=VALIDATION_CONFTEST.parents[2], capture_output=True, text=True,
    ).stdout


def test_one_case_run_alone_passes_its_check(tmp_path):
    """The validation conftest checks each case's declaration on its own (#1808):
    one case of a test run alone, as a shard or ``-k`` runs it, passes."""
    (tmp_path / "test_case_marked.py").write_text(_CASE_MARKED)
    out = _run_validation_conftest(tmp_path, str(tmp_path), "-k", "asm1")
    assert "1 passed" in out and "error" not in out, out


def test_a_case_declaring_a_model_it_never_loads_is_refused(tmp_path):
    """Each case's declaration is checked, not only the first case's: a second
    case that declares a model nobody loads is refused."""
    (tmp_path / "test_wrong_case.py").write_text(_WRONG_CASE)
    out = _run_validation_conftest(tmp_path, str(tmp_path))
    assert "2 passed" in out and "1 error" in out, out
    assert "{'test_loads_a_model[asm3]': ['asm2d']}" in out, out


def test_a_validates_mark_on_a_case_is_read_directly_or_through_a_module_list():
    """A ``validates`` mark on a ``pytest.param`` counts as the test's declaration,
    whether the cases are written in the decorator or in a module-level list."""
    module = textwrap.dedent(
        """
        import pytest
        pytestmark = pytest.mark.validation
        CASES = [pytest.param("asm1", marks=pytest.mark.validates(
            "asm1", source="A", against="benchmark", parameters="shipped"))]

        @pytest.mark.parametrize("m", CASES)
        def test_listed(m): pass

        @pytest.mark.parametrize("m", [pytest.param("asm3", marks=[pytest.mark.validates(
            "asm3", source="B", against="source_data", parameters="published")])])
        def test_inline(m): pass
        """
    )
    declarations, problems = scan_source(module, "t.py", ["asm1", "asm3"])
    assert problems == []
    assert declarations == [
        ("t.py::test_listed", ["asm1"], "A", "benchmark", "shipped"),
        ("t.py::test_inline", ["asm3"], "B", "source_data", "published"),
    ]


def test_a_module_declaring_only_on_its_cases_is_declared(tmp_path):
    (tmp_path / "test_cases.py").write_text(
        "import pytest\n\n@pytest.mark.parametrize('m', [pytest.param('asm1', marks=pytest.mark.validates("
        "'asm1', source='A', against='benchmark', parameters='shipped'))])\ndef test_a(m): pass\n"
    )
    assert undeclared_modules(tmp_path, tmp_path) == []


def test_a_verifies_mark_on_a_case_is_read():
    """A ``verifies`` mark on a ``pytest.param`` counts, as a ``validates`` one does."""
    module = textwrap.dedent(
        """
        import pytest

        @pytest.mark.parametrize("m", [pytest.param("asm1", marks=pytest.mark.verifies(
            "asm1", source="A", against="benchmark", scope="full"))])
        def test_case(m): pass
        """
    )
    declarations, problems = scan_source(module, "t.py", ["asm1"], "verifies")
    assert problems == []
    assert declarations == [("t.py::test_case", ["asm1"], "A", "benchmark", "full")]

