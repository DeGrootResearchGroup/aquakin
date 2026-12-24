"""The Verification and validation pages and their figures stay in step with the tests.

``docs/model_validation.md`` (the section's landing page) and its page per
model, ``docs/vv_<model>.md``, show figures that
``scripts/validation_figures.py`` draws from the cases of ``tests/validation/``. Drawing them takes minutes (the
``slow`` ``tests/integration/test_validation_figures.py`` does), so here only
what can go stale without a solve is checked: every validation module has a
figure or a stated reason for none, every figure is committed and shown on a
page, and no page shows an image the script does not draw. The script's own
helpers are checked by value.
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from tests.script_repo import load_script
from tests.validation_coverage import (
    BENCHMARK_ONLY,
    FULL,
    NO_COMPARISON,
    PARTIAL_PREFIX,
    scan_verification_marks,
    shipped_models,
    verification_levels,
)

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "model_validation.md"
MODEL_PAGES = sorted((ROOT / "docs").glob("vv_*.md"))
IMAGES = ROOT / "docs" / "images" / "validation"

figures = load_script("validation_figures")


def _validation_modules():
    return {p.stem for p in (ROOT / "tests" / "validation").glob("test_*.py")}


def _page_images():
    """The validation images the pages show, by figure name."""
    text = "".join(page.read_text() for page in (PAGE, *MODEL_PAGES))
    return set(re.findall(r"images/validation/([\w-]+)\.png", text))


def test_every_validation_module_has_a_figure_or_a_reason_for_none():
    with_figure = {m for fig in figures.FIGURES.values() for m in fig.modules}
    assert with_figure | set(figures.NO_FIGURE) == _validation_modules()
    assert not with_figure & set(figures.NO_FIGURE), "a module is listed with a figure and without"


def test_every_figure_is_committed_and_shown_on_the_page():
    names = set(figures.FIGURES)
    committed = {p.stem for p in IMAGES.glob("*.png")}
    assert names == committed, "redraw with `python scripts/validation_figures.py`, and delete what it no longer draws"
    assert names == _page_images()


def test_the_page_is_in_the_models_section():
    """The section is a root entry of the documentation, after Models, the
    catalogue links it, and its landing page links every model page."""
    index = (ROOT / "docs" / "index.md").read_text()
    assert "\nmodels\nmodel_validation\n" in index
    assert "(model_validation.md)" in (ROOT / "docs" / "model_catalog.md").read_text()
    assert MODEL_PAGES, "the model pages are docs/vv_<model>.md"
    for page in MODEL_PAGES:
        assert f"({page.name})" in PAGE.read_text(), page.name


class _Fit:
    """A stand-in calibration result with the fields ``fit_label`` reads."""

    def __init__(self, values, std=None, at_bound=None):
        self.params_named = values
        self.params_named_std = std
        self.at_bound = at_bound or {}


@pytest.mark.parametrize(
    ("fit", "expected"),
    [
        (_Fit({"k": 1.234567}, {"k": 0.0456}), "k = 1.23 ± 0.046"),
        (_Fit({"k": 20.0}, {"k": float("nan")}, {"k": "upper"}), "k = 20 (on its upper bound)"),
        (_Fit({"k": 0.5}, {"k": float("nan")}), "k = 0.5"),
        (_Fit({"a": 1.0, "b": 2.0}, None), "a = 1, b = 2"),
    ],
)
def test_fit_label_gives_value_and_standard_error_or_the_bound(fit, expected):
    assert figures.fit_label(fit, list(fit.params_named)) == expected


def test_legend_below_lists_each_label_once():
    fig, axes = plt.subplots(1, 2)
    for ax in axes:
        ax.plot([0, 1], [0, 1], label="model")
        ax.plot([0, 1], [1, 0], label="measured")
    figures.legend_below(fig, ncol=2)
    labels = [t.get_text() for t in fig.legends[0].get_texts()]
    plt.close(fig)
    assert labels == ["model", "measured"]


def test_save_writes_the_figure_with_its_source_line(tmp_path, monkeypatch):
    """The saved image is the figure, with the registered source under it."""
    monkeypatch.setitem(figures.FIGURES, "probe", figures.Figure(("m",), plt.figure, "Somebody (2000), Fig. 1"))
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    texts = []
    original = fig.text
    monkeypatch.setattr(fig, "text", lambda *a, **k: texts.append(a[2]) or original(*a, **k))
    path = figures.save(fig, "probe", tmp_path)
    assert path == tmp_path / "probe.png"
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert texts == ["Data: Somebody (2000), Fig. 1"]


def test_dissolved_log10_p_converts_mol_per_m3_to_mol_per_litre():
    class Model:
        species = ("S_Fe3", "S_PO4")

    assert figures.dissolved_log10_p(Model(), np.array([5.0, 2.0])) == pytest.approx(np.log10(2e-3), rel=1e-12)


#: The landing table's wording -> the ``against=`` level of the validates marks
#: (``tests/validation_coverage.py``): the first bold term of the Validation
#: cell's "here:" part, or **benchmark** in its Verification cell.
PAGE_LEVELS = {
    "independent": "independent_data",
    "own source": "source_data",
    "benchmark": BENCHMARK_ONLY,
}


def _row_models(cell, shipped):
    """The shipped models a table row's first cell names.

    ``_n2o_nhx`` after ``asm3_2step_n2o`` abbreviates ``asm3_2step_n2o_nhx``, and
    ``(all three)`` after a name means every shipped model that starts with it.
    """
    models = []
    for name in re.findall(r"`([\w]+)`", cell):
        if name.startswith("_") and models:
            stem = models[-1]
            name = stem[: stem.rfind(name.split("_")[1]) - 1] + name
        models.append(name)
    if "(all three)" in cell:
        models = [m for m in shipped if m.startswith(models[0])]
    return models


def _row_level(verification, validation):
    """A row's level: the first bold term after "here:" in its Validation cell,
    else a **benchmark** in its Verification cell, else no comparison."""
    here = validation.split("here:", 1)[1] if "here:" in validation else ""
    bold = re.search(r"\*\*([^*]+)\*\*", here)
    if bold:
        return PAGE_LEVELS[bold.group(1)]
    if "**benchmark**" in verification:
        return PAGE_LEVELS["benchmark"]
    return NO_COMPARISON


def page_levels(text, shipped):
    """Model -> evidence level, from each row of the landing page's table of
    models (columns: model, use, verification, validation). A model named in
    two rows raises, so each shipped model is listed exactly once."""
    table = text.split("## The models", 1)[1].split("\n## ", 1)[0]
    levels = {}
    for line in table.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 4 or not cells[0].startswith(("`", "[`")):
            continue
        for model in _row_models(cells[0], shipped):
            if model in levels:
                raise ValueError(f"{model} is listed twice in the table of models")
            levels[model] = _row_level(cells[2], cells[3])
    return levels


def test_the_page_states_each_models_level_as_the_validates_marks_do():
    """The level the page gives each shipped model in its "At a glance" tables is
    the one the ``validates`` marks of tests/validation give it, so the page and
    the validation-coverage check cannot disagree."""
    from tests.validation_coverage import evidence_levels, scan_validation_marks, shipped_models

    shipped = shipped_models()
    declarations, _ = scan_validation_marks()
    assert page_levels(PAGE.read_text(), shipped) == evidence_levels(declarations, shipped)


def test_page_levels_reads_abbreviations_groups_and_the_first_bold_term():
    """An abbreviated name, a linked row, a group row, a bold term outside the
    "here:" part, the benchmark fallback and the next section's rows are read as
    the page means them."""
    text = (
        "## The models\n\n| Model | Use | Verification | Validation |\n|---|---|---|---|\n"
        "| [`asm3_2step_n2o`, `_n2o_nhx`](p.md) | x | y | literature; here: **own source**; **independent** missed |\n"
        "| `precipitation_metal_phosphate` (all three) | x | **benchmark** | in the literature: **independent**; here: misses |\n"
        "| `asm1` | x | **benchmark**: BSM1 | here: no measured comparison |\n\n"
        "## Next\n| `adm1` | x | y | here: **independent** |\n"
    )
    shipped = [
        "adm1",
        "asm1",
        "asm3_2step_n2o",
        "asm3_2step_n2o_nhx",
        "precipitation_metal_phosphate",
        "precipitation_metal_phosphate_bounded",
    ]
    assert page_levels(text, shipped) == {
        "asm3_2step_n2o": "source_data",
        "asm3_2step_n2o_nhx": "source_data",
        "precipitation_metal_phosphate": BENCHMARK_ONLY,
        "precipitation_metal_phosphate_bounded": BENCHMARK_ONLY,
        "asm1": BENCHMARK_ONLY,
    }
    unverified = "## The models\n\n| `asm1` | x | y | here: none |\n"
    assert page_levels(unverified, shipped) == {"asm1": NO_COMPARISON}


def test_page_levels_refuses_a_model_listed_twice():
    text = "## The models\n\n| `asm1` | x | y | here: **own source** |\n| `asm1` | x | y | z |\n"
    with pytest.raises(ValueError, match="asm1 is listed twice"):
        page_levels(text, ["asm1"])


def page_verdicts(text, shipped, docs=ROOT / "docs"):
    """Model -> ``"full"``, ``"partial"`` or ``"none"``: the verdict its own page
    opens with (``**Verified**``, ``**Verified in part**`` or anything else),
    each model's page read from its link in the landing page's table of models."""
    table = text.split("## The models", 1)[1].split("\n## ", 1)[0]
    verdicts = {}
    for line in table.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        link = re.search(r"\]\(([\w.]+\.md)\)", cells[0]) if cells else None
        if not link:
            continue
        body = (docs / link.group(1)).read_text().split("\n\n", 1)[1]
        verdict = re.match(r"\*\*([^*]+)\*\*", body.lstrip())
        word = verdict.group(1).rstrip(":") if verdict else ""
        state = {"Verified": "full", "Verified in part": "partial"}.get(word, "none")
        for model in _row_models(cells[0], shipped):
            verdicts[model] = state
    return verdicts


def test_each_pages_verdict_says_what_its_verifies_marks_do():
    """A model whose verification marks are all partial has a page that opens
    with "Verified in part", and a model with a full mark one that opens with
    "Verified": the page cannot claim more, or less, than the marks."""
    shipped = shipped_models()
    verifications, _ = scan_verification_marks()
    expected = {
        model: "full" if level == FULL else "partial" if level.startswith(PARTIAL_PREFIX) else "none"
        for model, level in verification_levels(verifications, shipped).items()
    }
    assert page_verdicts(PAGE.read_text(), shipped) == expected


def test_page_verdicts_reads_each_rows_page(tmp_path):
    """The verdict is the first bold term after the title of the linked page."""
    (tmp_path / "a.md").write_text("# a\n\n**Verified in part**: x. **Validated** y.\n")
    (tmp_path / "b.md").write_text("# b\n\n**Verified** rate by rate.\n")
    (tmp_path / "c.md").write_text("# c\n\n**Not yet verified rate by rate.**\n")
    text = (
        "## The models\n\n| Model | Use | Verification | Validation |\n|---|---|---|---|\n"
        "| [`asm1`](a.md) | x | y | z |\n| [`asm3`](b.md) | x | y | z |\n| [`uv`](c.md) | x | y | z |\n"
    )
    assert page_verdicts(text, ["asm1", "asm3", "uv"], tmp_path) == {
        "asm1": "partial", "asm3": "full", "uv": "none",
    }

