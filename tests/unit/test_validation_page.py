"""The model validation page and its figures stay in step with the validation tests.

``docs/model_validation.md`` and its family pages, ``docs/validation_*.md``,
show figures that ``scripts/validation_figures.py`` draws from the cases of
``tests/validation/``. Drawing them takes minutes (the
``slow`` ``tests/integration/test_validation_figures.py`` does), so here only
what can go stale without a solve is checked: every validation module has a
figure or a stated reason for none, every figure is committed and shown on the
page, and the page shows no image the script does not draw. The script's own
helpers are checked by value.
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from tests.script_repo import load_script

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "model_validation.md"
FAMILY_PAGES = sorted((ROOT / "docs").glob("validation_*.md"))
IMAGES = ROOT / "docs" / "images" / "validation"

figures = load_script("validation_figures")


def _validation_modules():
    return {p.stem for p in (ROOT / "tests" / "validation").glob("test_*.py")}


def _page_images():
    """The validation images the pages show, by figure name."""
    text = "".join(page.read_text() for page in (PAGE, *FAMILY_PAGES))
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
    models = (ROOT / "docs" / "models.md").read_text()
    assert "model_validation" in models
    assert "(model_validation.md)" in (ROOT / "docs" / "model_catalog.md").read_text()
    assert FAMILY_PAGES, "the family pages are docs/validation_*.md"
    for page in FAMILY_PAGES:
        assert page.stem in models, page.name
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


#: The page's evidence wording -> the ``against=`` level of the validates marks
#: (``tests/validation_coverage.py``).
PAGE_LEVELS = {
    "independent": "independent_data",
    "own source": "source_data",
    "benchmark only": "benchmark",
    "not validated": "not validated",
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


def page_levels(text, shipped):
    """Model -> evidence level, from the first bold term of each row's evidence
    cell in the page's "At a glance" tables."""
    glance = text.split("## At a glance", 1)[1].split("\n## ", 1)[0]
    levels = {}
    for line in glance.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3 or not cells[0].startswith("`"):
            continue
        bold = re.search(r"\*\*([^*]+)\*\*", cells[2])
        for model in _row_models(cells[0], shipped):
            levels[model] = PAGE_LEVELS[bold.group(1)]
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
    """An abbreviated name, a group row and a second bold term are read as the
    page means them."""
    text = (
        "## At a glance\n\n| Model | Use | Evidence | Agreement |\n|---|---|---|---|\n"
        "| `asm3_2step_n2o`, `_n2o_nhx` | x | **own source**; **independent** missed | y |\n"
        "| `precipitation_metal_phosphate` (all three) | x | **not validated**; pH 4-7 | y |\n"
        "| `asm1` | x | **benchmark only**; BSM1 | y |\n\n## Next\n| `adm1` | x | **independent** | y |\n"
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
        "precipitation_metal_phosphate": "not validated",
        "precipitation_metal_phosphate_bounded": "not validated",
        "asm1": "benchmark",
    }
