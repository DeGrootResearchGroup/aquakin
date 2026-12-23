"""Every figure of the Verification and validation pages can still be drawn.

``scripts/validation_figures.py`` draws the figures of the
``docs/vv_<model>.md`` pages from the validation cases; this runs each into a
temporary directory, so a change to a case's set-up that breaks a figure is
found on the merge to ``main``, not at the next redraw. One test per figure, so
the slow shards share them. Whether the committed images still show the current
numbers is the redraw's business (the script's docstring); the fast
``tests/unit/test_validation_page.py`` checks the pages against the figure list.
"""

import pytest

from tests.script_repo import load_script

figures = load_script("validation_figures")


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(figures.FIGURES))
def test_figure_draws(name, tmp_path, restored_model_cache):
    """The figure draws and saves as a PNG with every panel plotted. The
    figure's compiled programs are dropped after it, as the script does between
    figures (``release_compiled_programs`` clears the model cache, which
    ``restored_model_cache`` puts back): the figures together outgrow a
    worker's memory otherwise."""
    fig = figures.FIGURES[name].draw()
    assert all(ax.has_data() for ax in fig.axes)
    path = figures.save(fig, name, tmp_path)
    figures.release_compiled_programs()
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
