"""A validation test really loads the models its ``validates`` mark names.

``tests/validation_coverage.py`` explains the declaration. A static check
cannot see a model loaded indirectly (``bsm2_asm1_model()``, a builder, a
fixture chain), so here, where the validation tests run, each marked test is
checked after it runs: every model it names must be one of its fixture values or
have been returned by ``load_model`` / ``load_model_from_file`` with its module
on the call stack.
"""

import pytest

from tests.validation_coverage import LoadRecorder, unloaded_models


@pytest.fixture(scope="session", autouse=True)
def _model_loads():
    """Record the models each validation module loads, for the whole session.

    Session-scoped, so it is in place before any module fixture loads a model;
    the loaders are restored when the session ends.
    """
    recorder = LoadRecorder().install()
    yield recorder
    recorder.uninstall()


@pytest.fixture(autouse=True)
def _validated_models_were_loaded(request, _model_loads):
    """Fail a ``validates``-marked test that never loaded a model it names."""
    yield
    mark = request.node.get_closest_marker("validates")
    if mark is None:
        return
    missing = unloaded_models(
        mark.args, request.node.funcargs.values(), _model_loads.loaded_by(request.node.path)
    )
    if missing:
        pytest.fail(
            f"{request.node.nodeid} declares it validates {missing}, but never loaded "
            f"them: take the model as a fixture or load it with aquakin.load_model."
        )
