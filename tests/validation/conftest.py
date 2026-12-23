"""A validation test really loads the models its ``validates`` mark names.

``tests/validation_coverage.py`` explains the declaration. A static check
cannot see a model loaded indirectly (``bsm2_asm1_model()``, a builder, a
fixture chain), so here, where the validation tests run, each marked test is
checked: every model it names must be among its fixture values or have been
returned by ``load_model`` / ``load_model_from_file`` with its module on the
call stack.

The check runs when the module finishes, over all the instances of a marked
test together: a test parametrized over several models (the N2O batch, one
model per instance) loads each in a different instance.
"""

import pytest

from tests.validation_coverage import LoadRecorder, models_in, unloaded_models


@pytest.fixture(scope="session", autouse=True)
def _model_loads():
    """Record the models each validation module loads, for the whole session.

    Session-scoped, so it is in place before any module fixture loads a model;
    the loaders are restored when the session ends.
    """
    recorder = LoadRecorder().install()
    yield recorder
    recorder.uninstall()


@pytest.fixture(scope="module", autouse=True)
def _declared_models(request, _model_loads):
    """Fail when a module ends with a marked test that never loaded a model it names.

    Yields the module's ``test name -> (declared models, model names among its
    fixture values)``, which ``_validated_models_were_loaded`` fills in after each
    test (names, not the values, so no solve outlives its test).
    """
    seen = {}
    yield seen
    loaded = _model_loads.loaded_by(request.path)
    missing = {
        name: unloaded_models(declared, used | loaded)
        for name, (declared, used) in seen.items()
    }
    missing = {name: models for name, models in missing.items() if models}
    if missing:
        pytest.fail(
            f"{request.path.name}: these tests declare they validate models they never "
            f"loaded: {missing}. Take the model as a fixture or load it with "
            f"aquakin.load_model."
        )


@pytest.fixture(autouse=True)
def _validated_models_were_loaded(request, _declared_models):
    """Collect the models among a ``validates``-marked test's fixture values."""
    yield
    mark = request.node.get_closest_marker("validates")
    if mark is None:
        return
    name = request.node.originalname
    _, used = _declared_models.setdefault(name, (tuple(mark.args), set()))
    used |= models_in(request.node.funcargs.values())
