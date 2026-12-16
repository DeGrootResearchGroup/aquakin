"""Every list of the shipped models is the loader's: ``shipped_model_names``
decides which files are models, for the flowsheet spec and the catalogue alike."""

from __future__ import annotations

import pytest

import aquakin.schema.loader as loader
from aquakin.plant.catalog import shipped_models
from aquakin.plant.spec import _shipped_names


@pytest.fixture
def models_folder(tmp_path, monkeypatch):
    """A stand-in for ``aquakin.models``: two models, one named with a leading
    underscore, and a file that is not YAML."""
    (tmp_path / "plain.yaml").write_text(
        "model:\n  name: plain\n  description: |\n    A plain\n    model.\n", encoding="utf-8"
    )
    (tmp_path / "_base.yaml").write_text("model:\n  name: base\n", encoding="utf-8")
    (tmp_path / "__init__.py").write_text("", encoding="utf-8")

    def files(package):
        assert package == "aquakin.models"
        return tmp_path

    monkeypatch.setattr(loader, "files", files)
    return tmp_path


def test_the_spec_and_the_catalogue_list_the_loader_s_models(models_folder):
    """The spec's names and the catalogue's entries are exactly the loader's,
    the model named with an underscore included (``load_model`` loads it)."""
    assert loader.shipped_model_names() == ["_base", "plain"]
    assert _shipped_names() == {"_base", "plain"}
    assert shipped_models() == [
        {"name": "_base", "description": ""},
        {"name": "plain", "description": "A plain model."},
    ]


def test_shipped_model_text_is_the_file_as_written(models_folder):
    assert loader.shipped_model_text("plain") == (models_folder / "plain.yaml").read_text(
        encoding="utf-8"
    )
    with pytest.raises(FileNotFoundError, match=r"nowhere\.yaml"):
        loader.shipped_model_text("nowhere")
