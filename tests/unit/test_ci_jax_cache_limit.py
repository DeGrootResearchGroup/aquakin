"""The integration job's step that drops a restored JAX cache once it is too large."""

import os
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).parents[2] / ".github" / "workflows" / "ci.yml"
STEP = "Start the cache afresh when it has grown too large"


@pytest.fixture(scope="module")
def steps():
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return workflow["jobs"]["integration"]["steps"]


def _named(steps, name):
    (index,) = [i for i, step in enumerate(steps) if step.get("name") == name]
    return index


@pytest.mark.parametrize(
    ("size_mb", "kept"), [(None, True), (1, True), (4, False)], ids=["none", "small", "large"]
)
def test_only_a_cache_over_the_limit_is_dropped(steps, tmp_path, size_mb, kept):
    cache = tmp_path / "jax-cache"
    if size_mb is not None:
        cache.mkdir()
        (cache / "entry").write_bytes(os.urandom(size_mb * 1024 * 1024))
    step = steps[_named(steps, STEP)]

    subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", step["run"]],
        env={**os.environ, "RUNNER_TEMP": str(tmp_path), "LIMIT_MB": "2"},
        check=True,
    )

    assert cache.exists() is kept
    if size_mb is not None and kept:
        assert (cache / "entry").exists()


def test_the_step_runs_between_the_restore_and_the_tests_and_only_where_a_cache_is_saved(steps):
    restore, limit, tests, save = (
        _named(steps, name)
        for name in (
            "Restore the JAX compilation cache",
            STEP,
            "Run integration tests shard",
            "Save the JAX compilation cache",
        )
    )

    assert restore < limit < tests < save
    on_main = "github.event_name == 'push' && github.ref == 'refs/heads/main'"
    assert on_main in steps[limit]["if"]
    assert on_main in steps[save]["if"]
