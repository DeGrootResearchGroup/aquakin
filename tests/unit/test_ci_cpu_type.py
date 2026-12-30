"""The CI caches of compiled programs are kept apart by processor type."""

import importlib.util
from pathlib import Path

import jax
import numpy as np
import pytest
import yaml
from jax._src import cache_key

ROOT = Path(__file__).parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("cpu_type", ROOT / "scripts" / "cpu_type.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_name_is_readable_and_fit_for_a_cache_key(script):
    cpuinfo = "processor\t: 0\nmodel\t\t: 1\nmodel name\t: AMD EPYC 7763 64-Core Processor\nflags\t\t: fpu\n"
    assert script.cpu_type(cpuinfo, 0xAB) == "AMD-EPYC-7763-64-Core-Processor-00000000000000ab"
    assert script.cpu_type("processor\t: 0\n", 0xAB) == "unnamed-00000000000000ab"


def test_the_fingerprint_is_what_jax_puts_in_its_cache_key(script):
    class Recorder:
        def __init__(self):
            self.seen = []

        def update(self, data):
            self.seen.append(data)

    recorder = Recorder()
    cache_key._hash_accelerator_config(recorder, np.array(jax.devices()))

    assert recorder.seen == [script.fingerprint().to_bytes(8, byteorder="big")]


def _cache_steps():
    """``(job, steps, index)`` of each step that restores or saves a JAX cache."""
    for name, job in yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"].items():
        for i, step in enumerate(job.get("steps", ())):
            if "jax-cache" in str(step.get("with", {}).get("path", "")):
                yield pytest.param(job["steps"], i, id=f"{name}-{'save' if 'save' in step['uses'] else 'restore'}")


CACHE_STEPS = list(_cache_steps())


def test_the_cache_steps_are_found():
    assert {p.id for p in CACHE_STEPS} == {
        f"{job}-{kind}" for job in ("unit", "integration", "ui", "docs-examples") for kind in ("restore", "save")
    }


@pytest.mark.parametrize(("steps", "index"), CACHE_STEPS)
def test_each_cache_is_restored_and_saved_for_the_processor_type(steps, index):
    named = [i for i, step in enumerate(steps) if step.get("id") == "cpu"]
    assert len(named) == 1
    assert named[0] < index
    assert "scripts/cpu_type.py" in steps[named[0]]["run"]
    keys = [v for k, v in steps[index]["with"].items() if k in ("key", "restore-keys")]
    assert keys
    assert all("-${{ steps.cpu.outputs.type }}-" in key for key in keys)
