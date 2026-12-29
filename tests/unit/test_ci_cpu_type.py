"""The CI caches of compiled programs are kept apart by processor type."""

import importlib.util
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
CPUINFO = """processor\t: 0
vendor_id\t: AuthenticAMD
cpu family\t: 25
model\t\t: 1
model name\t: AMD EPYC 7763 64-Core Processor
cpu MHz\t\t: 2445.426
flags\t\t: fpu avx avx2
"""


@pytest.fixture(scope="module")
def cpu_type():
    spec = importlib.util.spec_from_file_location("cpu_type", ROOT / "scripts" / "cpu_type.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.cpu_type


def test_the_name_is_readable_and_fit_for_a_cache_key(cpu_type):
    assert re.fullmatch(r"AMD-EPYC-7763-64-Core-Processor-[0-9a-f]{12}", cpu_type(CPUINFO))


@pytest.mark.parametrize(
    ("old", "new"),
    [("AuthenticAMD", "GenuineIntel"), (": 25", ": 26"), ("model\t\t: 1", "model\t\t: 17"), ("avx2", "avx2 avx512f")],
    ids=["vendor", "family", "model", "instructions"],
)
def test_what_tells_processors_apart_changes_the_name(cpu_type, old, new):
    assert CPUINFO.count(old) == 1
    assert cpu_type(CPUINFO.replace(old, new)) != cpu_type(CPUINFO)


def test_the_clock_the_flags_order_and_the_other_cores_do_not(cpu_type):
    same = CPUINFO.replace("2445.426", "3243.1").replace("fpu avx avx2", "avx2 fpu avx")
    assert cpu_type(same + "\n" + CPUINFO.replace("avx2", "avx512f")) == cpu_type(CPUINFO)


def test_a_file_without_the_instructions_is_refused(cpu_type):
    with pytest.raises(KeyError, match="flags"):
        cpu_type(CPUINFO[: CPUINFO.index("flags")])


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
