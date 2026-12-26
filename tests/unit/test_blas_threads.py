"""``import aquakin`` limits SciPy's OpenBLAS to one thread, unless the user chose a count.

The thread count is process-wide state, so each scenario imports aquakin in a
fresh subprocess, which first raises every library to three threads: the result
then does not depend on the machine's core count.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import scipy
import threadpoolctl

import aquakin
from aquakin.utils.blas_threads import (
    THREAD_VARIABLES,
    limit_scipy_openblas,
    scipy_openblas_paths,
    user_set_threads,
)

_ROOT = str(Path(aquakin.__file__).resolve().parents[1])
_SITE = Path(scipy.__file__).resolve().parents[1]

_SCRIPT = """
import json, sys
sys.meta_path = [m for m in sys.meta_path
                 if "editable" not in getattr(type(m), "__module__", "").lower()]
sys.path.insert(0, {root!r})
import numpy, scipy.linalg, threadpoolctl
threadpoolctl.threadpool_limits(3)
def counts():
    return {{lib["filepath"]: lib["num_threads"] for lib in threadpoolctl.threadpool_info()}}
{before}
import aquakin
{restore}
out = [counts()]
{after}
out.append(counts())
print(json.dumps(out))
"""


def _counts(before="", restore="", after="", **env):
    """The thread count of each library after ``import aquakin`` (and ``restore``), and after ``after``."""
    clean = {k: v for k, v in os.environ.items() if k not in THREAD_VARIABLES}
    proc = subprocess.run(
        [sys.executable, "-c", _SCRIPT.format(root=_ROOT, before=before, restore=restore, after=after)],
        capture_output=True, text=True, env={**clean, **env}, timeout=180)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.splitlines()[-1])


def _chosen(paths):
    """The loaded OpenBLAS libraries SciPy runs on."""
    loaded = [(lib["internal_api"], lib["filepath"]) for lib in threadpoolctl.threadpool_info()]
    return [path for path in scipy_openblas_paths(loaded, _SITE) if path in paths]


def _limited(counts, to=1):
    """What ``counts`` should be with SciPy's OpenBLAS at ``to`` and every other library at three."""
    return {path: to if path in _chosen(counts) else 3 for path in counts}


def test_import_limits_scipys_copy_and_leaves_numpys():
    """SciPy and NumPy are already loaded, so an environment variable set at import would be too late."""
    counts, _ = _counts()
    assert counts == _limited(counts)


@pytest.mark.parametrize("name", THREAD_VARIABLES)
def test_a_count_the_user_set_is_left_alone(name):
    counts, _ = _counts(**{name: "2"})
    assert set(counts.values()) <= {3}


def test_the_user_can_raise_the_count_after_the_import():
    counts, raised = _counts(after="threadpoolctl.threadpool_limits(2)")
    assert counts == _limited(counts)
    assert set(raised.values()) <= {2}


def test_import_works_when_no_library_is_found():
    """What a SciPy on Accelerate looks like: threadpoolctl finds nothing."""
    counts, _ = _counts(before="threadpoolctl.ThreadpoolController._load_libraries = lambda self: None")
    assert counts == {}


def test_import_works_when_the_libraries_cannot_be_listed():
    counts, _ = _counts(
        before="_load = threadpoolctl.ThreadpoolController._load_libraries\n"
               "def _refuse(self): raise OSError('EnumProcessModulesEx failed')\n"
               "threadpoolctl.ThreadpoolController._load_libraries = _refuse",
        restore="threadpoolctl.ThreadpoolController._load_libraries = _load")
    assert set(counts.values()) <= {3}


@pytest.mark.parametrize("value, chosen", [
    ("1", True), (" 04", True), ("4,2", True), ("", False), ("0", False), ("-1", False), ("two", False),
])
def test_a_value_counts_only_when_openblas_would_use_it(value, chosen):
    assert user_set_threads({"OMP_NUM_THREADS": value}) is chosen


def test_only_the_library_scipy_runs_on_is_chosen():
    """By install layout: a wheel's own copy, or the environment's shared one."""
    site = Path("/env/lib/python3.13/site-packages")
    wheel = [("openblas", str(site / "scipy.libs/libscipy_openblas-1.so")),
             ("openblas", str(site / "numpy.libs/libscipy_openblas64_-2.so"))]
    mac = [("openblas", str(site / "scipy/.dylibs/libscipy_openblas.dylib")),
           ("openblas", str(site / "numpy/.dylibs/libscipy_openblas64_.dylib"))]
    shared = [("openblas", "/env/lib/libopenblasp-r0.3.30.so"), ("openmp", "/env/lib/libgomp.so.1"),
              ("openblas", str(site / "other.libs/libopenblas-3.so"))]
    mkl = [("mkl", "/env/lib/libmkl_rt.so.2")]
    assert scipy_openblas_paths(wheel, site) == [wheel[0][1]]
    assert scipy_openblas_paths(mac, site) == [mac[0][1]]
    assert scipy_openblas_paths(shared, site) == [shared[0][1]]
    assert scipy_openblas_paths(mkl, site) == []


def test_the_installed_scipys_library_is_found():
    """The path rule against the libraries loaded here, not made-up paths: with
    an OpenBLAS loaded, exactly one is SciPy's. The tests above and below
    compare with this choice, so an empty one must not pass unnoticed."""
    loaded = {lib["filepath"]: lib["internal_api"] for lib in threadpoolctl.threadpool_info()}
    assert len(_chosen(loaded)) == ("openblas" in loaded.values())


@pytest.fixture
def counts_now(monkeypatch):
    """Each library's thread count now, starting from three and with no count chosen by the user."""
    for name in THREAD_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    with threadpoolctl.threadpool_limits(3):
        yield lambda: {lib["filepath"]: lib["num_threads"] for lib in threadpoolctl.threadpool_info()}


def test_the_limit_applies_when_called_directly(counts_now):
    limit_scipy_openblas()
    assert counts_now() == _limited(counts_now())


def test_a_direct_call_leaves_the_users_count(counts_now, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    limit_scipy_openblas()
    assert set(counts_now().values()) <= {3}


def test_a_direct_call_leaves_libraries_it_cannot_list(counts_now, monkeypatch):
    def refuse(self):
        raise OSError("EnumProcessModulesEx failed")

    with monkeypatch.context() as patch:
        patch.setattr(threadpoolctl.ThreadpoolController, "_load_libraries", refuse)
        limit_scipy_openblas()
    assert set(counts_now().values()) <= {3}
