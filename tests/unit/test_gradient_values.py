"""A gradient test checks the gradient's value, as tests.md asks.

``.claude/rules/tests.md`` (*Gradients*): every AD test "checks the value" --
against a closed form, a central finite difference, or a second AD route.
"Finite and the right sign" passes for a gradient that is finite and wrong.

This module turns that into a ratchet over ``tests/``, as
``test_raises_match.py`` does for message-less ``pytest.raises``:

- a test function that takes a derivative (it calls ``grad``,
  ``value_and_grad``, ``jacfwd``, ``jacrev``, ``jacobian`` or ``hessian``,
  directly or through a function of its own module) counts against its file
  when none of its assertions checks a value;
- a file's count may not exceed its entry in ``RECORDED`` (0 when unlisted), and
  an entry must be lowered when the file improves, so the debt only shrinks.

An assertion checks a value when it uses a comparison helper (``pytest.approx``,
``np.testing.assert_allclose``, ``allclose``, ``isclose``, ``array_equal``,
...), compares with ``==`` (other than a shape, a dtype, a length or a
``None`` / ``True`` / ``False``), or compares two quantities through their
difference or ratio (``abs(g - fd) < tol``). Everything else is a weak check:
``isfinite``, ``isnan``, ``is not None``, ``isinstance``, a shape, a sign or a
bound against a constant (``g < 0``, ``abs(g) > 1e-8``, ``g != 0``).

The scan follows a test's calls into functions defined in the same module (two
levels deep), so a shared ``_check_against_fd`` helper counts; a derivative taken
in a fixture is not seen. It is a heuristic for a ratchet, not a proof: a test it
misreads can be rewritten to state its check plainly, which also helps a reader.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).parents[2]

DERIVATIVES = {"grad", "value_and_grad", "jacfwd", "jacrev", "jacobian", "hessian"}
VALUE_CALLS = {
    "approx",
    "allclose",
    "isclose",
    "assert_allclose",
    "assert_array_almost_equal",
    "assert_almost_equal",
    "assert_array_equal",
    "assert_equal",
    "assert_array_less",
    "array_equal",
    "assert_tree_allclose",
}
# Attributes and calls whose ``==`` checks a structure, not a value.
STRUCTURE = {"shape", "dtype", "ndim", "size", "len", "type", "isinstance"}
# A name with one of these in it, bounded from above, is a measured discrepancy
# (``rel < 1e-6``, ``max_error(...) < tol``).
DISCREPANCY = ("err", "rel", "diff", "dev", "residual", "mismatch", "missing", "miss")
DEPTH = 2

# Pre-existing debt: test file -> number of gradient tests with no value check.
# Lower an entry when you fix some; delete it at 0. Never raise one.
RECORDED = {
    # The asmn_n2o model is not shipped, so this file skips and its gradient
    # test cannot be given a value check that has been seen to run.
    "tests/integration/test_bsm1_asmn_n2o.py": 1,
}

# Tests that take a derivative for something other than checking it: node id ->
# why their assertions are the right ones. Every entry needs a reason.
EXEMPT = {
    "tests/integration/test_plant_assembly.py::test_plant_solve_gradient_leaks_no_tracer": (
        "the property is that differentiating leaves no tracer on the plant; "
        "the gradient's value is checked by the plant AD tests"
    ),
    "tests/integration/test_precipitation_equilibrium.py::test_bounded_jacobian_is_tame": (
        "the property is the Jacobian's magnitude: the bounded rate law keeps "
        "it near k, where the power law gives ~1e13"
    ),
    "tests/integration/test_staggered_sensitivity.py::test_dtmax_caps_the_step": (
        "the Jacobian is the solver's input; the test counts the steps dtmax forces"
    ),
}


def _name(node):
    """The last name of a called function: ``grad`` for ``jax.grad``."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _calls(node):
    return [n for n in ast.walk(node) if isinstance(n, ast.Call)]


def _is_constant(node):
    if isinstance(node, ast.UnaryOp):
        return _is_constant(node.operand)
    return isinstance(node, ast.Constant)


def _is_structure(node):
    return any(
        _name(n) in STRUCTURE for n in ast.walk(node) if isinstance(n, (ast.Attribute, ast.Name))
    )


def _is_difference(node):
    """Whether ``node`` holds a difference or ratio of two non-constant terms."""
    return any(
        isinstance(n, ast.BinOp)
        and isinstance(n.op, (ast.Sub, ast.Div))
        and not _is_constant(n.left)
        and not _is_constant(n.right)
        for n in ast.walk(node)
    )


def _is_discrepancy(node, differences):
    """Whether ``node`` names a measured discrepancy: a name assigned from a
    difference in the same test, or a name or call that says so."""
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and n.id in differences:
            return True
        name = _name(n) if isinstance(n, (ast.Name, ast.Attribute)) else None
        if name and any(word in name.lower() for word in DISCREPANCY):
            return True
    return False


def _compare_checks_value(cmp, differences=frozenset()):
    sides = [cmp.left, *cmp.comparators]
    if any(_is_difference(s) for s in sides):
        return True
    if all(isinstance(op, (ast.Lt, ast.LtE)) for op in cmp.ops) and _is_discrepancy(
        cmp.left, differences
    ):
        return True
    for op, right in zip(cmp.ops, cmp.comparators, strict=True):
        if not isinstance(op, ast.Eq):
            continue
        if isinstance(right, ast.Constant) and any(right.value is v for v in (None, True, False)):
            continue
        if _is_structure(cmp.left) or _is_structure(right):
            continue
        return True
    return False


def _is_mask(node, masks):
    """Whether ``node`` is, or holds, a boolean mask: a comparison, or a name
    the test assigned from one (``active = J != 0``)."""
    return any(
        isinstance(n, ast.Compare) or (isinstance(n, ast.Name) and n.id in masks)
        for n in ast.walk(node)
    )


def _is_mask_check(node, masks):
    """Whether ``node`` checks a mask against another, or indexes by one: the
    nonzeros of a Jacobian checked against an expected sparsity pattern
    (``not (active & ~pattern).any()``, ``np.all(pattern[active])``)."""
    for n in ast.walk(node):
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.BitAnd, ast.BitOr)):
            if _is_mask(n.left, masks) or _is_mask(n.right, masks):
                return True
        if isinstance(n, ast.Subscript) and _is_mask(n.slice, masks):
            return True
    return False


def checks_value(node, differences=frozenset(), masks=frozenset(), checked=frozenset()):
    """
    Whether an assertion checks a value.

    Parameters
    ----------
    node : ast.AST
        The ``assert`` statement's test.
    differences : set of str
        Names the test assigns from a difference or ratio.
    masks : set of str
        Names the test assigns from a comparison.
    checked : set of str
        Names the test assigns from a pattern check (``missed =
        np.argwhere(active & ~pattern)``).

    Returns
    -------
    bool
    """
    if any(_name(c.func) in VALUE_CALLS for c in _calls(node)) or _is_mask_check(node, masks):
        return True
    if any(isinstance(n, ast.Name) and n.id in checked for n in ast.walk(node)):
        return True
    return any(
        _compare_checks_value(n, differences) for n in ast.walk(node) if isinstance(n, ast.Compare)
    )


def _local_functions(tree):
    return {
        n.name: n
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("test")
    }


def _reach(fn, local, depth=DEPTH):
    """``fn`` and the functions of its own module it calls, ``depth`` levels deep."""
    seen, frontier = [fn], [fn]
    for _ in range(depth):
        nxt = []
        for f in frontier:
            for c in _calls(f):
                g = local.get(_name(c.func)) if isinstance(c.func, ast.Name) else None
                if g is not None and all(g is not s for s in seen):
                    seen.append(g)
                    nxt.append(g)
        frontier = nxt
    return seen


def _differentiates(fns):
    return any(_name(c.func) in DERIVATIVES for f in fns for c in _calls(f))


def _assigned(fns, predicate):
    """The names the functions assign from a value ``predicate`` accepts."""
    return {
        t.id
        for f in fns
        for n in ast.walk(f)
        if isinstance(n, ast.Assign) and predicate(n.value)
        for t in n.targets
        if isinstance(t, ast.Name)
    }


def _checks(fns):
    """Whether the functions check a value, or test an error or a warning."""
    differences = _assigned(fns, _is_difference)
    masks = _assigned(fns, lambda v: _is_mask(v, set()))
    checked = _assigned(fns, lambda v: _is_mask_check(v, masks))
    for f in fns:
        for n in ast.walk(f):
            if isinstance(n, ast.Assert) and checks_value(n.test, differences, masks, checked):
                return True
            if isinstance(n, ast.Call) and _name(n.func) in VALUE_CALLS | {"raises", "warns"}:
                return True
    return False


def finiteness_only(source):
    """
    The names of the tests in ``source`` that differentiate but check no value.

    Parameters
    ----------
    source : str
        A test module's source.

    Returns
    -------
    list of str
    """
    tree = ast.parse(source)
    local = _local_functions(tree)
    found = []
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.name.startswith("test"):
            reached = _reach(fn, local)
            if _differentiates(reached) and not _checks(reached):
                found.append(fn.name)
    return found


def weak_counts(root=ROOT, exempt=None):
    """Test file (repository-relative) -> number of finiteness-only gradient
    tests, nonzero only, leaving out the ``exempt`` node ids."""
    exempt = EXEMPT if exempt is None else exempt
    counts = {}
    for file in sorted((root / "tests").rglob("*.py")):
        path = file.relative_to(root).as_posix()
        n = sum(f"{path}::{name}" not in exempt for name in finiteness_only(file.read_text()))
        if n:
            counts[path] = n
    return counts


def ratchet_problems(counts, recorded):
    """Messages for files over their recorded count, or with a stale entry."""
    problems = []
    for path in sorted(set(counts) | set(recorded)):
        now, allowed = counts.get(path, 0), recorded.get(path, 0)
        if now > allowed:
            problems.append(
                f"{path} has {now} gradient tests that check no value, {now - allowed} "
                f"more than its recorded {allowed}. Compare the gradient with a closed "
                "form, a central finite difference (tests/finite_difference.py) or a "
                "second AD route (.claude/rules/tests.md, Gradients)."
            )
        elif now < allowed:
            fix = f"set its RECORDED entry to {now}" if now else "delete its RECORDED entry"
            problems.append(
                f"{path} now has {now}, below its recorded {allowed}: {fix} in "
                f"{Path(__file__).name} so the debt cannot grow back."
            )
    return problems


# --- the check on this repository -------------------------------------------


def test_gradient_tests_check_a_value():
    problems = ratchet_problems(weak_counts(), RECORDED)
    assert not problems, "\n".join(problems)


def test_exempt_entries_name_tests_the_scan_flags():
    """An EXEMPT entry names a test that exists and that the scan still flags,
    so an exemption goes when its test is renamed, removed or fixed."""
    stale = []
    for node, reason in EXEMPT.items():
        path, name = node.split("::")
        file = ROOT / path
        if not reason or not file.is_file() or name not in finiteness_only(file.read_text()):
            stale.append(node)
    assert not stale, f"delete these EXEMPT entries: {stale}"


# --- the check itself ---------------------------------------------------------

SAMPLE = """
import jax, jax.numpy as jnp, numpy as np, pytest

def test_finite_only(p):
    g = jax.grad(loss)(p)
    assert jnp.all(jnp.isfinite(g))
    assert g[0] < 0.0 and abs(g[1]) > 1e-8 and g[2] != 0 and g is not None
    assert g.shape == (3,)

def test_approx(p):
    g = jax.grad(loss)(p)
    assert g[0] == pytest.approx(fd, rel=1e-6)

def test_exact(p):
    assert float(jax.grad(loss)(p)) == 0.0

def test_one_is_a_value(p):
    assert float(jax.grad(loss)(p)) == 1.0

def test_relative_error(p):
    g = jax.grad(loss)(p)
    rel = abs(g - fd) / abs(fd)
    assert rel < 1e-6

def test_named_error(p):
    J = jax.jacfwd(f)(p)
    assert colored_max_error(J) < 1e-8

def test_pattern(p):
    J = np.asarray(jax.jacfwd(f)(p))
    active = J != 0
    missed = np.argwhere(active & ~pattern)
    assert not missed.size

def test_error(p):
    with pytest.raises(ValueError, match="x"):
        jax.grad(loss)(p)

def _check(g):
    np.testing.assert_allclose(g, fd, rtol=1e-6)

def test_through_a_helper(p):
    _check(jax.grad(loss)(p))

def _grad(p):
    return jax.value_and_grad(loss)(p)

def test_helper_differentiates(p):
    assert jnp.isfinite(_grad(p)[1]).all()

def test_no_derivative(p):
    assert jnp.isfinite(loss(p))
"""


def test_finiteness_only_finds_the_tests_that_check_no_value():
    assert finiteness_only(SAMPLE) == ["test_finite_only", "test_helper_differentiates"]


def test_ratchet_problems():
    counts = {"t/a.py": 3, "t/b.py": 1, "t/new.py": 1}
    recorded = {"t/a.py": 3, "t/b.py": 2, "t/gone.py": 4}
    problems = ratchet_problems(counts, recorded)
    assert problems[0].startswith("t/b.py now has 1, below its recorded 2: set its")
    assert problems[1].startswith("t/gone.py now has 0, below its recorded 4: delete")
    assert problems[2].startswith("t/new.py has 1 gradient tests that check no value")
    assert len(problems) == 3
