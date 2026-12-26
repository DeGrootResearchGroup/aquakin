"""The Markdown prose uses -ize / -yze, as CLAUDE.md's Spelling Convention asks.

The convention is Canadian English with **-ize** and **-yze** endings
(*optimize*, *analyze*). It used to be prose only, and -ise spellings kept
arriving in PR text, docs and changelog entries. This module checks the
Markdown a reader sees: ``README.md``, ``CLAUDE.md``, ``docs/*.md``, the
``changelog.d/`` fragments, and the rules and notes under ``.claude/``.
``CHANGELOG.md`` is left alone: towncrier writes it from released entries.

Rather than a hand-written list (which would flag the correct *precise*,
*noise* or *otherwise*), the words checked are the ones the repository already
spells with -iz / -yz: every word of the form ``<stem>iz<suffix>`` or
``<stem>yz<suffix>`` in these files and in the package's source. Its -is / -ys
spelling is then an error. A word the repository has never written with a z is
not checked; ``KNOWN_STEMS`` seeds the ones CLAUDE.md names. Stems of three
letters or fewer are skipped, since short identifiers (``fsize``) make them
ambiguous.

Code is not prose: inline code spans and fenced blocks are skipped, so an
identifier or a quoted command keeps its spelling. ``analyses`` is never
flagged, being the plural of *analysis*. Quoted text keeps its spelling too,
but only the published titles listed in ``QUOTED_TITLES`` are skipped, each
matched exactly (a line break may fall between its words), and each must still
appear in the checked files.

A second check covers what the first does not: the prose of the Python files
(comments, docstrings and messages: every string with a space in it, so a bare
identifier such as ``"color"`` is not prose), and the American spellings of the
Canadian *-our* / *-re* / doubled-consonant words in ``US_SPELLINGS``
(*color*, *behavior*, *center*, *modeling*, ...) in both. Its existing
occurrences are recorded per file in ``RECORDED``, a ratchet like
``test_raises_match.py``: the count may only shrink. *meter* is not listed,
since a flow meter is spelled so in Canadian English too.
"""

import ast
import io
import re
import tokenize
from pathlib import Path

from tests.ratchet import ratchet_problems

ROOT = Path(__file__).parents[2]

# Stems CLAUDE.md names, so they are checked even before the repository
# happens to spell them with a z.
KNOWN_STEMS = {"optimi", "summari", "recogni", "analy", "normali", "parameteri"}

IZE = re.compile(r"\b([A-Za-z]{3,}i)z(?:e|es|ed|ing|ation|ations|er|ers|able)\b")
YZE = re.compile(r"\b([A-Za-z]{3,}y)z(?:e|ed|ing|er|ers)\b")
ISE = re.compile(
    r"\b(([A-Za-z]{3,}i)s(?:e|es|ed|ing|ation|ations|er|ers|able)"
    r"|([A-Za-z]{3,}y)s(?:e|ed|ing|er|ers))\b"
)
# Published titles cited with their own spelling, skipped exactly as written.
QUOTED_TITLES = (
    "Critical review of activated sludge modeling: state of process knowledge, "
    "modeling concepts, and limitations",
    "Modeling COD, N and P removal in a full-scale WWTP Haarlem Waarderpolder",
    "Incorporation of the complete ammonia oxidation (comammox) process for "
    "modeling nitrification in suspended growth wastewater treatment systems",
    "A generalised chemical precipitation modelling approach in wastewater "
    "treatment applied to calcite",
    "Generalised Physicochemical Model (PCM) for Wastewater Processes",
)
TITLE = re.compile("|".join(r"\s+".join(map(re.escape, t.split())) for t in QUOTED_TITLES))
FENCE = re.compile(r"^[ \t]*(```|~~~).*?^[ \t]*\1[ \t]*$", re.DOTALL | re.MULTILINE)
CODE_SPAN = re.compile(r"`[^`\n]*`")


def prose_files(root):
    """The Markdown files whose prose is checked, in a stable order."""
    files = [root / "README.md", root / "CLAUDE.md"]
    for folder in ("docs", "changelog.d", ".claude/rules", ".claude/notes"):
        files += sorted((root / folder).glob("*.md"))
    return [f for f in files if f.is_file()]


def prose(text):
    """``text`` with fenced blocks, inline code spans and quoted titles blanked out.

    Line structure is kept (a fenced block becomes as many empty lines), so a
    match can still be reported by line number.
    """
    text = FENCE.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    text = TITLE.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    return CODE_SPAN.sub("", text)


def ize_stems(texts):
    """The lower-case stems spelled with -iz / -yz anywhere in ``texts``."""
    stems = set(KNOWN_STEMS)
    for text in texts:
        stems |= {m.lower() for m in IZE.findall(text)}
        stems |= {m.lower() for m in YZE.findall(text)}
    return stems


def spelling_problems(files, stems):
    """
    Every -ise / -yse spelling of a stem in ``stems``, with where it is.

    Returns
    -------
    list of str
        ``"<path>:<line>: <word>"`` for each occurrence.
    """
    problems = []
    for file in files:
        for lineno, line in enumerate(prose(file.read_text()).splitlines(), 1):
            for match in ISE.finditer(line):
                stem = (match.group(2) or match.group(3)).lower()
                if stem in stems:
                    problems.append(f"{file.relative_to(ROOT)}:{lineno}: {match.group(1)}")
    return problems


def repository_stems():
    """The -iz / -yz stems of the checked prose and the package source."""
    texts = [f.read_text() for f in prose_files(ROOT)]
    texts += [f.read_text() for f in sorted((ROOT / "aquakin").rglob("*.py"))]
    return ize_stems(texts)


# The American spelling -> the Canadian one, for the words the -ise check
# cannot see. Matched as whole words, case-insensitively.
US_SPELLINGS = {
    "color": "colour",
    "colors": "colours",
    "colored": "coloured",
    "coloring": "colouring",
    "behavior": "behaviour",
    "behaviors": "behaviours",
    "behavioral": "behavioural",
    "center": "centre",
    "centers": "centres",
    "centered": "centred",
    "liter": "litre",
    "liters": "litres",
    "modeling": "modelling",
    "modeled": "modelled",
    "modeler": "modeller",
    "labeled": "labelled",
    "labeling": "labelling",
    "canceled": "cancelled",
    "traveled": "travelled",
    "favor": "favour",
    "favorable": "favourable",
    "neighbor": "neighbour",
    "neighbors": "neighbours",
    "neighboring": "neighbouring",
    "gray": "grey",
    "fiber": "fibre",
    "catalog": "catalogue",
    "catalogs": "catalogues",
}
US_WORD = re.compile(r"\b(" + "|".join(US_SPELLINGS) + r")\b", re.IGNORECASE)
# Not prose in a Python string or comment: a code span, a URL, a file name.
NOT_PROSE = re.compile(r"``[^`]*``|`[^`]*`|https?://\S+|[\w./-]+\.(?:py|md|ya?ml|json|toml|csv)\b")

# Pre-existing debt: file -> number of -ise spellings in Python prose plus US
# spellings anywhere. Lower an entry when you fix some; delete it at 0.
RECORDED = {
    ".claude/notes/plant-sensitivity-log.md": 5,
    ".claude/notes/plantwide-model-design.md": 2,
    ".claude/rules/integration-differentiation.md": 3,
    ".claude/rules/models.md": 1,
    ".claude/rules/plant-solve.md": 1,
    ".claude/rules/plant-spec.md": 1,
    "CLAUDE.md": 2,
    "aquakin/__main__.py": 1,
    "aquakin/core/introspect.py": 1,
    "aquakin/core/model.py": 4,
    "aquakin/core/ph_solver.py": 2,
    "aquakin/core/precipitation.py": 1,
    "aquakin/integrate/__init__.py": 1,
    "aquakin/integrate/_cache.py": 5,
    "aquakin/integrate/_config.py": 3,
    "aquakin/integrate/_simultaneous_corrector.py": 2,
    "aquakin/integrate/_solver.py": 5,
    "aquakin/integrate/_transforms.py": 1,
    "aquakin/integrate/biofilm.py": 1,
    "aquakin/integrate/calibrate.py": 6,
    "aquakin/integrate/calibration/config.py": 10,
    "aquakin/integrate/calibration/driver.py": 6,
    "aquakin/integrate/calibration/laplace.py": 4,
    "aquakin/integrate/calibration/multistart.py": 11,
    "aquakin/integrate/calibration/objective.py": 9,
    "aquakin/integrate/calibration/problem.py": 2,
    "aquakin/integrate/calibration/result.py": 7,
    "aquakin/integrate/cfd.py": 2,
    "aquakin/integrate/colored_jacobian.py": 40,
    "aquakin/integrate/design.py": 8,
    "aquakin/integrate/discrete_adjoint.py": 8,
    "aquakin/integrate/experiment_design.py": 29,
    "aquakin/integrate/forward_sensitivity.py": 6,
    "aquakin/integrate/forward_solve.py": 6,
    "aquakin/integrate/profile.py": 8,
    "aquakin/integrate/sensitivity.py": 1,
    "aquakin/integrate/steady.py": 2,
    "aquakin/plant/_constants.py": 1,
    "aquakin/plant/a2o.py": 2,
    "aquakin/plant/balance.py": 2,
    "aquakin/plant/bsm/bsm2.py": 5,
    "aquakin/plant/bsm/evaluation.py": 5,
    "aquakin/plant/calibrate.py": 1,
    "aquakin/plant/catalog.py": 1,
    "aquakin/plant/characterize.py": 1,
    "aquakin/plant/colored.py": 50,
    "aquakin/plant/cost.py": 6,
    "aquakin/plant/coupling.py": 2,
    "aquakin/plant/cstr.py": 1,
    "aquakin/plant/design.py": 3,
    "aquakin/plant/dynamic_solve.py": 20,
    "aquakin/plant/ghg.py": 1,
    "aquakin/plant/identifiability.py": 1,
    "aquakin/plant/ifas.py": 1,
    "aquakin/plant/influent.py": 1,
    "aquakin/plant/metrics.py": 1,
    "aquakin/plant/plant.py": 3,
    "aquakin/plant/recycle.py": 6,
    "aquakin/plant/sensitivity.py": 7,
    "aquakin/plant/solve_cache.py": 3,
    "aquakin/plant/steady_solve.py": 7,
    "aquakin/plant/translators.py": 2,
    "aquakin/plant/units.py": 1,
    "aquakin/schema/model_spec.py": 1,
    "aquakin/utils/latex.py": 1,
    "aquakin/utils/rtd.py": 4,
    "aquakin/utils/units.py": 1,
    "aquakin_ui/document.py": 2,
    "aquakin_ui/page.py": 4,
    "aquakin_ui/study_page.py": 2,
    "docs/ci.md": 1,
    "docs/plant_performance.md": 77,
    "examples/anammox_deammonification.py": 2,
    "examples/bsm1_dry_weather.py": 1,
    "examples/bsm1_target_srt.py": 1,
    "examples/bsm2_ghg_cost_report.py": 1,
    "examples/bsm2_reject_control.py": 2,
    "examples/bsm2_reject_storage.py": 2,
    "examples/event_handling.py": 1,
    "examples/lagrangian_demo.py": 1,
    "examples/ozone_demand_design.py": 1,
    "examples/plant_parameter_override.py": 1,
    "examples/plantwide/models/_make_plantwide_bio_p.py": 1,
    "examples/plantwide/models/_make_plantwide_nitrite.py": 2,
    "examples/scenario_monte_carlo.py": 1,
    "examples/sensitivity_demo.py": 2,
    "scripts/_bsm2_window.py": 2,
    "scripts/generate_bsm2_influent.py": 3,
    "scripts/probe_settler_accuracy.py": 1,
    "scripts/probe_step_rejections.py": 1,
    "scripts/profile_plant_sensitivity.py": 1,
    "scripts/verify_sumo_asm.py": 1,
    "tests/integration/test_aeration.py": 3,
    "tests/integration/test_asm2d_chemp.py": 1,
    "tests/integration/test_asm3_2step.py": 3,
    "tests/integration/test_asm3_2step_comammox.py": 3,
    "tests/integration/test_bsm1.py": 2,
    "tests/integration/test_bsm2_dynamic.py": 1,
    "tests/integration/test_bsm2_evaluation.py": 1,
    "tests/integration/test_calibrate.py": 16,
    "tests/integration/test_calibration_save.py": 1,
    "tests/integration/test_colored_jacobian.py": 48,
    "tests/integration/test_coupling_pattern.py": 1,
    "tests/integration/test_discrete_adjoint.py": 1,
    "tests/integration/test_discrimination.py": 1,
    "tests/integration/test_disinfection.py": 1,
    "tests/integration/test_dynamic_sensitivity.py": 1,
    "tests/integration/test_experiment_design.py": 5,
    "tests/integration/test_experiments.py": 1,
    "tests/integration/test_flow_affinity_check.py": 1,
    "tests/integration/test_forward_fast.py": 2,
    "tests/integration/test_free_ic_pools.py": 4,
    "tests/integration/test_identifiability.py": 2,
    "tests/integration/test_information_criteria.py": 1,
    "tests/integration/test_mass_balance.py": 1,
    "tests/integration/test_mbr.py": 1,
    "tests/integration/test_metrics_kernels.py": 1,
    "tests/integration/test_plant_assembly.py": 1,
    "tests/integration/test_plant_calibrate.py": 3,
    "tests/integration/test_plant_solver_option.py": 1,
    "tests/integration/test_plant_stable_adjoint.py": 33,
    "tests/integration/test_profile.py": 3,
    "tests/integration/test_steady_state.py": 5,
    "tests/integration/test_takacs.py": 4,
    "tests/integration/test_temperature_model.py": 3,
    "tests/integration/test_temperature_theta_param.py": 1,
    "tests/mem_watchdog.py": 1,
    "tests/ui/test_processes.py": 1,
    "tests/unit/test_calibrate_internals.py": 5,
    "tests/unit/test_composition_metadata.py": 1,
    "tests/unit/test_docs_structure.py": 1,
    "tests/unit/test_integrate_solver.py": 1,
    "tests/unit/test_ph_solver.py": 4,
    "tests/unit/test_rtd.py": 4,
    "tests/unit/test_settings_cache_key.py": 3,
    "tests/unit/test_units_check.py": 1,
    "tests/validation/test_bm1_biofilm_benchmark.py": 2,
}


def python_prose(source):
    """
    The prose of a Python file: its comments and its strings with a space.

    Returns
    -------
    list of tuple of (int, str)
        ``(line number, text)``, one entry per line of each comment or string.
    """
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and " " in node.value:
            found += [(node.lineno + i, line) for i, line in enumerate(node.value.splitlines())]
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    found += [(tok.start[0], tok.string) for tok in tokens if tok.type == tokenize.COMMENT]
    return sorted(found)


def python_files(root):
    """The Python files whose prose is checked; this module's samples are not."""
    files = []
    for folder in ("aquakin", "aquakin_ui", "scripts", "tests", "examples"):
        files += sorted((root / folder).rglob("*.py"))
    return [f for f in files if f.name != Path(__file__).name]


def canadian_problems(file, stems):
    """
    The words of ``file`` the ratchet counts.

    In a Python file, the -ise / -yse spellings of ``stems`` and the
    ``US_SPELLINGS`` in its prose; in a Markdown file, the ``US_SPELLINGS``
    outside code (its -ise spellings are the strict check's).

    Returns
    -------
    list of tuple of (int, str)
        ``(line number, word)`` in line order.
    """
    text = file.read_text()
    if file.suffix == ".py":
        lines = [(n, NOT_PROSE.sub(" ", line)) for n, line in python_prose(text)]
    else:
        lines = list(enumerate(prose(text).splitlines(), 1))
    found = []
    for lineno, line in lines:
        found += [(lineno, m.group(0)) for m in US_WORD.finditer(line)]
        if file.suffix != ".py":
            continue
        for match in ISE.finditer(line):
            if (match.group(2) or match.group(3)).lower() in stems:
                found.append((lineno, match.group(1)))
    return sorted(found)


def canadian_counts(files, stems):
    """File (repository-relative) -> number of words the ratchet counts, nonzero only."""
    counts = {}
    for file in files:
        n = len(canadian_problems(file, stems))
        if n:
            counts[file.relative_to(ROOT).as_posix()] = n
    return counts


def _too_many(path, now, allowed):
    words = sorted({w for _, w in canadian_problems(ROOT / path, repository_stems())})
    return (
        f"{path} has {now} American or -ise spellings ({', '.join(words)}), "
        f"{now - allowed} more than its recorded {allowed}. Write Canadian English "
        "(CLAUDE.md, 'Spelling Convention'): -ize / -yze, colour, behaviour, centre, "
        "modelling. Code spans and identifiers are not checked."
    )


def canadian_ratchet_problems(counts, recorded):
    """Messages for files over their recorded count, or with a stale entry."""
    return ratchet_problems(
        counts, recorded, table=f"RECORDED in {Path(__file__).name}", too_many=_too_many
    )


# --- the check on this repository --------------------------------------------


def test_prose_uses_ize_spellings():
    problems = spelling_problems(prose_files(ROOT), repository_stems())
    assert not problems, (
        "\n".join(problems) + "\nUse the -ize / -yze spelling (CLAUDE.md, "
        "'Spelling Convention'); code spans and fenced blocks are not checked."
    )


def test_canadian_spellings_do_not_regress():
    files = prose_files(ROOT) + python_files(ROOT)
    counts = canadian_counts(files, repository_stems())
    problems = canadian_ratchet_problems(counts, RECORDED)
    assert not problems, "\n".join(problems)


# --- the check itself ---------------------------------------------------------


def test_stems_come_from_z_spellings_only():
    stems = ize_stems(["We optimize, then factorization; the catalyzed step.", "prise"])
    assert {"optimi", "factori", "cataly"} <= stems
    assert "pri" not in stems


def test_prose_skips_code_and_keeps_lines():
    text = "a `normalise()` b\n```\noptimise\n```\nnormalised\n"
    assert prose(text) == "a  b\n\n\n\nnormalised\n"


def test_problems_name_file_line_and_word(tmp_path, monkeypatch):
    monkeypatch.setattr(f"{__name__}.ROOT", tmp_path)
    page = tmp_path / "page.md"
    page.write_text(
        "Optimised and normalisation.\n"
        "Precise noise, otherwise fine; analyses are plural.\n"
        "Call `optimise()` here.\n"
        "We analysed it and analyse more.\n"
    )
    stems = {"optimi", "normali", "analy"}
    assert spelling_problems([page], stems) == [
        "page.md:1: Optimised",
        "page.md:1: normalisation",
        "page.md:4: analysed",
        "page.md:4: analyse",
    ]


SOURCE = '''
"""Optimised colour; the colored Jacobian."""

# A centered difference, normalised.
x = f(color="k")
raise ValueError(f"the optimiser of `colored.py` hit {bound} in behavior")
y = "see colored_jacobian.py and https://example.org/color"
'''


def test_canadian_problems_reads_python_prose_only(tmp_path):
    module = tmp_path / "module.py"
    module.write_text(SOURCE)
    assert canadian_problems(module, {"optimi", "normali"}) == [
        (2, "Optimised"),
        (2, "colored"),
        (4, "centered"),
        (4, "normalised"),
        (6, "behavior"),
        (6, "optimiser"),
    ]


def test_canadian_problems_leaves_markdown_ise_to_the_strict_check(tmp_path):
    page = tmp_path / "page.md"
    page.write_text("Optimised modeling.\nCall `color()`.\n```\ngray\n```\nThe Gray model.\n")
    assert canadian_problems(page, {"optimi"}) == [(1, "modeling"), (6, "Gray")]


def test_canadian_ratchet_problems():
    problems = canadian_ratchet_problems({"a.md": 1}, {"a.md": 2, "b.py": 1})
    assert problems[0].startswith("a.md now has 1, below its recorded 2: set its entry to 1")
    assert problems[1].startswith("b.py now has 0, below its recorded 1: delete its entry")
    assert len(problems) == 2


def test_prose_skips_only_the_listed_titles():
    text = (
        "Brdjanovic (2000). Modeling COD, N and P\nremoval in a full-scale WWTP "
        "Haarlem Waarderpolder. Modeling it again.\n"
    )
    assert prose(text) == "Brdjanovic (2000). \n. Modeling it again.\n"


def test_every_quoted_title_is_still_cited():
    text = " ".join(" ".join(f.read_text().split()) for f in prose_files(ROOT))
    missing = [t for t in QUOTED_TITLES if t not in text]
    assert not missing, f"QUOTED_TITLES lists titles no longer cited: {missing}"
