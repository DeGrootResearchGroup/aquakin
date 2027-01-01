# Contributing to aquakin

Thank you for helping. This page says how a change gets from an idea to a
merged pull request, and what is expected of a contributor along the way. It
applies equally to work you write yourself and to work you write with an AI
coding assistant.

## The short path: a model, a parameter set, a dataset or a documentation fix

You do not need to know the code, or to open a pull request, to bring one of the
first three. [Open an issue](https://github.com/DeGrootResearchGroup/aquakin/issues/new)
with what the table asks for. An incomplete one is welcome: say what is missing.

| You bring | What to send |
|---|---|
| **A model** | The YAML file, if you have written one ([Your first model](docs/adding_models.md) shows how), or the paper's reactions, rates and constants. The paper it comes from, its units and temperature, and any place where you departed from it. |
| **A parameter set** | The shipped model it is for, and each value with its unit. The paper, the temperature the values hold at, the wastewater or culture, and whether the authors used another rate law ([Published parameter sets](docs/parameter_sets.md) lists the ones we have). |
| **A dataset** | The measurements as CSV, with units, sampling times and detection limits. The reactor or plant and how it was run, the feed, and the source. Say that it may be published here. |
| **A documentation fix** | The page and what is wrong, in an issue; or the correction itself, as a pull request made with the edit button on GitHub. |

An issue is public, so do not attach data you may not share. Describe it instead.

**What a maintainer can do from there**: ask you what is unclear, put the model or
the values into the library's format, write the code and its tests, compare the
result with the paper or the data, and ask you whether it is right. This depends on
the time there is, and not everything fits the library.

**What you can skip**: for an issue, all the numbered sections but
[10 (the licence)](#10-licence). For a documentation fix by pull request, read
[7](#7-writing-the-pull-request) as well, whose first line a check reads
(`No issue: <what you corrected>` will do), and
[4](#4-contributions-written-with-an-ai-assistant) if an assistant helped. CI
builds the pages and runs their examples for you.

The rest of this page is for a change to the software. So is a model or a
parameter set you want to add yourself, with its tests: start from
[Contributing a model](docs/adding_models.md#contributing-a-model-to-aquakin).

## For a change to the software

The detailed engineering rules (code structure, tests, numerics, the checks CI
runs) are in [`CLAUDE.md`](CLAUDE.md) and the files it points to. Despite the
name, that file is the project's engineering standard for everyone, not only for
assistants: read its **Engineering Standards** and **Decisions that are the
owner's** sections before your first pull request.

## 1. Start from an issue

- **Every pull request names an issue**, or says why there is none. Look for an
  existing issue first; if there is none, open one and describe the problem or
  the proposal before writing much code. For anything larger than a small fix,
  wait for the maintainer to agree on the approach: a large pull request in a
  direction nobody agreed to is likely to be closed.
- **Give a new issue exactly one type label** (`bug`, `enhancement`,
  `refactor`, `documentation`, `testing` or `question`) and any `area:*` labels
  that fit, if you have permission to label; otherwise say which fits in the
  issue text.
- **Work that will take more than one pull request gets a tracking issue** with
  numbered steps ([`.github/ISSUE_TEMPLATE/tracking.md`](.github/ISSUE_TEMPLATE/tracking.md))
  before the first pull request.
- **Check the open pull requests before you start**, and stay out of files
  another open pull request is rewriting.

## 2. One change, one pull request, for its whole life

A pull request is where a change is reviewed, and its conversation is the
record of why the code looks the way it does. Keep that record in one place.

- **Do not close a pull request and open a new one with the same change.** This
  includes rebuilding the branch, starting over after review, or "cleaning up"
  the history. Review comments, CI history and the discussion on the old pull
  request are lost to the reader of the new one, and the reviewer has to read
  the whole change again. Push the follow-up commits to the **same branch**
  instead.
- **Do not force-push a branch that has been reviewed.** To bring it up to date,
  merge `main` into it. If it conflicts, resolve the conflicts in that merge.
  When a pull request your branch was stacked on is squash-merged, merge `main`
  and take `main`'s side for the parent's changes. The pull request is
  squash-merged, so a messy branch history costs nothing.
- **If you really believe a fresh pull request is needed** (the change has been
  redesigned from scratch, for example), ask in the existing pull request first
  and wait for an answer. If the maintainer agrees, link the two both ways.
- **Close your own pull request only to abandon the change**, and say why in a
  comment. Closing an issue, and merging any pull request, are the maintainer's
  decisions.
- **Keep the pull request to its issue.** A bug you notice on the way goes in
  the pull request's "Found on the way, not changed here" section, or in a new
  issue, not into this change. A behaviour-preserving refactor is its own pull
  request.

## 3. Responding to review

- Answer **every** review comment, in its thread: say what you changed (with
  the commit), or why you did not change it. Do not resolve a thread the
  reviewer opened without answering it.
- Collect your fixes into **one push**. Every push to a pull request starts a
  full CI run, so do not push to see what CI says, and do not push
  small fix-ups one at a time.
- A reviewer's comment is a suggestion to weigh, not an order: if you think it
  is wrong, say so and why. Disagreement in the thread is better than a change
  you do not believe in.
- **Never re-run CI to get past an intermittent failure.** A flaky test is a
  bug: open an issue or fix it.
- Do not apply the approval labels (`test-weakening-approved`,
  `numbers-changed-approved`, `untested-fix-approved`). They are the
  maintainer's sign-off. If a check asks for one, explain in the pull request
  why the change needs it.

## 4. Contributions written with an AI assistant

AI-assisted contributions are welcome. The same standards apply, and a few
extra expectations come with them.

- **You are the author, and you are responsible for the change.** Read the
  whole diff before you open the pull request, and be able to explain any line
  of it. A pull request you have not read is not ready for review.
- **Point your assistant at [`CLAUDE.md`](CLAUDE.md)**, which is written for
  it. Claude Code loads it, and the rules under `.claude/rules/`,
  automatically; other assistants may need to be told to read it.
- **Say in the pull request that an assistant helped**, and which parts it
  wrote, if it was more than incidental. This is not held against the change;
  it tells the reviewer what to look at more closely.
- **Claims in the pull request must be true.** "Tests pass" means you ran them
  and saw them pass; list what you ran and what you did not. A test described
  as failing before the fix must have been seen to fail. Do not let the
  assistant describe code that was never run as working.
- **Do not link to the assistant's session** (a Claude Code session link, a
  chat transcript) in a commit message or pull request description: it means
  nothing to a reader of the repository and may be private. The pre-push hook
  and CI refuse a commit that has one.
- **Review conversations are with you.** An assistant may draft replies, but
  you post them, and you should agree with them. Do not let an assistant open,
  close or re-open pull requests or issues on its own.
- **Do not weaken a test to make it pass**: no loosened tolerance, deleted
  assertion, new `skip` or `xfail`, unless the test itself was wrong and the
  pull request says so explicitly. Assistants reach for this; CI refuses it
  until the maintainer approves.

## 5. Setting up

aquakin needs Python 3.12 or newer.

```bash
git clone https://github.com/DeGrootResearchGroup/aquakin.git
cd aquakin
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test,lint,typecheck,docs]" -c constraints.txt
git config core.hooksPath .githooks   # the pre-push hook runs the lint and test-weakening checks
```

Work on a branch named for the change (`fix-<thing>`, `add-<feature>`,
`<area>-<change>`), never on `main`.

## 6. Before you push

Run locally what CI will run, so the first push is the finished one:

```bash
ruff check aquakin aquakin_ui tests scripts examples
ruff format aquakin aquakin_ui            # then: ruff format --check aquakin aquakin_ui
pyright                                    # for a change under aquakin/ or aquakin_ui/
pytest <the tests your change touches>
pytest tests/unit tests/integration tests/ui -m "not validation and not slow"   # cross-cutting changes
```

and, as they apply:

- **Patch coverage**: run the tests that exercise the change with
  `--cov --cov-branch --cov-report=xml`, then `python scripts/patch_coverage.py`.
  Every new and changed line should be covered; list any that are not, and why,
  in the pull request.
- **A bug fix** comes with a regression test that fails on `main`
  (`scripts/check_fix_fails_on_base.py` checks it).
- **Documentation or a public docstring**: build the docs strictly with
  `sphinx-build -b html -W --keep-going docs _build/html`.
- **Convergence-sensitive code** (integrators, the steady-state solver, plant
  assembly, calibration, model stoichiometry, pH and precipitation solvers):
  run `python scripts/check_full_ci.py --base origin/main`. If it says the
  `full-ci` label is needed, ask for it in the pull request.

## 7. Writing the pull request

Use the template ([`.github/pull_request_template.md`](.github/pull_request_template.md))
and keep its headings. In short:

- The **first line** names the issue: `Closes #N`, `Part of #N: step 2`, or
  `No issue: <reason>`. A required check reads it.
- **Summary**: what changed and why.
- **Things a reviewer should know**: the decisions you made, the alternatives
  you rejected, any test you edited and why.
- **Testing**: what you ran and its result, and what you did not run.
- Delete a section that has nothing to say.

A user-visible change adds a changelog fragment in `changelog.d/`
(`<issue>.<type>.md`, see [`changelog.d/README.md`](changelog.d/README.md));
never edit `CHANGELOG.md`.

## 8. Decisions that need the maintainer first

Ask in the issue, with the options and your recommendation, **before** you:

- change a numerical default or tolerance, or anything that changes the numbers
  a shipped model or benchmark gives;
- remove or rename public API, or change what a public function raises or
  warns about;
- add a runtime dependency;
- choose a file format, stored layout or public interface that would be costly
  to change later;
- make an exception to a convention in `CLAUDE.md`.

The full list is in [`CLAUDE.md`](CLAUDE.md), "Decisions that are the owner's".

## 9. Style in brief

- NumPy-format docstrings on every function, class and method.
- Canadian English in prose, comments, docstrings, messages and commit text:
  *-ize* / *-yze* endings (*optimize*, *analyze*) with *colour*, *behaviour*,
  *centre*, *modelling*.
- Comments explain the code on its own terms; they do not refer to files or
  sources a reader of this repository cannot see.
- No `TODO` markers, stub bodies, broad `except Exception`, or unexplained
  `# noqa` / `# type: ignore`.

## 10. Licence

aquakin is released under the [MIT License](LICENSE). By contributing, you
agree that your contribution is released under the same licence.
