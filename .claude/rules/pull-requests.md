---
paths:
  - ".github/**"
  - "changelog.d/**"
  - "pyproject.toml"
  - "constraints.txt"
---

# Rules — pull requests, issues and pinned dependencies

How a PR and an issue are written so the repository's checks and bots can
read them. `CLAUDE.md` ("Development workflow") keeps what every session needs
before it pushes; this file loads when you read the PR or issue templates, write
a changelog fragment, or change a dependency.

## Pull requests

- **The PR description's first lines name the issue**, one per line, up to a
  blank line: `Closes #N`, `Part of #N: step <k>` (the steps of the issue's
  checklist this PR finishes) or `No issue: <reason>`. Describe the rest with
  `.github/pull_request_template.md`, mirroring its headings. Before writing
  `Part of`, read the issue's steps: if this PR finishes the last unticked one,
  write `Closes #N`. Why: a `Part of` PR that named nothing left no record of
  what it finished, so issues sat open with every step done. The required
  `issue link` check (`scripts/check_issue_link.py`; run it with
  `--body-file` before opening the PR) refuses a description that breaks this,
  and `issue progress` ticks the steps on merge, so do not tick them by hand.
- **Work that will take more than one PR gets a numbered checklist in its
  issue before the first PR** (`.github/ISSUE_TEMPLATE/tracking.md`).
- **The last `(in part)` PR of a step drops the `(in part)`.** Before writing
  it, check the step's other PRs: if they are merged and this one finishes the
  step, name the step without it (or write `Closes #N` for the last step). Why:
  `(in part)` never ticks a step, so #1630's step 7 stayed open after a dozen
  PRs had done it.
- **An issue that takes over a step of another says so on both**: name the old
  issue and step in the new issue, and tick the old step by hand with the new
  issue's number (`- [x] 3. ... (moved to #1778)`). This is the one step ticked
  by hand, since no PR will finish it.
- **When the merge queue is on** (`docs/ci.md`), a PR merges through it: the
  required checks rerun on `main` plus the PRs ahead of it. A PR the queue
  removes failed on that combination; fix it like any CI failure.
- **When a PR your branch was stacked on is squash-merged, merge `main` into
  your branch and resolve the conflicts by taking `main`'s side for the
  parent's changes**; do not rebase or force-push a pushed branch. The parent's
  pre-squash commits are still on your branch, so without this every later
  merge conflicts with the squash.

- **Never overwrite a `changelog.d/` fragment that is on `main`**: a second
  entry for the same issue and type is `<issue>.<type>.<n>.md`. The `test
  integrity` job (`scripts/check_changelog_fragments.py`) refuses a modified
  fragment unless a `Changelog-Edit: <fragment>` commit trailer names it
  (`changelog.d/README.md`).

## Issues

- **Give an issue exactly one `type` label when you open it** (`bug`,
  `enhancement`, `refactor`, `documentation`, `testing`, `question`), plus any
  `area:*` labels that fit, and use only the labels `.github/labels.toml`
  declares: change the file to add one, and do not name a label after a review.
  Why: issues opened without labels, and labels made for one review, left most
  issues unclassified. The `issue type` job marks an issue `needs-type` until
  it has one, and the weekly issue audit lists a label the file does not declare.

## Dependencies

- **A dependency added to `pyproject.toml` (any extra) is pinned in
  `constraints.txt` in the same change**, since CI and other sessions install
  with it. `tests/unit/test_constraints_lock.py` refuses a direct requirement
  of an extra a workflow installs with `-c constraints.txt` that has no `==`
  pin there or in `pyproject.toml`. A pin must install on every Python version the classifiers list, the
  oldest included, because CI tests each one: `python scripts/check_constraints.py`
  resolves it per version with uv (the `lint` extra installs it; pip alone
  checks only the Python it runs under), and the pre-push hook runs it when the
  push changes `constraints.txt` or `pyproject.toml`.
- **A floor in `pyproject.toml` must install from a wheel on the oldest
  supported Python**, because the weekly `lowest-deps` job installs it there
  and an old release often no longer builds from source. The same script
  refuses a floor that only a source build reaches and names the first release
  with a wheel; check that release works with the job's install and tests before
  making it the floor.
