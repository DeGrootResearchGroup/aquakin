# Releasing aquakin

How a maintainer cuts a release. Publishing to PyPI is automated via **PyPI
Trusted Publishing (OIDC)** — no API tokens are stored; a tagged GitHub Release
triggers the build + upload, with PEP 740 provenance attestations. The pipeline
lives in [`.github/workflows/release.yml`](.github/workflows/release.yml).

The version is single-sourced from `aquakin.__version__`
(`aquakin/__init__.py`); the release tag must be `v<that version>` or the build
job fails the guard.

---

## One-time setup (already done — recorded for the record)

- **PyPI + TestPyPI Trusted Publisher** registered for this repo: owner
  `DeGrootResearchGroup`, repository `aquakin`, workflow `release.yml`,
  environment `pypi` (on PyPI) / `testpypi` (on TestPyPI).
- **GitHub Environments** `pypi` (protected: required reviewer + deployment
  restricted to `v*` tags) and `testpypi` (unprotected — rehearsal only). No
  environment secrets: Trusted Publishing is token-less by design.
- **Read the Docs** project connected; builds on every push to `main` and on
  tags.

---

## Release checklist

Run from a clean, green `main`.

### 1. Pre-flight

- [ ] `main` is green (fast gate, lint, docs, and the `slow` and `validation`
      jobs of the push that made it). Cut releases from `main`, not a branch.
- [ ] Run the weekly checks on it: **Actions → Weekly → Run workflow** (its
      four jobs run side by side, about an hour). Then no issue labelled
      `weekly-*` may be open: fix what one reports first. A clean run closes
      the scripts, examples, latest-deps and lowest-deps issues; the
      fast-tier-budget issue is closed by a clean durations refresh (**Actions
      → CI → Run workflow**, `docs/ci.md`). The release workflow re-runs the
      scripts and examples itself and will not publish while they fail (its
      **Pre-release check** job), but not the newest- and oldest-releases
      tests, which this run is the check of.
- [ ] Decide the version `X.Y.Z` (SemVer). For `0.1.0` this is the first release.

### 2. Stamp the version, changelog, and citation (one PR)

On a release-prep branch:

- [ ] **Version** — set `__version__ = "X.Y.Z"` in `aquakin/__init__.py` (already
      `0.1.0` for the first release; bump for later ones), and the same version
      in the Claude Code plugin: `version` in
      `plugins/aquakin/.claude-plugin/plugin.json` and the `aquakin[mcp]==X.Y.Z`
      pin in `plugins/aquakin/.mcp.json` (`tests/unit/test_claude_plugin.py`
      fails until they match). Also the fallback `release` in `docs/conf.py`, which
      a docs build without an installed aquakin shows.
- [ ] **CHANGELOG.md** — the unreleased changes are the fragments in
      `changelog.d/` (one file per entry; see `changelog.d/README.md`). Build
      them into the release's section with towncrier, from the `release` extra:

      ```bash
      pip install -e ".[release]"
      towncrier build --draft --version X.Y.Z     # preview; nothing written
      towncrier build --yes --version X.Y.Z --date YYYY-MM-DD
      ```

      The second command writes `## [X.Y.Z] - YYYY-MM-DD` below the marker in
      `CHANGELOG.md`, grouped Added / Changed / Deprecated / Removed / Fixed /
      Security, and deletes the fragments (`git rm`). Read the section as a
      user deciding whether to upgrade: merge entries that describe one change,
      and trim any that are too detailed. Then add the link reference at the
      bottom of the file:

      ```markdown
      [X.Y.Z]: https://github.com/DeGrootResearchGroup/aquakin/compare/vPREVIOUS...vX.Y.Z
      ```
- [ ] **CITATION.cff** — add `version: X.Y.Z` and `date-released: "YYYY-MM-DD"`
      (the file has a comment marking where).
- [ ] Open the PR, get it green, merge to `main`.

### 3. Rehearse on TestPyPI (recommended)

- [ ] **Actions → Release → Run workflow** (a manual `workflow_dispatch`) —
      builds and uploads to **TestPyPI**.
- [ ] In a clean venv, confirm it installs:

      ```bash
      python -m venv /tmp/aqk && /tmp/aqk/bin/pip install \
        -i https://test.pypi.org/simple/ \
        --extra-index-url https://pypi.org/simple/ aquakin
      /tmp/aqk/bin/python -c "import aquakin; print(aquakin.__version__)"
      ```

      (The extra index lets the real deps — jax, diffrax, … — resolve from PyPI
      while `aquakin` comes from TestPyPI.)

      TestPyPI keeps every uploaded version, so the rehearsal is a one-time proof
      the OIDC path works; you do not have to re-run it every release.

### 4. Tag and release → publishes to PyPI

- [ ] Tag the merged commit and push the tag:

      ```bash
      git checkout main && git pull
      git tag -a vX.Y.Z -m "aquakin X.Y.Z"
      git push origin vX.Y.Z
      ```
- [ ] Cut a **GitHub Release** from `vX.Y.Z` (Releases → Draft a new release →
      choose the tag). Paste the `X.Y.Z` CHANGELOG section as the notes and
      publish it.
- [ ] Publishing the Release triggers `release.yml`: it builds, checks the tag
      matches `__version__`, re-verifies the bundled model data is in both the
      sdist and the wheel, and runs every script and example (the **Pre-release
      check**, about an hour; a failure stops the release before anything is
      uploaded). Then the **`publish-pypi`** job waits on the `pypi`
      environment's required reviewer. **Approve the deployment** (Actions →
      the run → Review deployments).
- [ ] After the PyPI upload, the **`installers`** job attaches
      `install-aquakin.sh` and `install-aquakin.bat` to the Release, stamped to
      install `X.Y.Z` with the `constraints.txt` of tag `vX.Y.Z`. Check that
      both are listed under the Release's assets: the user guide's download
      links (`releases/latest/download/…`) serve them.
- [ ] The **`desktop-extension`** job attaches `aquakin.mcpb`, the Claude
      Desktop extension of `X.Y.Z` (`scripts/build_mcpb.py`). Check it is listed
      under the Release's assets, then install it in Claude Desktop (Settings →
      Extensions → Install Extension) and ask it to list aquakin's models.

### 5. Post-release verification

- [ ] Fresh-venv install from real PyPI:

      ```bash
      python -m venv /tmp/aqk2 && /tmp/aqk2/bin/pip install aquakin
      /tmp/aqk2/bin/python -c "import aquakin; print(aquakin.__version__)"
      ```
- [ ] Read the Docs shows the tagged version and the build is green
      (<https://aquakin.readthedocs.io>).
- [ ] The PyPI page shows the version, the README as the description, and the
      provenance attestations.

### 6. Zenodo DOI (nothing to update)

The Zenodo webhook mints a DOI for each release when its GitHub Release is
published. `CITATION.cff` and the `README.md` badge and citation carry the
**concept DOI** (`10.5281/zenodo.21268513`, "cite all versions"), which always
resolves to the latest release, so a release needs no DOI follow-up.

- [ ] Check the new version appears on Zenodo under that concept DOI.

---

## If something goes wrong

- **Wrong tag / version mismatch** — the build job fails the `v<version>` guard
  before anything is uploaded. Delete the tag (`git push --delete origin
  vX.Y.Z`), fix `__version__`, re-tag.
- **A bad artifact reached PyPI** — a PyPI version is **immutable and cannot be
  re-uploaded**. You can *yank* it (hides it from new installs without breaking
  pins) and ship a fixed `X.Y.(Z+1)`. Rehearse fixes on TestPyPI first.
