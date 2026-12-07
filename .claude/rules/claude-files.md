---
paths:
  - "CLAUDE.md"
  - ".claude/**"
---

# Rules — the Claude-facing files (`CLAUDE.md`, `.claude/`)

Every line of a rule is read on every edit of the files it matches, so a rule
earns its place only if it changes what gets written.

- **A rule states an invariant and its reason**: what must stay true, what must
  be reused, what must not be done, and the one-sentence why. Write it as
  "do / do not / must", under a heading someone can find.
- **Not in a rule** (they go where they are read only when needed):
  measurements, timings and A/B results → `.claude/notes/` or
  `docs/plant_performance.md`; the history of a bug and issue numbers → the
  commit and the changelog; a description of what a function does → its
  docstring; an inventory of which tests cover a feature → nowhere (the tests
  are greppable, and the list rots).
- **Scope a rule to the files it governs.** A topic that concerns a few modules
  gets its own file with those paths (the `plant-*.md`, `core-*.md` and
  `integration-*.md` files), so editing one unit does not load the recycle
  solver's rules. Keep a rule file under about 250 lines; past that, split it
  or move narrative out. `tests/unit/test_size_limits.py` checks this budget (and
  each rule's `paths:` and Index row), recording the files already over it.
- **Change a rule in the same commit as the code it describes**, and delete the
  rule text for anything removed. A rule that names a function that no longer
  exists is worse than no rule. `tests/unit/test_rule_references.py` checks that
  the repository paths, pytest node ids and private or repo-qualified
  Python names in backticks in `CLAUDE.md` and the rules still exist; bare public
  names are not checked, so look for those yourself after a rename.
- **A new rule file gets a row in the `CLAUDE.md` Index.**

## Proposing a rule

When a task turns up a mistake that a rule or a check would have prevented
(yours, an earlier agent's, or one a reviewer caught), **propose** it under
"Rule proposals" in the PR description, and in the hand-off when there is no
PR. Do not stop the task to ask, and do not add the rule in the same PR unless
the owner says so: a new rule is a convention, so it is the owner's decision.
Each proposal gives:

- **What went wrong**, concretely: the file, commit, review comment or failed run.
- **Whether a check could replace prose.** Prefer, in order: a test or lint
  check (as `test_size_limits.py` and `test_rule_references.py` do), a hook, a
  path-scoped rule, `CLAUDE.md`. A check cannot go unread and costs no context.
- **The rule text** in the "do / do not / must + one-sentence why" form above.
- **Where it goes**, and why that file's `paths:` would have loaded it at the
  moment the mistake was made. A rule that exists but sat in a file that was not
  loaded needs moving, not a duplicate.
- **What it replaces or makes redundant**, so the rules do not only grow.

The bar is "would this rule have changed what got written?" If an existing rule
was loaded and ignored anyway, propose rewording or relocating it rather than
adding another. Leave the section empty when there is nothing to propose; a
proposal written to fill it is noise.

The topic files were split out of `plant.md`, `integration.md` and `core.md`
verbatim, so most of their text still predates these guidelines: it is accurate
but reads as a narrative log. Condense a section to its invariants when you next
change the code it covers, moving any measurement worth keeping to
`.claude/notes/`.
