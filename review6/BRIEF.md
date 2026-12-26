# Review round 6: shared brief

Goal: find bugs in `aquakin`, above all SILENT WRONG ANSWERS a user could get
through the public API. Review only: change no package code, open no issue or PR,
push nothing. Checkout: /home/user/aquakin, branch `claude/review6-reactors`
(main plus nearly every finished PR). Do not switch branches or commit.

Method
1. Read the `.claude/rules/*.md` for your area, then the diff since release
   0.6.0 (`git diff v0.6.0 HEAD -- <files>`), then the code as it stands and the
   user docs of the feature. Then attack COMBINATIONS of features.
2. A finding counts only when a short script reproduces it on this checkout AND
   the right answer was worked out independently: closed form, finite
   differences, SciPy, or a truly second route. Say which.
3. Try to refute it yourself: is it documented (docstring, docs/, rules, a
   warning)? deliberate? an artefact of a loose tolerance? If so drop it.
4. Search issues and PRs, open and closed, before reporting:
   `gh api -X GET search/issues -f q='repo:degrootresearchgroup/aquakin is:issue <words>'` (and again with `is:pull-request`)``
   (few searches a minute). Known and being worked on: #1908, #1967, #1971,
   #1981, #1868, #1865; leftovers list #1921. Several fixes for open issues are
   already combined in this checkout, so test the behaviour itself.
5. Prefer small analytical models (inline YAML; see tests/fixtures) so a script
   runs in seconds. Sweep: parametrize over many combinations and compare all to
   the reference, rather than trying one case.

Machine: 4 cores and 15 GB shared by four agents and a simulation study. At most
one Python process at a time each. Set OMP_NUM_THREADS=1 and
XLA_FLAGS=--xla_cpu_multi_thread_eigen=false. Use `timeout`.
Kill only processes you started.

Save scripts in your own directory under review6/, one per finding, runnable
alone, printing "got / right". Also keep your sweep scripts, and a NOTES.md:
what was checked and agreed, with the size of disagreement; what was not.
Canadian spelling, -ize.

Report back: a ranked list (what the user does; what they get; what is right and
how you know; size; script; root cause file:line; suggested fix; owner decision
or not), then covered / not covered. Finding little is a fine answer; say so.
Do not pad with style remarks.
