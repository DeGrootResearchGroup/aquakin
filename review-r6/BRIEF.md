# Common brief: aquakin correctness review, round 6
Repo: /home/user/aquakin, branch claude/review-r6-core = main plus nearly every finished PR (testing base). Release 0.6.0 is the tag `v0.6.0`: `git diff v0.6.0 HEAD -- <paths>` shows what changed since. READ-ONLY checkout, shared by four agents: do not edit, checkout, stash, or commit in it; write only under your own directory (given to you) in /tmp/claude-0/s/454775769116/scratchpad/. Copy project files there before running anything that writes.

GOAL: bugs, above all SILENT WRONG ANSWERS: an ordinary user does something plausible and gets a wrong number, or a mistake in their input is quietly read another way instead of refused. Secondary: claims in docs that are false; crashes with misleading messages (list briefly, low priority).

A FINDING COUNTS ONLY WHEN
1. a short self-contained script reproduces it on this checkout, AND
2. you worked out INDEPENDENTLY what is right (closed form, hand calculation, a second route, the documented rule), AND
3. it is not documented as deliberate (grep docs/, docstrings, .claude/rules/, .claude/notes/, changelog.d/), and not already an issue or PR. All ~1930 issue/PR titles are in /tmp/claude-0/s/454775769116/scratchpad/issues.txt (tab separated: number, I/PR, state, title); grep it and read a likely one with `gh api repos/degrootresearchgroup/aquakin/issues/N --jq .body`. Known and in progress: #1980, #1960, #1892, #1985, #1972, #1904, #1907, #1927, #1970, #1921, #1888, #1887.
Then try hard to refute your own finding. Published model constants were already checked against the papers: do not report constants. Do not fix anything, open issues, or post anything anywhere.

RESOURCES: 4 cores, 15 GB, shared by four agents. One JAX/plant process at a time each (never pytest -n >1; set XLA_FLAGS unset, OMP_NUM_THREADS=1). Export JAX_COMPILATION_CACHE_DIR=/tmp/claude-0/s/454775769116/scratchpad/jaxcache and JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 so compiled programs are shared. Import costs several seconds, so put many cheap probes in one script, each in its own try block. Keep each script to about a minute unless a reliable answer needs longer. Always use `timeout`. Only stop processes you started.
Read the matching .claude/rules/*.md first, then CLAUDE.md's Engineering Standards if you need them.

REPORT (final message, plain and compact): ranked findings, each with: what the user does; what they get; what is right and how you know; size of the error; how ordinary the use is; file:line of the cause; the path of the script and its real output; a suggested fix; whether it is new since 0.6.0 (check with `git diff v0.6.0`/`git show v0.6.0:path`); whether it needs an owner decision. Then: suspicions you could not show; candidates you refuted (one line each); what you covered and what you did not. If you find little, say so. Do not pad.
