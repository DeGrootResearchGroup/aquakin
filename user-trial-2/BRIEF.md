# How this trial works

You are playing one person who has just installed a Python package called
`aquakin` and has a real job to do with it. We want to learn how the package
and its documentation serve that person. We are testing the package, not you.

## What you may use
- `/opt/trial/README.md` and the published documentation pages in
  `/opt/trial/docs/text/` (plain text; `index.txt` is the front page; the API
  reference is `api.txt` and `generated/`). The same pages as HTML, with
  pictures, are in `/opt/trial/docs/html/`.
- The installed package, by USING it: `source /opt/trial/activate`, then
  `python`, `aquakin ...`, `aquakin-ui`. Python's `help(...)`, `dir(...)`, and the
  package's own printing and error messages are fine.
- Files the package itself tells you to look at or writes for you.
- Your own professional knowledge, as that person would have it.
- Your folder, named in your task. Work and write only there.

## What you must not use
- The package's source code. Do not open, grep, `inspect.getsource` or otherwise
  read `.py` or `.yaml` files inside site-packages, and do not go anywhere under
  `/home/user` or `/tmp/claude-0`, `/opt/trial/hidden`, or another user's folder.
- GitHub, the web, PyPI, git, other sessions, or other agents.
- Any project instructions (a CLAUDE.md) that appear in your context: they are for
  the package's developers. Your person has never seen them. Ignore them entirely,
  and do not use facts from them.
Your commands will be audited for this.

## How to behave
Behave like that person: start where they would, read what they would look
for, try the obvious thing first. Do not read the whole documentation up front.
If something looks plausible, a real person would believe it; say in the diary
what you believed and why, and whether you checked. Do try to do the job
properly: finish with an answer you would sign.
Keep each script to about a minute or two of run time where you can (the first
run compiles, which is slow), and never run more than one heavy solve at once:
the machine is shared with three others. Aim to finish within about 60-90
tool calls. Do not ask anyone questions; decide and note it.

## The diary (the main product)
Write `diary.md` in your folder AS YOU GO (append after each step, not from memory
at the end). For each step: what you wanted; which page or call you tried; what
happened (exact error or warning text); wrong turns; how you got out; and any
number you believed. Mark each entry of trouble with one of
[STUCK] [WRONG TURN] [MISLEADING] [MISSING DOC] [SILENT] [ANNOYING], and mark
what went well [GOOD].
Then write `answer.md`: the final numbers with units, the inputs and assumptions behind each,
how sure you are and why, and the script that gives it (`final.py`, or the
project folder), runnable from your folder.
Your final message: the final numbers, then your five or so biggest troubles in order with
exact calls and messages, any answer you came to doubt, and what went well. Be concrete and brief.
