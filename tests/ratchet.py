"""The one ratchet comparison the repository-wide count checks share.

A ratchet records today's debt (file -> count of some pattern) and fails when a
file goes over its entry, or when a file improves and its entry was not lowered
to match, so the debt can only shrink. ``tests/unit/test_raises_match.py``,
``test_suppressions.py``, ``test_capability_probes.py`` and ``test_spelling.py``
count different patterns and compare them here.
"""


def ratchet_problems(counts, recorded, *, table, too_many):
    """
    Messages for the files over their recorded count, or with a stale entry.

    Parameters
    ----------
    counts : dict of str to int
        Repository-relative path -> the count now (files at 0 may be omitted).
    recorded : dict of str to int
        Repository-relative path -> the recorded debt (unlisted means 0).
    table : str
        Where the recorded entries live, as the message should name it
        (``"RECORDED in test_suppressions.py"``).
    too_many : callable
        ``too_many(path, now, allowed)`` -> the message for a file over its
        entry, saying what was counted and how to fix it.

    Returns
    -------
    list of str
        One message per offending file, sorted by path; empty when all agree.
    """
    problems = []
    for path in sorted(set(counts) | set(recorded)):
        now, allowed = counts.get(path, 0), recorded.get(path, 0)
        if now > allowed:
            problems.append(too_many(path, now, allowed))
        elif now < allowed:
            fix = f"set its entry to {now}" if now else "delete its entry"
            problems.append(
                f"{path} now has {now}, below its recorded {allowed}: {fix} in "
                f"{table} so the debt cannot grow back."
            )
    return problems
