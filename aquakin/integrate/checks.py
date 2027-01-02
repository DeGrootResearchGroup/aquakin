"""What an independent check of a result found.

A search that finds an answer also says whether it finished. That says the search
stopped, not that the answer is right. A check looks at the answer itself, apart from
the search, and its :class:`CheckReport` is in the result's ``check``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from typing import Literal

from aquakin.utils.user_frames import USER_CALL_SKIP

#: The word a report ends in, and that of one of its findings, which can also be open.
CheckStatus = Literal["ok", "suspect", "failed"]
FindingStatus = Literal["ok", "suspect", "failed", "could not tell"]


class CheckWarning(UserWarning):
    """A result failed its check, or the check found it suspect."""


@dataclass(frozen=True)
class CheckFinding:
    """One thing a check looked at.

    Attributes
    ----------
    name : str
        What was asked of the answer, in a word or two (``"at rest"``).
    status : str
        ``"ok"``, ``"suspect"``, ``"failed"``, or ``"could not tell"``, which counts
        neither for the answer nor against it.
    detail : str
        What was found, with its numbers.
    """

    name: str
    status: FindingStatus
    detail: str


@dataclass(frozen=True)
class CheckReport:
    """What an independent check of a result found; ``print`` it to read it.

    Attributes
    ----------
    findings : tuple of CheckFinding
        Everything that was looked at, in order.
    """

    findings: tuple[CheckFinding, ...]

    @property
    def status(self) -> CheckStatus:
        """``"failed"`` if anything failed, else ``"suspect"`` if anything is, else ``"ok"``."""
        found = {finding.status for finding in self.findings}
        return "failed" if "failed" in found else "suspect" if "suspect" in found else "ok"

    def adding(self, finding: CheckFinding) -> CheckReport:
        """The report with one more finding."""
        return replace(self, findings=(*self.findings, finding))

    def reasons(self) -> str:
        """What is wrong, in one line; empty for a report that is ``"ok"``."""
        wrong = [f.detail for f in self.findings if f.status in ("failed", "suspect")]
        return "; ".join(wrong)

    def __str__(self) -> str:
        lines = [f"  {f.status:<14}  {f.name:<12}  {f.detail}" for f in self.findings]
        return "\n".join([self.status, *lines])


def warn_checked(what: str, report: CheckReport, remedy: str) -> None:
    """Warn that ``what`` failed its check (:func:`warn_failed`), or that the check found it
    suspect; silent for a report that is ``"ok"``. Takes what :func:`warn_failed` does.

    Warns
    -----
    CheckWarning
    """
    if report.status == "suspect":
        warnings.warn(
            f"{what} converged, and a check found it suspect: {report.reasons()}. {remedy} "
            "check=False skips the check.",
            CheckWarning,
            stacklevel=2,
            skip_file_prefixes=USER_CALL_SKIP,
        )
    warn_failed(what, report, remedy)


def warn_failed(what: str, report: CheckReport, remedy: str) -> None:
    """Warn that ``what`` failed its check; silent for a report that did not fail.

    Parameters
    ----------
    what : str
        The result and who made it, as a sentence starts with it.
    report : CheckReport
    remedy : str
        What to do about it, a sentence.

    Warns
    -----
    CheckWarning
    """
    if report.status != "failed":
        return
    warnings.warn(
        f"{what} failed a check, so it is not converged: {report.reasons()}. {remedy} "
        "check=False skips the check.",
        CheckWarning,
        stacklevel=2,
        skip_file_prefixes=USER_CALL_SKIP,
    )
