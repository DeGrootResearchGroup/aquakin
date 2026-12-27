"""The plant a flowsheet study runs: its flowsheet, with any influent the study
feeds from a table of its own (``influents:``).

A study's ``influents`` setting names influent units of its flowsheet, each
with a table in the study folder (``t``, ``Q``, optionally ``T`` and the
model's species, as an influent ``series`` table reads). The flowsheet is left
as it is: the study builds its plant from a copy of the spec in which each
named influent reads its table in place of the feed the flowsheet gives it,
whatever clock or measurements that feed was written with: a study's table is
on the plant's clock.
Every module that builds a study's plant does so through :class:`StudyPlant`,
so a run, a rebuilt run and an evaluation of it all see the same plant.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from aquakin.study.common import StudyError
from aquakin.study.older_snapshot import explaining_older_snapshot

__all__ = ["StudyPlant"]

#: The settings of an influent unit that give its feed, all replaced by a table:
#: its clock (``time_unit``), laboratory measurements (``lab``, ``fractions``)
#: and the named numbers its expressions read (``constants``) too, so a study's table is on the plant's clock (owner's decision on #1335)
#: and replaces a feed given as measurements.
_FEED = (
    "Q",
    "T",
    "composition",
    "constants",
    "units",
    "series",
    "time_unit",
    "lab",
    "fractions",
)


@dataclass(frozen=True)
class StudyPlant:
    """The plant a flowsheet study runs.

    Attributes
    ----------
    flowsheet : pathlib.Path
        The flowsheet file (the snapshot's when the study is frozen).
    influents : dict of str to pathlib.Path
        Each influent unit the study feeds from its own table, and that
        table's path; empty for a study that keeps the flowsheet's feeds.
    """

    flowsheet: Path
    influents: dict[str, Path] = field(default_factory=dict)

    def spec(self) -> dict | Path:
        """The spec the plant is built from: the flowsheet file itself, or a
        copy of it whose named influents read the study's tables.

        Raises
        ------
        StudyError
            If a named unit is not in the flowsheet, or is not an influent.
        """
        if not self.influents:
            return self.flowsheet
        from aquakin.plant.spec import load_spec_file

        spec = load_spec_file(self.flowsheet)
        units = spec.get("units") or {}
        feeds = sorted(n for n, u in units.items() if (u or {}).get("kind") == "influent")
        for name, table in self.influents.items():
            if name not in feeds:
                what = "is not an influent" if name in units else "is not a unit of it"
                raise StudyError(
                    f"influents: {name!r} {what}; the flowsheet's influents are "
                    f"{', '.join(feeds) or 'none'}"
                )
            settings = {k: v for k, v in units[name].items() if k not in _FEED}
            units[name] = {**settings, "series": str(table)}
        return spec

    def build(self):
        """Build the plant.

        Returns
        -------
        Plant
        """
        from aquakin.plant import Plant

        with explaining_older_snapshot(self.flowsheet.parent):
            return Plant.from_spec(self.spec(), base_dir=self.flowsheet.parent)
