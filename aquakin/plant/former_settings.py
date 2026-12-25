"""Read the interface settings earlier releases saved in a flowsheet file.

Up to aquakin 0.6.0 the ASM1-ADM1 interfaces took five nitrogen contents as
settings of their own, and every saved flowsheet that links the two models
names all five. The interfaces now read them from the connected models'
parameters. A saved value equal to what the interface reads describes the same
plant, so it is dropped as the file is read; a different one is refused, since
dropping it would change the plant's results without a word.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from aquakin.plant.interfaces import FORMER_NITROGEN_SETTINGS, nitrogen_contents

#: Relative difference within which a saved value is the one the interface
#: reads. The settings were saved as ``0.0376`` g N/g COD, say, and ADM1 holds
#: the same content as ``0.00268571`` kmol N/kg COD, rounded to six digits.
_RTOL = 1e-5


def names_former_settings(connections: list) -> bool:
    """Whether any connection of a spec names a former interface setting."""
    return any(_former_of(entry) for entry in connections)


def _former_of(entry) -> dict:
    """The former settings a spec's connection names, with their saved values."""
    translator = None if isinstance(entry, str) else entry.translator
    if not translator:
        return {}
    fields = FORMER_NITROGEN_SETTINGS.get(str(translator.get("kind")), {})
    return {name: translator[name] for name in fields if name in translator}


def without_former_settings(connections: list, model_of: Callable[[str], tuple | None]) -> list:
    """
    The connections of a spec with the former interface settings left out.

    Parameters
    ----------
    connections : list
        The ``connections`` of a validated spec: each a string, or an object
        with ``source``, ``to`` and ``translator``.
    model_of : callable
        ``model_of(endpoint)``: the model of the unit an endpoint names and its
        parameter vector in the plant, or ``None`` if the spec does not say.

    Returns
    -------
    list
        The connections, those that name a former setting copied without it. One
        whose models are not known is left as it is, for the reader to refuse.

    Raises
    ------
    ValueError
        If a saved value differs from the one the interface now reads.
    """
    out = []
    for i, entry in enumerate(connections):
        former = _former_of(entry)
        source = model_of(entry.source) if former else None
        target = model_of(entry.to) if former else None
        if source is None or target is None:
            out.append(entry)
            continue
        translator = entry.translator
        _check_equal(former, translator["kind"], source, target, f"connections[{i}]")
        kept = {k: v for k, v in translator.items() if k not in former}
        out.append(entry.model_copy(update={"translator": kept}))
    return out


def _check_equal(former: dict, kind: str, source: tuple, target: tuple, where: str) -> None:
    """Refuse the settings whose saved value is not the one the interface reads."""
    contents = nitrogen_contents(kind, source, target)
    differing = []
    for name, saved in former.items():
        field, parameter = FORMER_NITROGEN_SETTINGS[kind][name]
        now = float(getattr(contents, field))
        number = isinstance(saved, (int, float)) and not isinstance(saved, bool)
        if not number or not math.isclose(saved, now, rel_tol=_RTOL):
            differing.append(f"'{name}' is {saved!r} here and {now:g} in the models ({parameter})")
    if differing:
        raise ValueError(
            f"{where}: {'; '.join(differing)}. The ASM1 <-> ADM1 interfaces no longer take "
            "these as settings: they read the nitrogen contents, in g N per g COD, from the "
            "connected models' parameters. To keep a value, set that parameter; then delete "
            "the setting from the spec."
        )
