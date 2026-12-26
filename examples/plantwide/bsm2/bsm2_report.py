"""The tables of the BSM2 comparison, and the protocol's classes."""

from __future__ import annotations

from bsm2_comparison import GROUPS, SETTING_CASES, VARIANT_CASES

#: The protocol's agreement bands: relative to A, or in g N/m3.
RELATIVE, ABSOLUTE = 0.10, {"NH4": 1.0, "NO3": 1.0, "total N": 2.0}
#: What a run has to remove of a gap to explain it.
EXPLAINED = 2.0 / 3.0
#: Classed quantities: (group, name, unit).
CLASSED = (
    ("effluent", "COD", "g/m3"), ("effluent", "BOD5", "g/m3"), ("effluent", "TSS", "g/m3"),
    ("effluent", "NH4", "g N/m3"), ("effluent", "NO3", "g N/m3"),
    ("effluent", "total N", "g N/m3"), ("effluent", "quality index", "kg/d"),
    ("sludge", "sludge", "kg TSS/d"), ("digester", "methane", "kg CH4/d"),
    ("oxygen", None, "kg O2/d"),
)  # fmt: skip
REPORTED = (
    ("effluent", "TKN", "g N/m3"), ("sludge", "sludge COD", "kg/d"),
    ("sludge", "sludge N", "kg/d"), ("sludge", "reactor solids", "g TSS/m3"),
    ("sludge", "sludge age (reactors)", "d"), ("digester", "biogas", "m3/d"),
    ("digester", "CH4 pressure", "bar"), ("digester", "solids COD fed", "kg/d"),
    ("digester", "solids COD destroyed %", "%"), ("digester", "digester NH4", "g N/m3"),
    ("digester", "digester VFA", "g COD/m3"),
)  # fmt: skip


def value(record, group, name):
    """One figure of a record."""
    return record[group] if name is None else record[group][name]


def in_band(name, a, b):
    """Whether ``b`` agrees with ``a`` under the protocol's band for ``name``."""
    if name in ABSOLUTE:
        return abs(b - a) <= ABSOLUTE[name]
    return abs(b - a) <= RELATIVE * abs(a)


def classify(name, a, b, singles, combined):
    """A difference's class.

    Parameters
    ----------
    name : str
        The quantity, for its band.
    a, b : float
        Its value on A and on B.
    singles : dict
        Its value in each explaining run, by run.
    combined : float or None
        Its value with the four runs together.

    Returns
    -------
    tuple of (str, dict)
        The class, and the share of the gap each run removes (over 1 when it
        overshoots; negative when it widens the gap). A run that overshoots A by
        more than a third of the gap does not explain it.
    """
    gap = b - a
    shares = {k: (b - v) / gap if gap else 0.0 for k, v in singles.items()}
    if in_band(name, a, b):
        return "agreement", shares

    def explains(share):
        return abs(1.0 - share) <= 1.0 - EXPLAINED + 1e-12

    if any(map(explains, shares.values())):
        return "explained", shares
    if combined is not None and explains((b - combined) / gap):
        return "explained in combination", shares
    return "unexplained", shares


def table(header, rows):
    """Print a Markdown table."""
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(x if isinstance(x, str) else f"{x:.4g}" for x in row) + " |")


def _steady(load):
    a, b = load("A"), load("B")
    runs = {k: r for k in VARIANT_CASES if (r := load(k)) is not None}
    singles = [k for k in runs if k != "B_all_four"]
    print("\n## Steady state: classes\n")
    rows = []
    for group, name, unit in CLASSED:
        label = name or group
        va, vb = value(a, group, name), value(b, group, name)
        by_run = {k: value(runs[k], group, name) for k in singles}
        both = value(runs["B_all_four"], group, name) if "B_all_four" in runs else None
        verdict, shares = classify(label, va, vb, by_run, both)
        cells = [f"{by_run[k]:.4g} ({100 * shares[k]:.0f} %)" for k in singles]
        rows.append([f"{label}, {unit}", va, vb, f"{100 * (vb / va - 1):+.0f} %", *cells,
                     "-" if both is None else both, verdict])  # fmt: skip
    table(["", "A", "B", "B against A", *(k[2:] for k in singles), "all four", "class"], rows)
    settings = {k: r for k in SETTING_CASES if (r := load(k)) is not None}
    print("\n## Steady state: other figures and B's settings\n")
    rows = [
        [f"{n or g}, {u}", value(a, g, n), value(b, g, n)]
        + [value(r, g, n) for r in settings.values()]
        for g, n, u in (*CLASSED, *REPORTED)
    ]
    table(["", "A", "B", *settings], rows)


def _tanks(a, b):
    print("\n## Per tank, g/m3 (A / B)\n")
    names = list(dict.fromkeys([*a["tanks"]["tank1"], *b["tanks"]["tank1"]]))

    def cell(record, tank, name):
        x = record["tanks"][tank].get(name)
        return "-" if x is None else f"{x:.4g}"

    table(
        ["", *a["tanks"]],
        [[n, *(f"{cell(a, t, n)} / {cell(b, t, n)}" for t in a["tanks"])] for n in names],
    )


def _interfaces(record, label):
    print(f"\n## What crosses to and from the digester, {label}, kg/d\n")
    rows = []
    for way, row in record["interfaces"].items():
        for q in ("COD", "N"):
            r = row[q]
            share = f"{100 * r['lost'] / r['in']:.3g} %"
            rows.append([f"{way}: {q}", r["in"], r["out"], r["lost"], share])
        for k, change in row["relabelled"].items():
            total = row["COD" if k.endswith("COD") else "N"]["in"]
            rows.append([f"{way}: change in {k}", "", "", change, f"{100 * change / total:.3g} %"])
    table(["", "in", "out", "lost / changed", "of what crosses"], rows)


def _checks(load):
    print("\n## Solves and balances\n")
    rows = []
    for case in (c for group in GROUPS.values() for c in group):
        r = load(case)
        if r is None or "timing" in r:
            continue
        s, bal = r["solve"], r["balances"]
        rows.append([
            case, str(s.get("converged", "-")), str(s.get("iterations", "-")),
            f"{s['seconds']:.0f}", f"{bal['COD']['open']:.1e}", f"{bal['N']['open']:.1e}",
            f"{r['lowest state']:.1e}", "/".join(f"{x:.2f}" for x in r["digester"]["pH"]),
        ])  # fmt: skip
    table(["case", "converged", "iterations", "s (shared machine)", "COD open", "N open",
           "lowest state", "digester pH min/mean/max"], rows)  # fmt: skip


def _timing(load):
    records = [r for c in GROUPS["timing"] if (r := load(c)) is not None]
    if not records:
        return
    print("\n## Run times, s\n")
    rows = []
    for r in records:
        x = r["timing"]
        row = [r["case"].removesuffix("_timing"), str(x["states"]), x["right-hand side, ms"]]
        for k in ("steady state", "14 days", "14 days, tighter"):
            row += [x[k]["compile"], x[k]["run"]]
        steps = [f"{x[k]['accepted']} + {x[k]['rejected']}" for k in ("14 days", "14 days, tighter")]
        rows.append([*row, *steps, x["largest difference between the two"]])
    table(["", "states", "right-hand side, ms", "steady: compile", "steady: run",
           "14 d: compile", "14 d: run", "tighter: compile", "tighter: run",
           "steps (+ rejected)", "steps, tighter", "difference"], rows)  # fmt: skip


def _pairs(load, suffixes):
    for suffix in suffixes:
        a, b = load(f"A_{suffix}"), load(f"B_{suffix}")
        if a is None or b is None:
            continue
        print(f"\n## {suffix}\n")
        rows = []
        for g, n, u in (*CLASSED, *REPORTED):
            va, vb = value(a, g, n), value(b, g, n)
            rows.append([f"{n or g}, {u}", va, vb, f"{100 * (vb / va - 1):+.0f} %"])
        table(["", "A", "B", "B against A"], rows)
        if "periods" in a:
            print("\n### Every 14 days (A / B)\n")
            x, y = a["periods"], b["periods"]
            names = [k for k in x if k not in ("day", "T")]
            table(["day", "T, °C", *names], [
                [x["day"][i], x["T"][i], *(f"{x[k][i]:.4g} / {y[k][i]:.4g}" for k in names)]
                for i in range(len(x["day"]))
            ])  # fmt: skip
        _tanks(a, b)
        _interfaces(a, "A")


def report(load):
    """Print every table there are results for.

    Parameters
    ----------
    load : callable
        A case's record by name, or ``None``.
    """
    a, b = load("A"), load("B")
    if a is not None and b is not None:
        _steady(load)
        _tanks(a, b)
        _interfaces(a, "A")
        _interfaces(b, "B")
    for level in ("level_bio_p", "level_nitrite"):
        r = load(level)
        if r is not None:
            print(f"\n## {level}: effluent {r['effluent']}\n")
            _tanks(b, r)
    _pairs(load, ["dry", "rain", "storm", "year"])
    _timing(load)
    _checks(load)
