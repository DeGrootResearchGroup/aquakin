"""Random but valid flowsheets, each fixed by a seed, for tests of derivatives.

:func:`first_family` draws an activated sludge plant from the usual units: a
bypass, a delay, a primary clarifier, one to three reactors with or without
control, an internal recycle, a settler, disinfection, thickeners and storage
tanks. :func:`second_family` adds what it lacks: tables of the feed, membrane
tanks, digesters with their translators and dewatering, dosing, and sequencing
batch reactors. The inputs change early, late, once, by a ramp or repeatedly.

Not every seed can run: a scheduled flow may ask for more water than there is.
:func:`lowest_flow` finds those.
"""

from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path

import numpy as np

CONDITIONS = {"T": 293.15}
FEED = {
    "SI": 30.0,
    "SS": 69.5,
    "XI": 51.2,
    "XS": 202.32,
    "XB_H": 28.17,
    "SNH": 31.56,
    "SND": 6.95,
    "XND": 10.59,
    "SALK": 7.0,
}
PARTICULATES = ["XS", "XI", "XB_H", "XB_A", "XP", "XND"]
FLOW = 1000.0
LAWS = [
    "clip(120 + 40*([SNH] - 1), 0, 240)",
    "120*step(t - 6)",
    "240*step(0.3 - mod(t, 1))*step(t - 4)",
    "clip(200 - 60*[SO], 0, 240)",
    "100*step([SNH] - 3) + 20",
]


def input_signal(rng, base, low=0.3, high=2.5, amplitude=0.6):
    """How an input changes and its value: a number, or an expression of time."""
    kind = rng.choice(
        [
            "const",
            "late_step",
            "late_ramp",
            "early_ramp",
            "pulses",
            "sin",
            "late_pulses",
            "off_then_on",
        ]
    )
    other = base * float(rng.uniform(low, high))
    start = float(rng.uniform(3, 10.5))
    width = float(rng.uniform(0.05, 3))
    period = float(rng.uniform(0.5, 3))
    on = float(rng.uniform(0.1, 0.6)) * period
    swing = rng.uniform(0.1 * amplitude, amplitude)
    b, change = f"{base:.6g}", f"({other - base:.6g})"
    pulse = f"step({on:.4g} - mod(t, {period:.4g}))"
    late = f"step(t - {start:.4g})"
    return kind, {
        "const": base,
        "late_step": f"{b} + {change}*{late}",
        "late_ramp": f"{b} + {change}*clip((t - {start:.4g})/{width:.4g}, 0, 1)",
        "early_ramp": f"{b} + {change}*clip(t/{width:.4g}, 0, 1)",
        "pulses": f"{b} + {change}*{pulse}",
        "sin": f"{b}*(1 + {swing:.3g}*sin(2*pi*t))",
        "late_pulses": f"{b} + {change}*{late}*{pulse}",
        "off_then_on": f"{b}*{late}",
    }[kind]


def tank(volume, **settings):
    """A stirred tank with one inlet, ``in``."""
    return {
        "kind": "cstr",
        "model": "asm1",
        "volume": float(volume),
        "conditions": CONDITIONS,
        "input_port_names": ["in"],
        **settings,
    }


def flowsheet(units, connections, models=("asm1",)):
    """The spec of a plant of these units."""
    return {
        "format": 2,
        "options": {"time_unit": "d"},
        "models": {m: {"source": "shipped"} for m in models},
        "units": units,
        "connections": connections,
    }


class _Line:
    """A plant under construction: its units, and the stream to extend."""

    def __init__(self, rng):
        self.rng = rng
        self.units: dict = {}
        self.connections: list = []
        self.tags: list[str] = []
        self.here = "feed.out"
        self.returns: list[str] = []
        self.sludge: list[str] = []
        self.effluents: list[str] = []

    def chance(self, p):
        return bool(self.rng.random() < p)

    def uniform(self, low, high):
        return float(self.rng.uniform(low, high))

    def put(self, name, kind, port="in", **settings):
        """Add a unit at the end of the line."""
        self.units[name] = {"kind": kind, "model": "asm1", **settings}
        self.connections.append(f"{self.here} -> {name}.{port}")


def _feed(line):
    rng = line.rng
    kind, flow = input_signal(rng, FLOW)
    if kind == "off_then_on":
        kind, flow = "late_step", f"{FLOW} + {FLOW}*step(t - {rng.uniform(3, 9):.4g})"
    composition, changes = dict(FEED), "const"
    if line.chance(0.5):
        changes, composition["SNH"] = input_signal(rng, 31.56)
    if line.chance(0.3):
        composition["XS"] = input_signal(rng, 202.0)[1]
    if line.chance(0.2):
        composition["SNO"] = input_signal(rng, 5.0)[1]
    line.units["feed"] = {
        "kind": "influent",
        "model": "asm1",
        "Q": flow,
        "composition": composition,
    }
    line.tags += ["Q:" + kind, "C:" + changes]
    if line.chance(0.3):
        line.units["feed"]["T"] = input_signal(rng, 290.0, 0.98, 1.02, 0.02)[1]
        line.tags.append("feedT")


def _headworks(line):
    rng = line.rng
    if line.chance(0.25):
        line.put(
            "bp",
            "threshold_splitter",
            threshold=line.uniform(0.7, 1.8) * FLOW,
            threshold_port="over",
            remainder_port="main",
        )
        line.here = "bp.main"
        line.tags.append("bypass")
    if line.chance(0.3):
        tau = float(10 ** rng.uniform(-2, 0))
        line.put("dly", "delay", "inlet", initial_flow=FLOW, tau=tau, input_port="inlet")
        line.here = "dly.out"
        line.tags.append("delay")
    head = line.here  # what the mixer of the returns takes, once they are known
    line.here = "head.out"
    if line.chance(0.35):
        volume = line.uniform(50, 200)
        share = (
            line.uniform(0.005, 0.05)
            if line.chance(0.6)
            else f"0.01 + 0.03*step(t - {rng.uniform(3, 9):.3g})"
        )
        line.put(
            "prim",
            "primary_clarifier",
            volume=volume,
            input_port_names=["in"],
            f_PS=share,
            effluent_port="effluent",
            sludge_port="sludge",
        )
        line.here = "prim.effluent"
        line.sludge.append("prim.sludge")
        line.tags.append("primary")
    return head


def _controller(line, i, mode):
    """The controller, and any sensor, that sets the aeration of reactor ``i``."""
    rng, units = line.rng, line.units
    if mode == "pi":
        units[f"c{i}"] = {
            "kind": "pi_controller",
            "model": "asm1",
            "measured_species": str(rng.choice(["SO", "SNH"])),
            "setpoint": line.uniform(0.5, 3),
            "Kp": line.uniform(-40, 40),
            "Ti": float(10 ** rng.uniform(-2, 0)),
            "Tt": 0.05,
            "offset": line.uniform(0, 150),
            "out_min": 0.0,
            "out_max": float(rng.choice([120.0, 240.0])),
            "signal_name": f"k{i}",
            "input_port": "measured",
        }
        line.connections.append(f"r{i}.out -> c{i}.measured")
        line.tags.append("pi")
    elif mode == "law":
        law = str(rng.choice(LAWS))
        units[f"c{i}"] = {
            "kind": "expression_controller",
            "model": "asm1",
            "signal_name": f"k{i}",
            "law": law,
        }
        line.connections.append(f"r{i}.out -> c{i}.measured")
        line.tags.append("law:" + law[:18])
    elif mode == "sensorlaw":
        units[f"s{i}"] = {
            "kind": "sensor",
            "model": "asm1",
            "measured": str(rng.choice(["SNH", "SNO", "TSS"])),
            "signal_name": f"y{i}",
            "tau": float(10 ** rng.uniform(-2.5, -0.5)),
            "order": int(rng.integers(1, 4)),
        }
        line.connections.append(f"r{i}.out -> s{i}.measured")
        units[f"c{i}"] = {
            "kind": "expression_controller",
            "signal_name": f"k{i}",
            "law": f"clip(20 + 15*y{i}, 0, 200)",
        }
        line.tags.append("sensor")


def _reactors(line):
    rng = line.rng
    for i in range(1, int(rng.integers(1, 4)) + 1):
        settings = {
            "volume": line.uniform(150, 700),
            "conditions": CONDITIONS,
            "input_port_names": ["in"],
        }
        mode = rng.choice(["none", "kla", "kla", "pi", "law", "sensorlaw"])
        kind = "ifas" if line.chance(0.08) else "cstr"
        if mode == "kla":
            settings["aeration"] = {"kla": line.uniform(20, 240)}
        elif mode != "none":
            settings["aeration"] = {"kla_signal": f"k{i}"}
        if kind == "ifas":
            settings |= {
                "specific_surface_area": 500.0,
                "fill_fraction": 0.4,
                "biofilm_thickness": 2e-4,
                "n_layers": 2,
            }
            line.tags.append("ifas")
        line.put(f"r{i}", kind, **settings)
        line.here = f"r{i}.out"
        _controller(line, i, mode)


def _internal_recycle(line):
    rng = line.rng
    if not line.chance(0.45):
        return
    how = rng.choice(["ratio", "flow", "sched", "signal"])
    if how == "ratio":
        line.put("ir", "splitter", output_port_ratios={"back": 0.5, "fwd": 0.5})
    elif how == "signal":
        gain = 200 * rng.uniform(0.2, 2)
        line.units["cir"] = {
            "kind": "expression_controller",
            "model": "asm1",
            "signal_name": "qir",
            "law": f"clip({gain:.4g}*[SNO], 0, 2500)",
        }
        line.connections.append(f"{line.here} -> cir.measured")
        line.put(
            "ir",
            "setpoint_splitter",
            output_port_flows={},
            flow_signals={"back": "qir"},
            remainder_port="fwd",
        )
    else:
        flow = line.uniform(200, 2500) if how == "flow" else input_signal(rng, 900.0)[1]
        line.put("ir", "setpoint_splitter", output_port_flows={"back": flow}, remainder_port="fwd")
    line.here = "ir.fwd"
    line.returns.append("ir.back")
    line.tags.append("ir:" + how)


def _settler(line):
    rng = line.rng
    kind = rng.choice(["ideal", "takacs", "none"], p=[0.45, 0.4, 0.15])
    if kind == "none":
        return
    underflow = line.uniform(400, 900) if line.chance(0.6) else input_signal(rng, 600, 0.6, 1.4)[1]
    if kind == "ideal":
        settings = {"capture_efficiency": line.uniform(0.97, 0.999)}
        line.put("set", "ideal_clarifier", underflow_Q=underflow, **settings)
    else:
        settings = {"area": line.uniform(60, 150), "height": 4.0}
        settings |= {"n_layers": int(rng.integers(5, 9)), "feed_layer": 3}
        line.put("set", "clarifier", underflow_Q=underflow, **settings)
    line.units["set"] |= {
        "overflow_port": "over",
        "underflow_port": "under",
        "input_port": "in",
    }
    line.tags.append(kind + (":sched" if isinstance(underflow, str) else ""))
    line.here = "set.under"
    base = line.uniform(5, 60)
    changes, waste = ("const", base) if line.chance(0.4) else input_signal(rng, base)
    line.put("ras", "setpoint_splitter", output_port_flows={"waste": waste}, remainder_port="ras")
    line.returns.append("ras.ras")
    line.sludge.append("ras.waste")
    line.tags.append("W:" + changes)
    line.here = "set.over"


def _effluent(line):
    rng = line.rng
    if line.chance(0.25):
        if line.chance(0.5):
            dose = {"intensity": line.uniform(1, 20), "d10": 5.0}
            line.put("uv", "uv", volume=5.0, input_port="in", **dose)
            line.here = "uv.out"
            line.tags.append("uv")
        else:
            volume = line.uniform(5, 40)
            line.put(
                "cl", "chlorine_contact", volume=volume, dose=5.0, ct_per_log=10.0, input_port="in"
            )
            line.here = "cl.out"
            line.tags.append("chlorine")
    line.units["eff"] = tank(rng.uniform(20, 200), input_port_names=["a"])
    line.connections.append(f"{line.here} -> eff.a")
    if "bp" in line.units:
        line.units["eff"]["input_port_names"].append("b")
        line.connections.append("bp.over -> eff.b")


def _sludge_line(line, j, stream):
    rng = line.rng
    line.here = stream
    kind = rng.choice(["thick", "store", "tank", "thickstore"])
    if "thick" in kind:
        line.put(
            f"th{j}",
            "thickener",
            target_tss_percent=float(rng.choice([0.3, 1.0, 4.0, 7.0])),
            input_port="in",
            overflow_port="over",
            underflow_port="under",
        )
        (line.returns if line.chance(0.7) else line.effluents).append(f"th{j}.over")
        line.here = f"th{j}.under"
        line.tags.append("thick")
    if "store" in kind:
        line.put(
            f"st{j}",
            "storage",
            volume=line.uniform(20, 300),
            output_flow=line.uniform(0, 60),
            initial_fraction=line.uniform(0.15, 0.85),
            input_port="in",
        )
        store = line.units[f"st{j}"]
        line.tags.append("storage")
        if line.chance(0.4):
            store["level_setpoint"] = line.uniform(0.3, 0.7) * store["volume"]
            store["level_gain"] = line.uniform(50, 400)
        (line.returns if line.chance(0.5) else line.effluents).append(f"st{j}.bypass")
        (line.returns if line.chance(0.3) else line.effluents).append(f"st{j}.out")
        return
    line.put(
        f"d{j}",
        "cstr",
        volume=line.uniform(50, 500),
        conditions=CONDITIONS,
        input_port_names=["in"],
    )
    if line.chance(0.3):
        line.returns.append(f"d{j}.out")


def first_family(seed):
    """An activated sludge plant, and tags that say what is in it."""
    line = _Line(np.random.default_rng(seed))
    _feed(line)
    head = _headworks(line)
    _reactors(line)
    _internal_recycle(line)
    _settler(line)
    _effluent(line)
    for j, stream in enumerate(line.sludge):
        _sludge_line(line, j, stream)
    if line.effluents:
        ports = [f"i{k}" for k in range(len(line.effluents))]
        line.units["bin"] = tank(50.0, input_port_names=ports)
        line.connections += [f"{s} -> bin.i{k}" for k, s in enumerate(line.effluents)]
    ports = ["fresh"] + [f"b{k}" for k in range(len(line.returns))]
    line.units["head"] = {"kind": "mixer", "model": "asm1", "input_port_names": ports}
    line.connections.append(f"{head} -> head.fresh")
    line.connections += [f"{s} -> head.b{k}" for k, s in enumerate(line.returns)]
    return flowsheet(line.units, line.connections), line.tags


def _feed_table(seed, rng, tables: Path):
    """Write the feed as a table, with rows from an hour to a day apart."""
    tables.mkdir(parents=True, exist_ok=True)
    path = tables / f"{seed}.csv"
    t = np.arange(0, 25, float(rng.choice([1 / 24, 0.25, 1.0])))
    start = float(rng.choice([0, 6.0, 9.0]))

    def wave(amplitude):
        return 1 + amplitude * np.sin(2 * np.pi * t / float(rng.choice([1.0, 7.0]))) * (t >= start)

    columns = {"t": t, "Q": FLOW * wave(0.4) + (t > start + 2) * float(rng.choice([0, 800]))}
    for species, value in FEED.items():
        columns[species] = value * wave(0.3 if species in ("SNH", "XS", "SS") else 0)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))
    return {"kind": "influent", "model": "asm1", "series": str(path), "time_unit": "d"}


def _batch_reactor(rng):
    """A sequencing batch reactor, two tanks after it, and its feed."""
    mode = str(rng.choice(["batch", "storage", "continuous"]))
    period = float(rng.choice([0.25, 0.5, 1.0]))
    fill, react, settle, decant, idle = np.array([0.2, 0.4, 0.2, 0.15, 0.05]) * period
    volume = float(rng.uniform(400, 900))
    exchanged = float(rng.uniform(0.15, 0.4)) * volume
    react_kla = float(rng.uniform(60, 240))
    phases = [
        {"name": "fill", "duration": fill, "feed": True, "kla": float(rng.choice([0.0, 60.0]))},
        {"name": "react", "duration": react, "kla": react_kla},
        {"name": "settle", "duration": settle, "settle": True},
        {"name": "decant", "duration": decant, "decant": True},
        {"name": "idle", "duration": idle, **({"waste": True} if rng.random() < 0.5 else {})},
    ]
    rng.choice(["interface", "layered"])  # keeps the later draws of every seed
    changes, flow = input_signal(rng, exchanged / period, 0.5, 1.1)
    if changes == "off_then_on":
        changes, flow = "const", exchanged / period
    wastes = "waste" in phases[4]
    reactor = {
        "kind": "sbr",
        "model": "asm1",
        "conditions": CONDITIONS,
        "phases": phases,
        "full_volume": volume * 1.6,
        "feed_flow": None if mode == "continuous" else exchanged / fill,
        "decant_flow": exchanged / decant * 0.97,
        "settling": {"kind": "interface", "v_settle": 60.0, "area": 80.0, "remix_rate": 50.0},
        "particulate_species": PARTICULATES,
        "initial_fraction": 0.45,
        "feed": mode,
        "input_port": "feed",
        "output_port": "effluent",
    }
    if wastes:
        reactor["waste_flow"] = exchanged * 0.02 / idle
    if mode == "storage":
        reactor["storage_volume"] = 3 * exchanged
    if mode == "batch":
        changes = "cycle"
        flow = f"{exchanged / fill:.8g}*step({fill:.8g} - mod(t, {period:.8g}))"
    composition, feed_changes = dict(FEED), "const"
    if rng.random() < 0.6:
        feed_changes, composition["SNH"] = input_signal(rng, 31.56)
    feed = {"kind": "influent", "model": "asm1", "Q": flow, "composition": composition}
    units = {"feed": feed, "r1": reactor}
    units |= {"eff": tank(100, aeration={"kla": 60.0}), "pol": tank(80)}
    connections = ["feed.out -> r1.feed", "r1.effluent -> eff.in", "eff.out -> pol.in"]
    if wastes:
        units["slu"] = tank(50)
        connections.append("r1.waste -> slu.in")
    if mode == "storage":
        units["ov"] = tank(50)
        connections.append("r1.overflow -> ov.in")
    return flowsheet(units, connections), ["sbr", mode, "Q:" + changes, "C:" + feed_changes]


def _find(connections, matches: Callable[[str], bool]):
    return [n for n, c in enumerate(connections) if isinstance(c, str) and matches(c)]


def _add_membrane(units, rng):
    waste = units["set"]["underflow_Q"]
    units["set"] = {
        "kind": "mbr",
        "model": "asm1",
        "volume": float(rng.uniform(100, 400)),
        "conditions": CONDITIONS,
        "aeration": {"kla": 100.0},
        "waste_flow": 600.0 if isinstance(waste, str) else waste,
        "rejection": 0.999,
        "particulate_species": PARTICULATES,
        "membrane_area": 3000.0,
        "fouling_rate": 1e-3 if rng.random() < 0.5 else 0.0,
        "fouling_relax": 0.1,
        "input_port": "in",
        "permeate_port": "over",
        "waste_port": "under",
    }


def _add_digester(spec, name, rng):
    """Turn the sludge tank ``name`` into a digester with dewatering after it."""
    units, connections = spec["units"], spec["connections"]
    units[name] = {
        "kind": "digester",
        "model": "adm1",
        "volume": float(rng.uniform(300, 1500)),
        "input_port_names": ["in"],
        "conditions": {"T": 308.15},
        "gas_species": ["S_gas_h2", "S_gas_ch4", "S_gas_co2"],
        "output_port": "out",
    }
    spec["models"]["adm1"] = {"source": "shipped"}
    (inlet,) = _find(connections, lambda c: c.endswith(f"-> {name}.in"))
    connections[inlet] = {
        "from": connections[inlet].split(" -> ")[0],
        "to": f"{name}.in",
        "translator": {"kind": "asm1_to_adm1"},
    }
    units["w" + name] = {
        "kind": "thickener",
        "model": "asm1",
        "target_tss_percent": float(rng.choice([2.0, 28.0])),
        "input_port": "in",
        "overflow_port": "over",
        "underflow_port": "under",
    }
    returns = _find(connections, lambda c: c.startswith(f"{name}.out ->"))
    connections.append(
        {"from": f"{name}.out", "to": f"w{name}.in", "translator": {"kind": "adm1_to_asm1"}}
    )
    for n in returns:
        connections[n] = connections[n].replace(f"{name}.out", f"w{name}.over")


def _add_dosing(spec, rng):
    """Dose carbon ahead of the first reactor, at a fixed flow or under control."""
    connections = spec["connections"]
    (inlet,) = _find(connections, lambda c: c.endswith("-> r1.in"))
    source = connections[inlet].split(" -> ")[0]
    reagent = {"model": "asm1", "label": "carbon", "composition": {"SS": 4e5}}
    dose = {"kind": "dosing", "reagent": reagent, "input_port": "in", "output_port": "out"}
    # Both draws are made in this order for every seed, whichever is used.
    fixed = {"flow": float(rng.uniform(0.02, 0.3))} if rng.random() < 0.4 else None
    dose |= fixed or {
        "setpoint": float(rng.uniform(0.5, 4)),
        "measured_species": "SNO",
        "sensor": "r1.out",
        "Kp": -0.05,
        "Ti": 0.05,
        "flow_offset": 0.1,
        "flow_max": 0.5,
    }
    spec["units"]["dose"] = dose
    connections[inlet] = f"{source} -> dose.in"
    connections.append("dose.out -> r1.in")
    return "dose:flow" if fixed else "dose:ctl"


def second_family(seed, tables: Path):
    """A plant with the units and inputs :func:`first_family` lacks.

    ``tables`` is the directory for the feed's CSV table, when it has one.
    """
    rng = np.random.default_rng(seed + 5000)
    if rng.random() < 0.25:
        return _batch_reactor(rng)
    spec, tags = first_family(seed + 100000)
    units = spec["units"]
    if rng.random() < 0.4:
        units["feed"] = _feed_table(seed, rng, tables)
        tags = [x for x in tags if not x.startswith(("Q:", "C:", "feedT"))] + ["table"]
    if units.get("set", {}).get("kind") == "ideal_clarifier" and rng.random() < 0.6:
        _add_membrane(units, rng)
        tags.append("mbr")
    for name in [k for k in units if k[0] == "d" and k[1:].isdigit()]:
        if rng.random() < 0.7:
            _add_digester(spec, name, rng)
            tags.append("digester")
    if rng.random() < 0.3:
        tags.append(_add_dosing(spec, rng))
    return spec, tags


def make(family, seed, tables: Path):
    """The plant of ``family`` (1 or 2) and ``seed``: its spec and tags."""
    return first_family(seed) if family == 1 else second_family(seed, tables)


def lowest_flow(plant, days=14.0, n=29):
    """The lowest flow of any stream over the first ``days``: negative when the
    schedules ask for more water than arrives, so that the plant cannot run."""
    state = plant._split_state(plant.initial_state())
    params = plant.default_parameters()
    return min(
        float(flow)
        for t in np.linspace(0, days, n)
        for flow in plant._recycle._resolve_flows(np.asarray(t), params, state).values()
    )
