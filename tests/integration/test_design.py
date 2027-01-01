"""Activated-sludge design-layer tests.

Two layers: the forward sizing (:func:`size_activated_sludge`) and the Takacs
``solids_mass`` accessor are fast pure-Python / no-solve tests in the PR gate;
the achieved-metric post-processor (:func:`sludge_metrics` / ``plant.sludge_age``)
is checked against hand computations on solutions built at known states, with
real BSM1 / BSM2 solves (``slow``) only where the plant's response is the point.
"""

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import SludgeMetrics, size_activated_sludge, sludge_metrics
from aquakin.plant import Aeration, CSTRUnit, Plant
from aquakin.plant.bsm import bsm1_warm_start, build_bsm1
from aquakin.plant.bsm.bsm1 import BSM1_Q_AVG
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.mixer import RatioSplitter
from aquakin.plant.takacs import TakacsClarifier
from tests.conftest import TSS_FACTOR_PARAMS
from tests.helpers import held_solution

# ----- Forward sizing (fast, no solve) ------------------------------------


def test_volume_from_hrt_and_wastage_from_srt():
    """V = Q*HRT and (mixed-liquor) Qw = V/SRT."""
    s = size_activated_sludge(SRT=10.0, HRT_h=8.0, Q=18446.0)
    assert s.volume == pytest.approx(18446.0 * 8.0 / 24.0)
    assert s.wastage_flow == pytest.approx(s.volume / 10.0)
    assert pytest.approx(8.0 / 24.0) == s.HRT
    assert s.tank_volumes == (s.volume,)


def test_hrt_days_equivalent_to_hours():
    a = size_activated_sludge(SRT=12.0, HRT=0.5, Q=1000.0)
    b = size_activated_sludge(SRT=12.0, HRT_h=12.0, Q=1000.0)
    assert a.volume == pytest.approx(b.volume)


def test_tank_split_equal_and_fractional():
    eq = size_activated_sludge(SRT=10.0, HRT_h=8.0, Q=18446.0, n_tanks=5)
    assert len(eq.tank_volumes) == 5
    assert sum(eq.tank_volumes) == pytest.approx(eq.volume)
    assert all(v == pytest.approx(eq.volume / 5) for v in eq.tank_volumes)

    frac = size_activated_sludge(
        SRT=10.0, HRT_h=8.0, Q=18446.0, volume_fractions=[0.1, 0.1, 0.267, 0.267, 0.266]
    )
    assert sum(frac.tank_volumes) == pytest.approx(frac.volume)
    assert frac.tank_volumes[0] == pytest.approx(0.1 * frac.volume)


def test_underflow_wasting_uses_thickening_ratio():
    ml = size_activated_sludge(SRT=10.0, HRT_h=8.0, Q=18446.0)
    uf = size_activated_sludge(
        SRT=10.0, HRT_h=8.0, Q=18446.0, wastage_from="underflow", thickening_ratio=2.0
    )
    # Underflow wasting wastes from a 2x-concentrated stream, so half the flow.
    assert uf.wastage_flow == pytest.approx(ml.wastage_flow / 2.0)


def test_recycle_flows_from_ratios():
    s = size_activated_sludge(
        SRT=10.0, HRT_h=8.0, Q=18446.0, internal_recycle_ratio=3.0, ras_ratio=1.0
    )
    assert s.internal_recycle_flow == pytest.approx(3.0 * 18446.0)
    assert s.ras_flow == pytest.approx(18446.0)


def test_a_sizing_carries_its_targets_and_its_summary_the_hours():
    """8 h of 18 000 m3/d is 6000 m3, wasted at 600 m3/d for 10 d: the target
    age is kept, a ratio not given is 1, and the summary's hours are hours."""
    s = size_activated_sludge(SRT=10.0, HRT_h=8.0, Q=18000.0)
    assert (s.SRT, s.thickening_ratio, s.tank_volumes) == (10.0, 1.0, (6000.0,))
    under = size_activated_sludge(SRT=10.0, HRT_h=8.0, Q=18000.0, wastage_from="underflow")
    assert under.wastage_flow == pytest.approx(600.0, rel=1e-12)
    two = size_activated_sludge(SRT=0.5, HRT_h=8.0, Q=0.5, n_tanks=2)
    assert two.tank_volumes == pytest.approx((1.0 / 12.0, 1.0 / 12.0), rel=1e-12)
    text = s.summary()
    assert "HRT               =       8.00  h  (0.333 d)" in text
    assert "tank volumes" not in text and "tank volumes" in two.summary()


def test_sizing_summary_is_a_string():
    s = size_activated_sludge(SRT=10.0, HRT_h=8.0, Q=18446.0, n_tanks=5)
    assert "SRT" in s.summary() and "wastage" in s.summary()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (dict(SRT=-1.0, HRT_h=8.0, Q=18446.0), "SRT must be > 0"),
        (dict(SRT=10.0, HRT_h=8.0, Q=-1.0), "Q must be > 0"),
        (dict(SRT=10.0, HRT=0.0, Q=18446.0), "HRT must be > 0"),  # HRT not > 0
        (dict(SRT=10.0, Q=18446.0), "Supply exactly one of HRT"),  # no HRT
        (dict(SRT=10.0, HRT=0.3, HRT_h=8.0, Q=18446.0), "Supply exactly one of HRT"),  # both HRT
        (dict(SRT=10.0, HRT_h=8.0, Q=18446.0, wastage_from="bogus"),
         "wastage_from must be 'mixed_liquor' or 'underflow'"),
        (dict(SRT=10.0, HRT_h=8.0, Q=18446.0, wastage_from="underflow", thickening_ratio=0.0),
         "thickening_ratio must be > 0"),
        (dict(SRT=10.0, HRT_h=8.0, Q=18446.0, volume_fractions=[0.5, 0.4]),  # !=1
         "volume_fractions must sum to 1"),
        (dict(SRT=10.0, HRT_h=8.0, Q=18446.0, volume_fractions=[0.5, -0.5, 1.0]),
         "volume_fractions must all be > 0"),
    ],
)
def test_sizing_validation_errors(kwargs, message):
    with pytest.raises(ValueError, match=message):
        size_activated_sludge(**kwargs)


# ----- Takacs clarifier solids inventory (fast, no plant solve) -----------


def test_takacs_solids_mass():
    """solids_mass = sum over layers of TSS_layer * layer_volume."""
    from aquakin.plant.takacs import TakacsClarifier

    asm1 = aquakin.load_model("asm1")
    clar = TakacsClarifier(name="c", model=asm1, area=1500.0, height=4.0, underflow_Q=18831.0)
    state = clar.initial_state()
    mass = float(clar.solids_mass(state))
    # Independent recomputation from the layered TSS.
    layered = state.reshape((clar.n_layers, clar._n_part))
    tss = jnp.sum(layered * clar._factors_arr[None, :], axis=1)
    layer_vol = clar.area * clar.height / clar.n_layers
    assert mass == pytest.approx(float(jnp.sum(tss) * layer_vol))
    assert mass > 0.0


def test_reactor_autodetection_finds_as_reactors_not_digester():
    """The AS-reactor auto-detection (used by sludge_metrics / plant.sludge_age
    and by the warm-start) must find the activated-sludge CSTRs and exclude the
    digester. This is a no-solve guard for the detection logic, which otherwise
    is only exercised by the slow plant-solve tests -- so a change to how a CSTR
    advertises its aeration (the field the detection keys on) would slip the fast
    gate. Both call sites share the discriminator and must agree."""
    from aquakin.plant.bsm import build_bsm2
    from aquakin.plant.bsm.warmstart import _as_reactor_names
    from aquakin.plant.design import _reactor_units

    bsm1 = build_bsm1()
    expected = ["tank1", "tank2", "tank3", "tank4", "tank5"]
    assert _reactor_units(bsm1, None) == expected
    assert _as_reactor_names(bsm1) == expected

    bsm2 = build_bsm2()
    # Same five AS reactors; the ADM1 digester (volumed but not a CSTR) is out.
    assert _reactor_units(bsm2, None) == expected
    assert _as_reactor_names(bsm2) == expected
    assert "digester" not in _reactor_units(bsm2, None)


def test_srt_ports_resolve_to_activated_sludge_losses():
    """The SRT solids losses are the secondary-clarifier overflow and the
    clarifier-underflow wastage, not the BSM2 dewatering cake (which also holds
    primary and digested solids, understating the SRT) nor a bypass-combined
    final effluent (whose bypass solids never entered the AS system)."""
    from aquakin.plant import build_a2o
    from aquakin.plant.bsm import build_bsm2
    from aquakin.plant.bsm.bsm2 import InfluentBypass
    from aquakin.plant.design import _srt_ports

    assert _srt_ports(build_bsm1()) == ("clarifier.overflow", "underflow_split.waste")
    assert _srt_ports(build_a2o()) == ("clarifier.overflow", "underflow_split.waste")
    assert _srt_ports(build_bsm2()) == ("settler.overflow", "underflow_split.waste")
    bypassed = build_bsm2(bypass=InfluentBypass())
    assert bypassed.effluent_endpoint == "effluent_mix.out"
    assert _srt_ports(bypassed) == ("settler.overflow", "underflow_split.waste")
    # Explicit ports still win.
    assert _srt_ports(bypassed, "effluent_mix.out", "dewatering.underflow") == (
        "effluent_mix.out",
        "dewatering.underflow",
    )


def test_srt_ports_prefer_recorded_endpoints_over_unit_names():
    """A custom plant whose *primary* clarifier is named ``settler``: the SRT
    losses are its recorded final effluent and registered wastage, not the
    primary overflow that the name fallback would pick (issue #630)."""
    from aquakin.plant import Plant
    from aquakin.plant.clarifier import IdealClarifier
    from aquakin.plant.design import _srt_ports

    asm1 = aquakin.load_model("asm1")
    plant = Plant("custom", time_unit="d")
    plant.add_unit(IdealClarifier(name="settler", model=asm1, underflow_Q=100.0))
    plant.add_unit(IdealClarifier(name="final", model=asm1, underflow_Q=100.0))
    # Without a record the name fallback still applies.
    assert _srt_ports(plant, waste_port="final.underflow")[0] == "settler.overflow"
    with pytest.raises(ValueError, match="wastage"):
        _srt_ports(plant)
    plant.effluent_endpoint = "final.overflow"
    plant.register_stream("wastage", "final.underflow")
    assert _srt_ports(plant) == ("final.overflow", "final.underflow")


_CLARIFIER = {"a": "clarifier", "b": "clar_b"}


def _trains(asm1, *, trains=("a", "b"), bypass=False):
    """Parallel asm1 trains (a tank, an ideal clarifier, a RAS / wastage split
    each) whose overflows, and optionally a share of the raw feed bypassing
    them, join in ``effmix``, the recorded final effluent; the wastages join
    in ``wmix``, the registered wastage. Train ``a``'s clarifier is named
    ``clarifier``, a name the port's fallback knows."""
    from aquakin.plant import MixerUnit, Plant, RatioSplitter, SetpointSplitter
    from aquakin.plant.clarifier import IdealClarifier

    plant = Plant("trains", time_unit="d")
    share = {x: (0.8 if bypass else 1.0) / len(trains) for x in trains}
    plant.add_unit(RatioSplitter("split", asm1, {**share, **({"by": 0.2} if bypass else {})}))
    mixed = [*trains, *(["by"] if bypass else [])]
    plant.add_unit(MixerUnit("effmix", mixed, asm1))
    plant.add_unit(MixerUnit("wmix", list(trains), asm1))
    for x in trains:
        clar = _CLARIFIER[x]
        plant.add_unit(aquakin.CSTRUnit(f"aer_{x}", asm1, volume=1000.0, input_port_names=["feed", "ras"],
                                        conditions={"T": 288.15}, aeration=aquakin.Aeration(kla=200.0)))  # fmt: skip
        plant.add_unit(IdealClarifier(clar, asm1, underflow_Q=1400.0))
        plant.add_unit(SetpointSplitter(f"ras_{x}", asm1, {"ras": 1350.0}, remainder_port="waste"))
        for a, b in ((f"split.{x}", f"aer_{x}.feed"), (f"aer_{x}", clar), (f"{clar}.underflow", f"ras_{x}"),
                     (f"ras_{x}.ras", f"aer_{x}.ras"), (f"{clar}.overflow", f"effmix.{x}"),
                     (f"ras_{x}.waste", f"wmix.{x}")):  # fmt: skip
            plant.connect(a, b)
    if bypass:
        plant.connect("split.by", "effmix.by")
    feed = dict(SI=30.0, SS=70.0, XI=50.0, XS=200.0, XB_H=30.0, SNH=30.0, SND=7.0, XND=10.0, SALK=7.0)
    plant.add_influent("feed", InfluentSeries.constant(asm1, Q=3000.0, **feed), to="split")
    plant.effluent_endpoint = "effmix.out"
    plant.register_stream("effluent", "effmix.out")
    plant.register_stream("wastage", "wmix.out")
    return plant


def test_the_sludge_age_takes_joined_trains_whole_and_leaves_a_bypass_out(asm1):
    """The activated sludge leaving in the effluent (#2001, #2014): two
    parallel trains' joined overflow is all activated sludge, so the joined
    outlet is it (not one train's clarifier, which the name fallback once
    took); a raw-feed bypass rejoining one train's overflow is not, so that
    overflow is; and two trains joined with a bypass in one mixer have no
    single port that separates them, which is refused with what to do."""
    from aquakin.plant.design import _srt_ports

    assert _srt_ports(_trains(asm1)) == ("effmix.out", "wmix.out")
    bypassed = _trains(asm1, trains=("a",), bypass=True)
    assert _srt_ports(bypassed) == ("clarifier.overflow", "wmix.out")
    from aquakin.plant.design import activated_sludge_effluent

    assert activated_sludge_effluent(bypassed, "clarifier.overflow") == "clarifier.overflow"
    with pytest.raises(ValueError, match="no single port separates; name the clarified effluent as effluent_port="):
        _srt_ports(_trains(asm1, bypass=True))
    # A port named by the caller keeps its meaning.
    assert _srt_ports(bypassed, effluent_port="effmix.out")[0] == "effmix.out"


def test_the_traced_effluent_stops_at_a_unit_with_a_state_and_refuses_a_mixed_inlet(asm1):
    """Tracing the effluent back stops at the first unit with a state of its
    own that is not a secondary clarifier: raw sewage settled in a primary
    clarifier before it joins the treated effluent is untreated, so the treated inlet is the
    activated-sludge effluent. An inlet that already mixes treated and
    untreated streams (the joined trains with a bypass) has no single port
    to stand for it, which is refused; ``evaluate`` notes it and reports no
    sludge age rather than stopping."""
    from aquakin.plant import MixerUnit
    from aquakin.plant.design import activated_sludge_effluent
    from aquakin.plant.primary_clarifier import PrimaryClarifier
    from aquakin.plant.results import PlantSolution

    held = _trains(asm1, trains=("a",))
    held.add_unit(MixerUnit("final", ["treated", "held"], asm1))
    held.add_unit(PrimaryClarifier("primary", asm1, volume=500.0))
    held.add_influent("raw", InfluentSeries.constant(asm1, Q=100.0, SS=70.0, XS=200.0), to="primary")
    held.connect("effmix.out", "final.treated")
    held.connect("primary.effluent", "final.held")
    assert activated_sludge_effluent(held, "final.out") == "effmix.out"

    behind = _trains(asm1, trains=("a",), bypass=True)
    behind.add_unit(MixerUnit("final", ["all"], asm1))
    behind.connect("effmix.out", "final.all")
    # A mixer after the bypass's: the one it mixes is traced on to its inlets.
    assert activated_sludge_effluent(behind, "final.out") == "clarifier.overflow"

    mixed = _trains(asm1, bypass=True)
    mixed.add_unit(MixerUnit("final", ["all"], asm1))
    mixed.connect("effmix.out", "final.all")
    # Traced back to the mixer that mixes them, which is named.
    with pytest.raises(ValueError, match=r"'effmix\.out' mixes activated sludge with untreated streams"):
        activated_sludge_effluent(mixed, "final.out")

    plant = _trains(asm1, bypass=True)
    y0 = plant.initial_state()
    sol = PlantSolution(t=jnp.asarray([0.0, 1.0]), state=jnp.stack([y0, y0]), plant=plant, params=plant.default_parameters())
    ev = plant.evaluate(sol)
    assert "SRT" not in ev.sludge
    assert any(n.startswith("sludge: the effluent 'effmix.out' mixes activated sludge") for n in ev.notes)


@pytest.mark.parametrize("trains, bypass", [(("a", "b"), False), (("a",), True)])
def test_evaluate_and_sludge_metrics_agree_with_the_sludge_age_by_hand(asm1, trains, bypass):
    """At a steady state, the sludge age both report is the tanks' solids over
    the solids leaving in the clarifiers' overflow and the wastage, worked from
    the states and flows (asm1's TSS: 0.75 of the particulate COD). The bypass
    once made ``evaluate`` count the raw feed's solids as lost sludge."""
    plant = _trains(asm1, trains=trains, bypass=bypass)
    sol = plant.solve(t_span=(0.0, 1.0), t_eval=jnp.linspace(0.0, 1.0, 3), y0=plant.steady_state().state)
    tss = np.array([0.75 if s in ("XI", "XS", "XB_H", "XB_A", "XP") else 0.0 for s in asm1.species])

    def solids_flow(endpoint):
        stream = plant.stream(sol, endpoint)
        return float(stream.Q[-1]) * float(np.asarray(stream.C)[-1] @ tss)

    held = sum(float(np.asarray(sol.unit_state(f"aer_{x}"))[-1] @ tss) * 1000.0 for x in trains)
    leaving = sum(solids_flow(f"{_CLARIFIER[x]}.overflow") + solids_flow(f"ras_{x}.waste") for x in trains)
    # The figures are means over a solve that holds the steady state to the
    # solver's tolerance, the hand values the last save's: rel 1e-6 covers it.
    assert pytest.approx(held / leaving, rel=1e-6) == sludge_metrics(plant, sol).SRT
    assert plant.evaluate(sol).sludge["SRT"] == pytest.approx(held / leaving, rel=1e-6)


def _solids_flow(plant, sol, endpoint, model):
    """The solids (g/d) in a stream at the last saved time, by hand."""
    stream = plant.stream(sol, endpoint)
    return float(stream.Q[-1]) * float(_tss_by_hand(stream.C, model)[-1])


def _polishing_tank(asm1, name="polish", ports=("in",)):
    return CSTRUnit(name, asm1, 500.0, list(ports), conditions={"T": 288.15}, aeration=Aeration(kla=50.0))


def _follow(plant, *units, port="out"):
    """``units`` in series after the plant's effluent, the last one's ``port``
    the new effluent."""
    for unit in units:
        plant.add_unit(unit)
        plant.connect(plant.effluent_endpoint, unit.name if len(unit.input_ports) == 1 else f"{unit.name}.{unit.input_ports[0]}")
        plant.effluent_endpoint = f"{unit.name}.{port if port in unit.output_ports else unit.output_ports[0]}"
    plant.register_stream("effluent", plant.effluent_endpoint)
    return plant


def _raw_into(plant, asm1, dest):
    plant.add_influent("raw", InfluentSeries.constant(asm1, Q=500.0, XI=50.0, XS=200.0), to=dest)
    return plant


def _after_the_clarifier(asm1, layout):
    """One train with raw sewage rejoining its clarified effluent, and what
    ``layout`` names on the way out."""
    from aquakin.plant import HydraulicDelayUnit, MixerUnit, StorageTank

    pipe = HydraulicDelayUnit("pipe", asm1, tau=0.05)
    tank = _polishing_tank(asm1)
    bypassed = _trains(asm1, trains=("a",), bypass=True)
    if layout == "tank":
        return _follow(bypassed, tank)
    if layout == "pipe":
        return _follow(bypassed, pipe)
    if layout == "tank, tank and pipe":
        return _follow(bypassed, tank, _polishing_tank(asm1, "second"), pipe)
    if layout == "tank and a reuse split":
        return _follow(bypassed, tank, RatioSplitter("reuse", asm1, {"river": 0.7, "reused": 0.3}))
    if layout == "tertiary settler":
        tertiary = TakacsClarifier("tertiary", asm1, area=300.0, height=3.0, underflow_Q=50.0)
        return _follow(bypassed, tertiary, port="overflow")
    if layout == "storage tank with an overflow":
        plant = _follow(bypassed, StorageTank("store", asm1, volume=500.0, output_flow=2500.0))
        plant.add_unit(MixerUnit("final", ["a", "b"], asm1))
        plant.connect("store.out", "final.a")
        plant.connect("store.bypass", "final.b")
        plant.effluent_endpoint = "final.out"
        plant.register_stream("effluent", "final.out")
        return plant
    treated = _trains(asm1, trains=("a",))
    if layout == "tank before the raw sewage joins":
        return _raw_into(_follow(treated, tank, MixerUnit("final", ["x", "raw"], asm1)), asm1, "final.raw")
    if layout == "pipe before the raw sewage joins":
        return _raw_into(_follow(treated, pipe, MixerUnit("final", ["x", "raw"], asm1)), asm1, "final.raw")
    assert layout == "tank the raw sewage enters"
    return _raw_into(_follow(treated, _polishing_tank(asm1, ports=("x", "raw"))), asm1, "polish.raw")


@pytest.mark.parametrize("layout", [
    "tank", "pipe", "tank, tank and pipe", "tank and a reuse split", "tertiary settler",
    "storage tank with an overflow", "tank before the raw sewage joins",
    "pipe before the raw sewage joins", "tank the raw sewage enters",
])  # fmt: skip
def test_what_follows_the_clarifier_does_not_change_the_sludge_age(asm1, layout):
    """The sludge age is the aeration tank's solids over those leaving in its
    clarifier's overflow and the wastage, by hand, whatever the clarified water
    then passes and wherever raw sewage joins it (#2168). The unit's outlet,
    with the raw sewage's solids, was taken for the effluent, and a polishing
    tank for an activated-sludge reactor."""
    plant = _after_the_clarifier(asm1, layout)
    sol = held_solution(plant, 2)
    tss = _tss_by_hand(np.asarray(sol.unit_state("aer_a")), asm1)[-1]

    by_hand = tss * 1000.0 / (_solids_flow(plant, sol, "clarifier.overflow", asm1) + _solids_flow(plant, sol, "ras_a.waste", asm1))
    for m in (sludge_metrics(plant, sol), sludge_metrics(plant, sol, effluent_port="clarifier.overflow")):
        assert pytest.approx(by_hand, rel=1e-9) == m.SRT
        assert m.reactor_units == ["aer_a"]
        assert pytest.approx(1000.0 / 3000.0, rel=1e-9) == m.HRT
    ev = plant.evaluate(sol)
    assert ev.sludge["SRT"] == pytest.approx(by_hand, rel=1e-9)
    assert ev.sludge["MLSS"] == pytest.approx(tss, rel=1e-9)


def _with_pipe(plant, asm1, clarifier):
    """``plant`` with a delay pipe between ``clarifier``'s overflow and ``effmix``."""
    from aquakin.plant import HydraulicDelayUnit

    (joined,) = [c for c in plant.connections if (c.from_unit, c.from_port) == (clarifier, "overflow")]
    plant.connections.remove(joined)
    pipe = HydraulicDelayUnit(f"pipe_{clarifier}", asm1, tau=0.05)
    plant.add_unit(pipe)
    plant.connect(f"{clarifier}.overflow", pipe.name)
    plant.connect(f"{pipe.name}.out", f"effmix.{joined.to_port}")
    return plant


@pytest.mark.parametrize("piped", [["clarifier"], ["clarifier", "clar_b"]])
def test_a_pipe_on_a_train_keeps_both_trains_in_the_effluent(asm1, piped):
    """A delay pipe on one of two joined trains once left the other clarifier's
    overflow as the only effluent, and one on each was refused. Both trains'
    sludge leaves in the joined stream; with a bypass in the same mixer no port
    holds the two trains alone, which is refused with or without the pipe."""
    from aquakin.plant.design import _srt_ports

    plant, bypassed = _trains(asm1), _trains(asm1, bypass=True)
    for clarifier in piped:
        _with_pipe(plant, asm1, clarifier)
        _with_pipe(bypassed, asm1, clarifier)
    assert _srt_ports(plant) == ("effmix.out", "wmix.out")
    with pytest.raises(ValueError, match=r"'effmix\.out' mixes activated sludge with untreated streams"):
        _srt_ports(bypassed)


@pytest.mark.parametrize("polished", [False, True])
def test_joining_the_trains_first_gives_the_sludge_age_with_a_bypass(asm1, polished):
    """Two trains and raw sewage joined in one mixer are refused, a polishing tank
    after it or not, and ``evaluate`` notes it. Doing what both say, joining the
    trains in a mixer of their own and the raw sewage after it, gives both tanks'
    solids over what leaves both clarifiers, by hand."""
    from aquakin.plant import MixerUnit

    refused = _trains(asm1, bypass=True)
    if polished:
        _follow(refused, _polishing_tank(asm1))
    held = held_solution(refused, 2)
    with pytest.raises(ValueError, match=r"'effmix\.out' mixes .* none does: join the trains in a mixer of their own"):
        sludge_metrics(refused, held)
    ev = refused.evaluate(held)
    assert "SRT" not in ev.sludge and ev.sludge["production"] > 0.0
    assert [n for n in ev.notes if "join the trains in a mixer of their own" in n and "effluent_port" not in n]

    after = [MixerUnit("final", ["x", "raw"], asm1), *([_polishing_tank(asm1)] if polished else [])]
    plant = _raw_into(_follow(_trains(asm1), *after), asm1, "final.raw")
    sol = held_solution(plant, 2)

    held = sum(1000.0 * float(_tss_by_hand(sol.unit_state(f"aer_{x}"), asm1)[-1]) for x in "ab")
    leaving = sum(_solids_flow(plant, sol, f"{_CLARIFIER[x]}.overflow", asm1) + _solids_flow(plant, sol, f"ras_{x}.waste", asm1) for x in "ab")
    assert plant.evaluate(sol).sludge["SRT"] == pytest.approx(held / leaving, rel=1e-9)


def _tertiary_sludge_wasted(asm1, *after, bypass=True):
    """One train, a tertiary settler after the mixer where the bypass rejoins, its
    sludge joining the wastage, and the units ``after`` the settler."""
    from aquakin.plant import MixerUnit

    plant = _trains(asm1, trains=("a",), bypass=bypass)
    _follow(plant, TakacsClarifier("tertiary", asm1, area=300.0, height=3.0, underflow_Q=50.0,
                                    composition_mode="lumped_tss"), port="overflow")
    plant.add_unit(MixerUnit("sludge", ["secondary", "tertiary"], asm1))
    plant.connect("wmix.out", "sludge.secondary")
    plant.connect("tertiary.underflow", "sludge.tertiary")
    plant.register_stream("wastage", "sludge.out")
    return _follow(plant, *after)


@pytest.mark.parametrize("polished", [False, True])
def test_tertiary_sludge_in_the_wastage_needs_both_ports_named(asm1, polished):
    """Raw sewage that passes a tertiary settler whose sludge joins the wastage is
    refused, and ``evaluate`` notes it. Naming both ports ahead of the settler, as
    both say, gives the age by hand; the effluent port alone does not."""
    plant = _tertiary_sludge_wasted(asm1, *([_polishing_tank(asm1)] if polished else []))
    sol = held_solution(plant, 2)
    with pytest.raises(ValueError, match="the sludge 'tertiary' takes from both joins the wastage; name both ports"):
        sludge_metrics(plant, sol)
    ev = plant.evaluate(sol)
    assert "SRT" not in ev.sludge
    assert [n for n in ev.notes if n.startswith("sludge: ") and "call plant.sludge_age with both ports" in n]

    held = 1000.0 * float(_tss_by_hand(sol.unit_state("aer_a"), asm1)[-1])
    by_hand = held / (_solids_flow(plant, sol, "clarifier.overflow", asm1) + _solids_flow(plant, sol, "ras_a.waste", asm1))
    m = sludge_metrics(plant, sol, effluent_port="clarifier.overflow", waste_port="wmix.out")
    assert pytest.approx(by_hand, rel=1e-9) == m.SRT
    alone = sludge_metrics(plant, sol, effluent_port="clarifier.overflow")
    assert abs(alone.SRT / by_hand - 1.0) > 0.01


def test_tertiary_sludge_in_the_wastage_is_accepted_without_a_bypass(asm1):
    """No untreated solids reach the settler, so all it wastes and loses is
    activated sludge: the tank's and the settler's solids, over those in the
    settler's overflow and the wastage, by hand."""
    plant = _tertiary_sludge_wasted(asm1, bypass=False)
    sol = held_solution(plant, 2)
    layers = np.asarray(sol.unit_state("tertiary"))[-1][: plant.units["tertiary"].n_layers]
    held = 1000.0 * float(_tss_by_hand(sol.unit_state("aer_a"), asm1)[-1])
    held += layers.sum() * 300.0 * 3.0 / plant.units["tertiary"].n_layers
    leaving = _solids_flow(plant, sol, "tertiary.overflow", asm1) + _solids_flow(plant, sol, "sludge.out", asm1)
    assert pytest.approx(held / leaving, rel=1e-9) == sludge_metrics(plant, sol).SRT


def test_two_trains_into_one_polishing_tank_are_accepted(asm1):
    """Without an untreated stream nothing is mixed in: the polishing tank's outlet
    carries both trains' sludge, and the tank is counted with the reactors."""
    from aquakin.plant.design import _srt_ports

    plant = _trains(asm1)
    plant.connections[:] = [c for c in plant.connections if c.to_unit != "effmix"]
    plant.add_unit(_polishing_tank(asm1, ports=("a", "b")))
    plant.connect("clarifier.overflow", "polish.a")
    plant.connect("clar_b.overflow", "polish.b")
    plant.effluent_endpoint = "polish.out"
    assert _srt_ports(plant)[0] == "polish.out"


def test_a_second_stage_membrane_reactor_counts(asm1):
    """An MBR fed with clarified water holds and wastes sludge of its own: with
    both wastages joined, the sludge age is both tanks' solids over the permeate's
    and the wastage's, by hand."""
    from aquakin.plant import MBRUnit, MixerUnit

    plant = _trains(asm1, trains=("a",))
    _follow(plant, MBRUnit("mbr", asm1, volume=1000.0, waste_flow=50.0, conditions={"T": 288.15},
                           aeration=Aeration(kla=200.0)), port="permeate")  # fmt: skip
    plant.add_unit(MixerUnit("sludge", ["one", "two"], asm1))
    plant.connect("wmix.out", "sludge.one")
    plant.connect("mbr.waste", "sludge.two")
    sol = held_solution(plant, 2)

    held = sum(
        1000.0 * float(_tss_by_hand(np.asarray(sol.unit_state(n))[:, : asm1.n_species], asm1)[-1])
        for n in ("aer_a", "mbr")
    )
    m = sludge_metrics(plant, sol, waste_port="sludge.out")
    assert pytest.approx(held / (_solids_flow(plant, sol, "mbr.permeate", asm1) + _solids_flow(plant, sol, "sludge.out", asm1)), rel=1e-9) == m.SRT
    # With only the first stage's wastage registered, the second stage still counts.
    assert sorted(sludge_metrics(plant, sol).reactor_units) == ["aer_a", "mbr"]


def test_a_membranes_permeate_is_traced_through_a_polishing_tank(asm1):
    """A membrane separates the sludge as a clarifier does, inside the reactor."""
    from aquakin.plant import MBRUnit
    from aquakin.plant.design import _srt_ports, activated_sludge_effluent

    plant = Plant("mbr", time_unit="d")
    plant.add_unit(MBRUnit("mbr", asm1, volume=1000.0, waste_flow=50.0,
                           conditions={"T": 288.15}, aeration=Aeration(kla=200.0)))  # fmt: skip
    plant.add_influent("feed", _influent(asm1), to="mbr.feed")
    plant.effluent_endpoint = "mbr.permeate"
    plant.register_stream("wastage", "mbr.waste")
    _follow(plant, _polishing_tank(asm1))
    assert _srt_ports(plant) == ("mbr.permeate", "mbr.waste")
    assert activated_sludge_effluent(plant, "polish.out") == "mbr.permeate"  # the registered wastage
    assert sludge_metrics(plant, held_solution(plant, 2)).reactor_units == ["mbr"]


def test_a_tank_inside_the_system_is_not_taken_for_a_polishing_tank(asm1):
    """The effluent is not traced through a tank that holds activated sludge: one fed
    mixed liquor, and one whose water returns to the reactors."""
    from aquakin.plant.design import _srt_ports

    chain = Plant("chain", time_unit="d")
    chain.add_unit(_polishing_tank(asm1, "first"))
    chain.add_unit(RatioSplitter("split", asm1, {"on": 0.9, "waste": 0.1}))
    chain.add_influent("feed", _influent(asm1), to="first.in")
    chain.connect("first", "split")
    chain.effluent_endpoint = "split.on"
    chain.register_stream("wastage", "split.waste")
    _follow(chain, _polishing_tank(asm1, "second"))
    assert _srt_ports(chain)[0] == "second.out"
    assert sludge_metrics(chain, held_solution(chain, 2)).reactor_units == ["first", "second"]

    reused = Plant("reused", time_unit="d")
    reused.add_unit(CSTRUnit("tank", asm1, 1000.0, ["in", "reuse"], conditions={"T": 288.15}, aeration=Aeration(kla=200.0)))
    from aquakin.plant.clarifier import IdealClarifier

    reused.add_unit(IdealClarifier("clarifier", asm1, underflow_Q=50.0))
    reused.add_influent("feed", _influent(asm1), to="tank.in")
    reused.connect("tank", "clarifier")
    reused.effluent_endpoint = "clarifier.overflow"
    reused.register_stream("wastage", "clarifier.underflow")
    _follow(reused, _polishing_tank(asm1), RatioSplitter("split", asm1, {"river": 0.7, "back": 0.3}))
    reused.connect("split.back", "tank.reuse")
    assert _srt_ports(reused)[0] == "split.river"


def test_an_sbrs_polishing_tank_stays_the_only_reactor_with_a_volume(asm1):
    """An SBR has no fixed volume to count, so its effluent is not traced: the
    sludge age would have no inventory (#2013)."""
    from aquakin.plant import InterfaceSettling, SBRPhase, SBRUnit
    from aquakin.plant.design import activated_sludge_effluent

    sbr = Plant("sbr", time_unit="d")
    phases = [SBRPhase("fill", 0.1, feed=True), SBRPhase("settle", 0.1, settle=True),
              SBRPhase("decant", 0.1, decant=True, waste=True)]  # fmt: skip
    sbr.add_unit(SBRUnit("sbr", asm1, phases, full_volume=1000.0, feed_flow=1000.0, decant_flow=1000.0,
                         settling=InterfaceSettling(1.0, 1.0), conditions={"T": 293.15}, feed="batch", waste_flow=100.0))
    sbr.add_influent("feed", _influent(asm1), to="sbr.feed")
    sbr.effluent_endpoint = sbr.list_ports("sbr", role="output")[0]
    sbr.register_stream("wastage", "sbr.waste")
    _follow(sbr, _polishing_tank(asm1))
    assert activated_sludge_effluent(sbr, "polish.out", "sbr.waste") == "polish.out"


@pytest.mark.slow
@pytest.mark.parametrize("last", ["polishing tank", "delay pipe"])
def test_bsm2s_sludge_age_with_its_bypass_open_and_a_unit_after_it(bsm2_asm1, adm1, last):
    """BSM2 with its bypass open at the warm start, and a unit after the mixer
    where the bypass rejoins: the five tanks' and the settler's solids, over
    those in the settler's overflow and the wastage, by hand (#2168)."""
    from aquakin.plant import HydraulicDelayUnit
    from aquakin.plant.bsm import bsm2_warm_start, build_bsm2
    from aquakin.plant.bsm.bsm2 import InfluentBypass, bsm2_constant_influent

    plant = build_bsm2(bsm2_asm1, adm1, bypass=InfluentBypass(threshold=10000.0))
    plant.add_influent("feed", bsm2_constant_influent(bsm2_asm1))
    unit = _polishing_tank(bsm2_asm1) if last == "polishing tank" else HydraulicDelayUnit("pipe", bsm2_asm1, tau=0.05)
    _follow(plant, unit)
    sol = held_solution(plant, 2, y0=bsm2_warm_start(plant))

    settler = plant.units["settler"]
    layers = np.asarray(sol.unit_state("settler"))[-1][: settler.n_layers]
    held = layers.sum() * settler.area * settler.height / settler.n_layers
    held += sum(plant.units[n].volume * float(_tss_by_hand(sol.unit_state(n), bsm2_asm1)[-1]) for n in _REACTORS)
    by_hand = held / (_solids_flow(plant, sol, "settler.overflow", bsm2_asm1) + _solids_flow(plant, sol, "underflow_split.waste", bsm2_asm1))
    assert _solids_flow(plant, sol, "bypass_split.bypass", bsm2_asm1) > 0.0
    m = sludge_metrics(plant, sol)
    assert pytest.approx(by_hand, rel=1e-9) == m.SRT
    assert m.reactor_units == _REACTORS


# ----- Sizing result fields / summary branches (fast, no solve) -----------


def test_sizing_recycle_flows_none_by_default():
    """No recycle ratios supplied -> the recycle-flow fields stay None and the
    wasting defaults hold (the None branch of the recycle ternaries)."""
    s = size_activated_sludge(SRT=10.0, HRT_h=8.0, Q=1000.0)
    assert s.internal_recycle_flow is None
    assert s.ras_flow is None
    assert s.wastage_from == "mixed_liquor"
    assert s.thickening_ratio == 1.0


def test_sizing_underflow_ratio_stored_and_reported():
    s = size_activated_sludge(
        SRT=10.0, HRT_h=8.0, Q=18446.0, wastage_from="underflow", thickening_ratio=2.0
    )
    assert s.thickening_ratio == 2.0
    assert "from underflow" in s.summary()


def test_sizing_summary_includes_recycle_and_tank_lines():
    """The three conditional summary blocks (tank cascade, internal recycle,
    RAS) render when the corresponding inputs are supplied."""
    s = size_activated_sludge(
        SRT=10.0, HRT_h=8.0, Q=18446.0, n_tanks=5, internal_recycle_ratio=3.0, ras_ratio=1.0
    )
    out = s.summary()
    assert "tank volumes" in out
    assert "internal recycle" in out
    assert "RAS flow" in out


# ----- Endpoint / reactor / influent resolvers (fast, build-only) ---------


def test_pick_endpoint_explicit_valid_invalid_and_autofail():
    from aquakin.plant.design import (
        _EFFLUENT_CANDIDATES,
        _available_endpoints,
        _pick_endpoint,
    )

    plant = build_bsm1()
    available = sorted(_available_endpoints(plant))
    valid = available[0]
    # Explicit + present -> returned unchanged.
    assert _pick_endpoint(plant, valid, _EFFLUENT_CANDIDATES, "effluent") == valid
    # Explicit + absent -> clear error.
    with pytest.raises(ValueError, match="is not an output of this plant"):
        _pick_endpoint(plant, "nope.port", _EFFLUENT_CANDIDATES, "effluent")
    # No explicit, no candidate present -> auto-detect failure.
    with pytest.raises(ValueError, match="Could not auto-detect"):
        _pick_endpoint(plant, None, ("no.such", "also.no"), "effluent")


def test_reactor_units_explicit_known_and_unknown():
    from aquakin.plant.design import _reactor_units

    plant = build_bsm1()
    assert _reactor_units(plant, ["tank1", "tank2"]) == ["tank1", "tank2"]
    with pytest.raises(ValueError, match="Unknown reactor unit"):
        _reactor_units(plant, ["ghost"])


def test_reactor_units_autodetect_fails_without_as_reactors():
    """design.py:366 -- auto-detection on a plant with no activated-sludge
    reactors (only a mixer, which carries no ``aeration`` attribute) errors
    with a request to pass reactor_units= explicitly."""
    from aquakin.plant import MixerUnit, Plant
    from aquakin.plant.design import _reactor_units

    net = aquakin.load_model("asm1")
    plant = Plant("no_as", time_unit="d")
    plant.add_unit(MixerUnit(name="mix", input_port_names=["a", "b"], model=net))
    plant._finalize_topology()  # populate _unit_order for the reactor scan
    with pytest.raises(ValueError, match="Could not auto-detect activated-sludge reactors"):
        _reactor_units(plant, None)


def test_pick_influent_branches():
    """`main_influent` reads only `plant.influents`, so exercise its four
    branches with lightweight stubs (no plant build/solve needed)."""
    from types import SimpleNamespace

    from aquakin.plant.design import main_influent

    a, b, feed = object(), object(), object()
    # Sole influent -> returned.
    assert main_influent(SimpleNamespace(influents={"only": a}), None) is a
    # Several, one named "feed" -> the feed.
    assert main_influent(SimpleNamespace(influents={"x": a, "feed": feed}), None) is feed
    # Several, no "feed" -> must disambiguate.
    with pytest.raises(ValueError, match="pass influent_name="):
        main_influent(SimpleNamespace(influents={"x": a, "y": b}), None)
    # Explicit unknown name -> clear error.
    with pytest.raises(ValueError, match="Unknown influent"):
        main_influent(SimpleNamespace(influents={"x": a}), "ghost")


def test_a_named_main_influent_is_the_one_named():
    """Even beside one called ``feed``: the name the reports read it by."""
    from types import SimpleNamespace

    from aquakin.plant.design import main_influent, main_influent_name

    a, feed = object(), object()
    plant = SimpleNamespace(influents={"x": a, "feed": feed})
    assert main_influent_name(plant, "x") == "x"
    assert main_influent(plant, "x") is a


# ----- Achieved metrics from a plant solution ------------------------------
#
# SRT, HRT and F:M are functions of the saved states, so most of these checks
# read a solution built at known states (the BSM1 warm start, which is close to
# the BSM1 steady state) without integrating, and compare sludge_metrics with
# the same quantities computed by hand. Only the wastage ordering needs the
# plant's dynamics (the inventory has to respond to the wastage flow) and runs
# real solves, marked ``slow``.


def _influent(model):
    C0 = model.concentrations(
        {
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
    )
    return InfluentSeries(
        t=jnp.array([0.0, 300.0]), Q=jnp.full((2,), BSM1_Q_AVG), C=jnp.tile(C0, (2, 1)), model=model
    )


def _bsm1(model, Qw=385.0, use_takacs=False):
    plant = build_bsm1(model=model, wastage_flow=Qw, use_takacs=use_takacs)
    plant.add_influent("feed", _influent(model), to="inlet_mix.fresh")
    return plant


def _solve(model, Qw=385.0):
    plant = _bsm1(model, Qw=Qw)
    sol = plant.solve(
        t_span=(0.0, 80.0),
        t_eval=jnp.linspace(70.0, 80.0, 6),
        rtol=1e-4,
        atol=1e-3,
        integrator=aquakin.IntegratorConfig(max_steps=300_000),
    )
    return plant, sol


_REACTORS = ["tank1", "tank2", "tank3", "tank4", "tank5"]


def _warm_solution(plant):
    """A two-point solution with no solve: the BSM1 warm start at t = 0 and the
    same state with every reactor's concentrations 20% higher at t = 1, so the
    window means are not those of a constant."""
    from aquakin.plant.results import PlantSolution

    y0 = jnp.asarray(bsm1_warm_start(plant))
    by_unit = plant.states_by_unit(y0)
    y1 = plant.initial_state(overrides={n: 1.2 * by_unit[n] for n in _REACTORS})
    return PlantSolution(t=jnp.asarray([0.0, 1.0]), state=jnp.stack([y0, y1]), plant=plant, params=plant.default_parameters())


def _tss_by_hand(C, model):
    """BSM1 TSS: 0.75 g TSS per g COD of the five particulate COD species."""
    idx = [model.species_index[s] for s in ("XS", "XI", "XB_H", "XB_A", "XP")]
    return 0.75 * np.sum(np.asarray(C)[..., idx], axis=-1)


def _srt_by_hand(plant, sol, model):
    """``(SRT, inventory, wasted, effluent)``: the window-mean solids inventory
    (reactors plus any Takács blanket, g) over the window-mean solids leaving in
    the clarifier overflow and the wastage (g/d), from the saved states."""
    t = np.asarray(sol.t)

    def mean(x):
        return float(np.trapezoid(x, t) / (t[-1] - t[0]))

    inventory = sum(
        float(plant.units[n].volume) * _tss_by_hand(sol.unit_state(n), model) for n in _REACTORS
    )
    clarifier = plant.units["clarifier"]
    if clarifier.state_size > 0:
        # Lumped-TSS Takács settler: the first n_layers states are layer TSS.
        assert clarifier.composition_mode == "lumped_tss"
        layers = np.asarray(sol.unit_state("clarifier"))[:, : clarifier.n_layers]
        layer_volume = clarifier.area * clarifier.height / clarifier.n_layers
        inventory = inventory + layers.sum(axis=1) * layer_volume
    eff = plant.stream(sol, "clarifier.overflow")
    waste = plant.stream(sol, "underflow_split.waste")
    eff_rate = np.asarray(eff.Q) * _tss_by_hand(eff.C, model)
    waste_rate = np.asarray(waste.Q) * _tss_by_hand(waste.C, model)
    loss = mean(eff_rate) + mean(waste_rate)
    return mean(inventory) / loss, mean(inventory), mean(waste_rate), mean(eff_rate)


@pytest.fixture(scope="module")
def ideal_warm(asm1):
    plant = _bsm1(asm1)
    return plant, _warm_solution(plant)


def test_sludge_metrics_match_hand_computed_srt(ideal_warm, asm1):
    """SRT = mean solids inventory / mean solids leaving (overflow + wastage),
    each term matching a hand computation from the states; HRT = reactor volume
    / influent flow; and the values lie in the BSM1 range at the warm start."""
    plant, sol = ideal_warm
    m = sludge_metrics(plant, sol)
    assert isinstance(m, SludgeMetrics)
    srt, inventory, wasted, effluent = _srt_by_hand(plant, sol, asm1)
    assert pytest.approx(srt, rel=1e-9) == m.SRT
    assert m.solids_inventory == pytest.approx(inventory * 1e-3, rel=1e-9)
    assert m.solids_wasted == pytest.approx(wasted * 1e-3, rel=1e-9)
    assert m.solids_effluent == pytest.approx(effluent * 1e-3, rel=1e-9)
    assert m.reactor_units == _REACTORS
    V = sum(float(plant.units[n].volume) for n in m.reactor_units)
    # The ideal clarifier holds no solids, so the inventory is the reactors'.
    assert m.mlss == pytest.approx(inventory / V, rel=1e-9)
    # HRT = total reactor volume / influent flow (recycles excluded).
    assert pytest.approx(V / BSM1_Q_AVG, rel=1e-9) == m.HRT
    # Plausible BSM1 ranges.
    assert 2.0 < m.SRT < 30.0
    assert 0.0 < m.FM < 1.0
    assert m.solids_wasted > 0.0 and m.solids_effluent > 0.0
    assert "SRT" in m.summary()


@pytest.mark.parametrize("substrate", ["BOD", "COD"])
def test_the_food_to_microorganism_ratio_is_the_influents_load_over_the_reactors_solids(asm1, substrate):
    """Load over solids with the feed's flow, its strength and the reactors'
    solids all changing over the window. The influent's BOD5 is raw sewage's,
    0.65 of its biodegradable COD, at the inert fraction ``f_P`` of the run."""
    feed = _influent(asm1)
    plant = build_bsm1(model=asm1, wastage_flow=385.0, use_takacs=False)
    flow, strength = np.array([15000.0, 25000.0]), np.array([1.0, 1.5])
    plant.add_influent(
        "feed",
        dataclasses.replace(feed, t=jnp.asarray([0.0, 1.0]), Q=jnp.asarray(flow),
                            C=feed.C * jnp.asarray(strength)[:, None], units=None),
        to="inlet_mix.fresh",
    )
    held = _warm_solution(plant)
    params = plant.default_parameters().at[plant.parameter_index("asm1.f_P")].set(0.2)
    sol = dataclasses.replace(held, params=params)
    m = sludge_metrics(plant, sol, substrate=substrate)

    c = {name: float(feed.C[0, asm1.species_index[name]]) for name in asm1.species}
    biomass = c["XB_H"] + c["XB_A"]
    if substrate == "BOD":
        per_m3 = 0.65 * (c["SS"] + c["XS"] + (1.0 - 0.2) * biomass)
    else:
        per_m3 = c["SI"] + c["SS"] + c["XI"] + c["XS"] + biomass + c["XP"]
    load = np.mean(flow * strength * per_m3) * 1e-3  # kg/d, over the two times
    solids = sum(
        float(plant.units[n].volume) * _tss_by_hand(sol.unit_state(n), asm1) for n in _REACTORS
    )
    assert m.influent_bod_load == pytest.approx(load, rel=1e-12)
    assert pytest.approx(load / (np.mean(solids) * 1e-3), rel=1e-9) == m.FM
    assert m.influent_flow == pytest.approx(20000.0, rel=1e-12)
    volume = sum(float(plant.units[n].volume) for n in _REACTORS)
    hours = 24.0 * volume / 20000.0
    assert f"HRT              = {hours:10.2f}  h" in m.summary()


@pytest.mark.parametrize("bad", ["BOD5", "bod ", "tss", ""])
def test_sludge_metrics_rejects_unknown_substrate(bad):
    """An unrecognized ``substrate`` must raise, not silently fall back to COD
    (which would report an F:M load ~2x off). Validation precedes any use of
    ``plant``/``solution``, so no solve is needed."""
    with pytest.raises(ValueError, match="substrate must be one of"):
        sludge_metrics(None, None, substrate=bad)


def test_sludge_metrics_rejects_an_explicit_reactor_without_a_volume(ideal_warm):
    """An explicit ``reactor_units`` entry with no fixed volume (a splitter) is
    named in a ``TypeError``: its volume is part of the solids inventory."""
    plant, sol = ideal_warm
    with pytest.raises(TypeError, match=r"unit 'underflow_split' .* not a FixedVolumeUnit"):
        sludge_metrics(plant, sol, reactor_units=[_REACTORS[0], "underflow_split"])


def test_sludge_metrics_rejects_a_reactor_without_a_model():
    """A first ``reactor_units`` entry that carries no model (a control-law
    unit) is named in a ``ValueError``: its model says how to read the solids.
    The plant is only read for its units, so a stub suffices."""
    from types import SimpleNamespace

    plant = SimpleNamespace(units={"law": SimpleNamespace(model=None)}, default_parameters=dict)
    with pytest.raises(ValueError, match="Reactor unit 'law' has no model"):
        sludge_metrics(plant, None, reactor_units=["law"])


def test_plant_sludge_age_matches_sludge_metrics(ideal_warm):
    plant, sol = ideal_warm
    a = plant.sludge_age(sol)
    b = sludge_metrics(plant, sol)
    assert pytest.approx(b.SRT) == a.SRT
    assert pytest.approx(b.HRT) == a.HRT
    assert pytest.approx(b.FM) == a.FM


def test_sludge_metrics_evaluates_a_varying_influent_once_over_many_save_times(
    asm1, monkeypatch
):
    """HRT and F:M average a time-varying influent over every save time, and
    the influent is evaluated once over the whole time grid rather than once per
    save time. A stream per save time stacked with ``jnp.stack`` compiles a
    program with an operand per time, which on a long run saved every 15 min
    (tens of thousands of times) took tens of GB to compile."""
    from aquakin.plant.metrics import derived_BOD
    from aquakin.plant.results import PlantSolution

    C0 = np.asarray(_influent(asm1).C[0])
    ts = np.linspace(0.0, 1.0, 50)
    Q = BSM1_Q_AVG * (1.0 + 0.3 * np.sin(2 * np.pi * ts))
    C = C0[None, :] * (1.0 + 0.2 * np.cos(2 * np.pi * ts))[:, None]
    series = InfluentSeries(t=jnp.asarray(ts), Q=jnp.asarray(Q), C=jnp.asarray(C), model=asm1)
    plant = build_bsm1(model=asm1, wastage_flow=385.0)
    plant.add_influent("feed", series, to="inlet_mix.fresh")
    y0 = jnp.asarray(bsm1_warm_start(plant))

    def solution(n_t):
        t = jnp.linspace(0.0, 1.0, n_t)
        return PlantSolution(t=t, state=jnp.tile(y0, (n_t, 1)), plant=plant, params=plant.default_parameters())

    calls = []
    at = InfluentSeries.at

    def counting_at(self, ti):
        calls.append(ti)
        return at(self, ti)

    monkeypatch.setattr(InfluentSeries, "at", counting_at)
    sludge_metrics(plant, solution(30))
    n_short = len(calls)
    calls.clear()
    sol = solution(300)
    m = sludge_metrics(plant, sol)
    # The plant reads the influent a fixed number of times whatever the grid.
    assert len(calls) == n_short

    tn = np.asarray(sol.t)

    def mean(x):
        return float(np.trapezoid(x, tn) / (tn[-1] - tn[0]))

    Q_t = np.interp(tn, ts, Q)
    C_t = np.stack([np.interp(tn, ts, C[:, j]) for j in range(C.shape[1])], axis=1)
    V = sum(float(plant.units[n].volume) for n in m.reactor_units)
    assert pytest.approx(V / mean(Q_t), rel=1e-9) == m.HRT
    params = plant._params_for_unit(m.reactor_units[0], plant.default_parameters())
    # The influent's BOD5 is raw sewage's: 0.65 of the biodegradable COD.
    bod = 0.65 * np.asarray(derived_BOD(jnp.asarray(C_t), asm1, params=params)) / 0.25
    assert pytest.approx(mean(Q_t * bod) / (m.mlss * V), rel=1e-9) == m.FM


@pytest.mark.slow
def test_srt_decreases_with_wastage(asm1):
    """Wasting more sludge gives a younger sludge (smaller SRT) once the plant
    has responded -- the monotonic relation the target-SRT iteration relies on.
    Each SRT is also its solution's hand-computed inventory over losses."""
    srt = {}
    for Qw in (250.0, 600.0):
        plant, sol = _solve(asm1, Qw=Qw)
        srt[Qw] = sludge_metrics(plant, sol).SRT
        assert srt[Qw] == pytest.approx(_srt_by_hand(plant, sol, asm1)[0], rel=1e-9)
    assert srt[250.0] > srt[600.0]


def test_every_settlers_blanket_counts_in_the_inventory(asm1):
    """Two parallel trains, each a tank and its own Takács settler of another
    size: the inventory is both tanks' solids and both blankets'."""
    plant = Plant("two_trains", time_unit="d")
    plant.add_unit(RatioSplitter(name="split", model=asm1, output_port_ratios={"a": 0.5, "b": 0.5}))
    areas = {"a": 300.0, "b": 700.0}
    for train, area in areas.items():
        plant.add_unit(CSTRUnit(f"tank_{train}", asm1, 1000.0, ["in"], conditions={"T": 293.15},
                                aeration=Aeration(kla=100.0)))
        plant.add_unit(TakacsClarifier(name=f"settler_{train}", model=asm1, area=area, height=4.0,
                                       underflow_Q=500.0))
        plant.connect(f"split.{train}", f"tank_{train}.in")
        plant.connect(f"tank_{train}.out", f"settler_{train}.inlet")
    plant.add_influent("feed", _influent(asm1), to="split.in")
    sol = held_solution(plant, 2)
    m = sludge_metrics(plant, sol, effluent_port="settler_a.overflow", waste_port="settler_b.underflow")
    # Each layer starts at the model's default solids, as each tank does.
    tss = float(_tss_by_hand(asm1.default_concentrations(), asm1))
    assert m.solids_inventory == pytest.approx(tss * (2000.0 + 4.0 * 1000.0) * 1e-3, rel=1e-9)


def test_takacs_clarifier_blanket_counts_in_srt(asm1):
    """The Takács settler holds a sludge blanket and sludge_metrics counts it:
    the SRT is (reactor solids + blanket, summed by hand over the settler's
    layers) over the losses, and the blanket makes it materially larger than
    the reactor-only SRT the same losses give."""
    plant = _bsm1(asm1, use_takacs=True)
    sol = _warm_solution(plant)
    m = sludge_metrics(plant, sol)
    srt, inventory, wasted, effluent = _srt_by_hand(plant, sol, asm1)
    assert pytest.approx(srt, rel=1e-9) == m.SRT
    assert m.solids_inventory == pytest.approx(inventory * 1e-3, rel=1e-9)
    reactor_only = m.mlss * m.reactor_volume / (wasted + effluent)
    assert 1.05 * reactor_only < m.SRT


def test_a_thickener_on_the_wasted_sludge_does_not_count_in_srt(asm1):
    """A Takács settler that thickens the wasted sludge holds solids that have
    already left the system (#2014): the sludge age is the one worked by hand
    from the reactors and the secondary clarifier alone. With the wastage
    taken after the thickener instead, the thickener is inside the system and
    its blanket counts."""
    from aquakin.plant.takacs import TakacsClarifier

    plant = _bsm1(asm1, use_takacs=True)
    plant.add_unit(TakacsClarifier(name="thickener", model=asm1, area=50.0, height=3.0, underflow_Q=60.0))
    plant.connect("underflow_split.waste", "thickener")
    sol = _warm_solution(plant)
    assert np.asarray(sol.unit_state("thickener")).sum() > 0.0
    m = sludge_metrics(plant, sol, waste_port="underflow_split.waste")
    assert pytest.approx(_srt_by_hand(plant, sol, asm1)[0], rel=1e-9) == m.SRT
    inside = sludge_metrics(plant, sol, waste_port="thickener.underflow")
    thickener = plant.units["thickener"]
    blanket = sum(
        thickener.solids_mass(s, plant._params_for_unit("thickener", sol.params))
        for s in np.asarray(sol.unit_state("thickener"))
    ) / 2  # the window mean of the two saves, by the trapezoid rule
    assert inside.solids_inventory == pytest.approx(m.solids_inventory + float(blanket) * 1e-3, rel=1e-9)


def test_a2o_srt_weighs_the_solids_by_their_itss_factors():
    """On the ASM2d A²O plant every solids term of the SRT is TSS through the
    model's iTSS factors -- the reactors, the per-species Takács blanket, the
    overflow and the wastage -- so the reactor MLSS is the mixed liquor's TSS,
    not 0.75·(XI + XS), the only ASM1-named particulates asm2d has. The F:M
    load is ASM2d's own: its COD counts every COD species (not only the
    ASM1-named SI, XI and XS), and its default BOD weighs them by their
    biodegradable share (it raised ``KeyError: 'SS'``)."""
    from aquakin.plant import a2o_influent, a2o_warm_start, build_a2o
    from aquakin.plant.results import PlantSolution

    asm2d = aquakin.load_model("asm2d")
    p = dict(zip(asm2d.parameters, map(float, asm2d.default_parameters()), strict=True))
    weights = {s: p[f] for s, f in TSS_FACTOR_PARAMS["asm2d"][1].items()}
    weights |= {"XMeOH": 1.0, "XMeP": 1.0}
    w = np.array([weights.get(s, 0.0) for s in asm2d.species])

    plant = build_a2o(asm2d)
    plant.add_influent("feed", a2o_influent(asm2d))
    y0 = jnp.asarray(a2o_warm_start(plant))
    reactors = plant.activated_sludge_reactors()
    by_unit = plant.states_by_unit(y0)
    y1 = plant.initial_state(overrides={n: 1.2 * by_unit[n] for n in reactors})
    sol = PlantSolution(t=jnp.asarray([0.0, 1.0]), state=jnp.stack([y0, y1]), plant=plant, params=plant.default_parameters())
    m = sludge_metrics(plant, sol, substrate="COD")

    t = np.asarray(sol.t)

    def mean(x):
        return float(np.trapezoid(x, t) / (t[-1] - t[0]))

    reactor = sum(
        float(plant.units[n].volume) * (np.asarray(sol.unit_state(n)) @ w) for n in reactors
    )
    clar = plant.units["clarifier"]
    n_part = len(clar.particulate_species)
    layers = np.asarray(sol.unit_state("clarifier"))[:, : clar.n_layers * n_part]
    layers = layers.reshape(len(t), clar.n_layers, n_part)
    w_part = np.array([weights.get(s, 0.0) for s in clar.particulate_species])
    blanket = (layers @ w_part).sum(axis=1) * clar.area * clar.height / clar.n_layers
    eff = plant.stream(sol, "clarifier.overflow")
    waste = plant.stream(sol, "underflow_split.waste")
    loss = mean(np.asarray(eff.Q) * (np.asarray(eff.C) @ w))
    loss += mean(np.asarray(waste.Q) * (np.asarray(waste.C) @ w))
    V = sum(float(plant.units[n].volume) for n in reactors)

    assert m.mlss == pytest.approx(mean(reactor) / V, rel=1e-9)
    assert m.solids_inventory == pytest.approx((mean(reactor) + mean(blanket)) * 1e-3, rel=1e-9)
    assert pytest.approx((mean(reactor) + mean(blanket)) / loss, rel=1e-9) == m.SRT

    # F:M = substrate load over the reactor solids, by hand from the influent.
    feed = [plant.influents["feed"].at(ti) for ti in t]
    Q = np.array([float(f.Q) for f in feed])
    C = {s: np.array([float(f.C[asm2d.species_index[s]]) for f in feed]) for s in asm2d.species}
    cod = sum(C[s] for s in ("SF", "SA", "SI", "XI", "XS", "XH", "XPAO", "XPHA", "XAUT"))
    bod = 0.65 * (  # raw sewage's BOD5 of the biodegradable COD
        C["SF"] + C["SA"] + C["XPHA"] + (1.0 - p["fSI"]) * C["XS"]
        + (1.0 - p["fXI"]) * (C["XH"] + C["XPAO"] + C["XAUT"])
    )
    assert pytest.approx(mean(Q * cod) / mean(reactor), rel=1e-9) == m.FM
    by_bod = sludge_metrics(plant, sol)
    assert pytest.approx(mean(Q * bod) / mean(reactor), rel=1e-9) == by_bod.FM
    assert by_bod.SRT == m.SRT


@pytest.mark.slow
def test_bsm2_srt_counts_activated_sludge_wastage_not_dewatering_cake():
    """On BSM2 the default SRT uses the AS wastage, not the dewatering cake
    (primary + digested solids), which understated the sludge age by ~16%."""
    from aquakin.plant.bsm import bsm2_warm_start, build_bsm2
    from aquakin.plant.bsm.bsm2 import bsm2_constant_influent, bsm2_parameters
    from aquakin.plant.results import PlantSolution

    asm1 = aquakin.load_model("asm1")
    adm1 = aquakin.load_model("adm1")
    plant = build_bsm2(asm1_model=asm1, adm1_model=adm1)
    plant.add_influent("feed", bsm2_constant_influent(asm1))
    params = bsm2_parameters(asm1, adm1)
    ss = plant.steady_state(params, y0=bsm2_warm_start(plant))
    assert bool(ss.converged)
    sol = PlantSolution(t=jnp.asarray([0.0, 1.0]), state=jnp.stack([ss.state, ss.state]),
                        plant=plant, params=params)
    m = sludge_metrics(plant, sol, params)
    explicit = sludge_metrics(plant, sol, params, effluent_port="settler.overflow",
                              waste_port="underflow_split.waste")
    assert pytest.approx(explicit.SRT) == m.SRT
    assert pytest.approx(20.9, abs=0.3) == m.SRT


def test_sludge_metrics_ignores_a_time_unit_override(asm1):
    """``sludge_metrics`` samples the influent at native time, so a solution
    reported in hours gives the same SRT, HRT and F:M as the same solution in
    days. The influent ramps (Q doubles over two days), so sampling it at the
    hour values would change HRT and F:M. No solve: a two-point solution at the
    warm-start state."""
    from aquakin.plant.plant import PlantSolution

    ramp = InfluentSeries(
        t=jnp.array([0.0, 2.0]),
        Q=jnp.array([BSM1_Q_AVG, 2.0 * BSM1_Q_AVG]),
        C=_influent(asm1).C,
        model=asm1,
    )
    plant = build_bsm1(model=asm1)
    plant.add_influent("feed", ramp, to="inlet_mix.fresh")
    y0 = bsm1_warm_start(plant)
    states = jnp.stack([y0, y0])
    days = PlantSolution(t=jnp.asarray([0.0, 1.0]), state=states, plant=plant, params=plant.default_parameters())
    hours = PlantSolution(
        t=jnp.asarray([0.0, 24.0]), state=states, plant=plant, _requested_time_unit="h",
        params=plant.default_parameters(),
    )

    a, b = sludge_metrics(plant, days), sludge_metrics(plant, hours)
    assert np.isfinite(a.SRT) and a.SRT > 0.0
    for name in ("SRT", "HRT", "FM"):
        assert getattr(b, name) == pytest.approx(getattr(a, name), rel=1e-12), name


def _mixed_unit_sludge_plant(tss_units, tss_scale):
    """A CSTR and an ideal clarifier on a model whose particulates are in
    kgCOD/m3 and whose lumped TSS is in ``tss_units``: the plant and a
    two-point solution at its influent state."""
    from aquakin.core.compiler import compile_model
    from aquakin.plant import CSTRUnit, Plant
    from aquakin.plant.clarifier import IdealClarifier
    from aquakin.plant.plant import PlantSolution
    from aquakin.schema.loader import parse_model_yaml
    from aquakin.schema.model_spec import ModelSpec

    w = -750.0 * tss_scale
    doc = parse_model_yaml(
        f"""
model: {{name: mixed_unit_sludge, version: "1.0", description: "mixed-unit SRT", references: []}}
species:
  - {{name: SS, description: "Readily biodegradable", default_concentration: 0.0, units: "g_COD/m3"}}
  - {{name: XB_H, description: "Heterotrophs", default_concentration: 0.1, units: "kg_COD/m3"}}
  - {{name: XTSS, description: "Total suspended solids", default_concentration: {75.0 * tss_scale}, units: "{tss_units}", lumped_tss: true}}
parameters:
  k: {{value: 0.0, units: "1/d"}}
reactions:
  - {{name: r_xbh, rate: "k * [XB_H]", stoichiometry: {{XB_H: -1.0, XTSS: {w}}}}}
"""
    )
    model = compile_model(ModelSpec.model_validate(doc))
    plant = Plant("mixed", time_unit="d")
    plant.add_unit(CSTRUnit("r1", model=model, volume=100.0, input_port_names=["inlet"]))
    plant.add_unit(
        IdealClarifier(
            "clar",
            model=model,
            particulate_species=["XB_H", "XTSS"],
            underflow_Q=10.0,
            capture_efficiency=0.5,
        )
    )
    plant.connect("r1.out", "clar.inlet")
    c_inf = np.zeros((2, model.n_species))
    c_inf[:, model.species_index["XB_H"]] = 0.1
    c_inf[:, model.species_index["XTSS"]] = 75.0 * tss_scale
    plant.add_influent(
        "feed", InfluentSeries(t=jnp.array([0.0, 1.0]), Q=jnp.array([20.0, 20.0]), C=c_inf, model=model),
        to="r1",
    )
    y0 = plant.initial_state(overrides={"r1": c_inf[0]})
    sol = PlantSolution(t=jnp.array([0.0, 1.0]), state=jnp.stack([y0, y0]), plant=plant, params=plant.default_parameters())
    return plant, sol


@pytest.mark.parametrize(("tss_units", "tss_scale"), [("g_TSS/m3", 1.0), ("kg_TSS/m3", 1e-3)])
def test_sludge_metrics_scales_lumped_tss_once_for_mixed_units(tss_units, tss_scale):
    """sludge_metrics uses model_tss_grams so a mixed-unit lumped-TSS plant
    reports solids on a g/m3 basis without double-scaling particulates."""
    plant, sol = _mixed_unit_sludge_plant(tss_units, tss_scale)
    m = sludge_metrics(
        plant, sol, effluent_port="clar.overflow", waste_port="clar.underflow", substrate="COD"
    )
    # 0.1 kg COD/m3 * 750 g TSS/kg COD = 75 g/m3; V = 100 m3 -> 7.5 kg inventory.
    # Capture efficiency 0.5 sends 50% of solids to underflow (10 m3/d) and 50% to overflow (10 m3/d):
    # each carries 750 g/d = 0.75 kg/d, so total loss = 1.5 kg/d and SRT = 7.5 / 1.5 = 5 d.
    assert m.mlss == pytest.approx(75.0, rel=1e-12)
    assert m.solids_inventory == pytest.approx(7.5, rel=1e-12)
    assert m.solids_effluent == pytest.approx(0.75, rel=1e-12)
    assert m.solids_wasted == pytest.approx(0.75, rel=1e-12)
    assert pytest.approx(5.0, rel=1e-12) == m.SRT


@pytest.mark.parametrize(("tss_units", "tss_scale"), [("g_TSS/m3", 1.0), ("kg_TSS/m3", 1e-3)])
def test_evaluate_sludge_production_scales_lumped_tss_once_for_mixed_units(tss_units, tss_scale):
    """plant.evaluate reports the same sludge production as sludge_metrics'
    solids wasted on the mixed-unit plant above, 0.75 kg/d whatever unit the
    lumped TSS is in (#1644: 750 kg/d with it in g_TSS/m3)."""
    plant, sol = _mixed_unit_sludge_plant(tss_units, tss_scale)
    plant.register_stream("wastage", "clar.underflow")
    plant.register_stream("effluent", "clar.overflow")
    ev = plant.evaluate(sol)
    assert ev.sludge["production"] == pytest.approx(0.75, rel=1e-12)
