"""A plant driven by a recorded control signal (``RecordedSignal``).

The single-CSTR plant (A -> B decay, V = 100, Q = 10 of A = 1, ``k = 0.1``) is
aerated on ``A`` from the signal ``kla`` (``do_sat = 2``), which a record plays
back: ``dA/dt = 0.1 (1 - A) - k A + kla(t) (2 - A)`` with ``kla(t)`` the record
interpolated linearly and held beyond its ends. SciPy integrates that ODE
independently, and the gradient of ``A(T)`` in ``k`` is checked against a
central finite difference. A pump following a record is checked on the flows it
gives and on the steady state a tank fed at the record's final flow reaches.
"""

import hashlib
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from aquakin.plant import (
    Aeration,
    CSTRUnit,
    Plant,
    RecordedSignal,
    SetpointSplitter,
    SignalRecord,
    read_signal_record,
    write_signal_record,
)
from aquakin.plant.catalog import build_unit, unit_kind, unit_settings
from aquakin.plant.spec import SpecError, spec_changes, spec_fingerprint, spec_inputs
from tests.finite_difference import central_fd
from tests.helpers import constant_feed

#: The logged kLa (1/s on the plant's seconds clock): up to 0.05 at t = 10, down
#: to 0.02 at t = 30, held there after.
KLA_T, KLA = [0.0, 10.0, 30.0], [0.0, 0.05, 0.02]
T_END = 60.0
T_EVAL = jnp.asarray([5.0, 20.0, 60.0])


def _record():
    return SignalRecord(KLA_T, KLA)


def _aerated(make_cstr_plant, record):
    plant = make_cstr_plant(aeration=Aeration(kla_signal="kla", species="A", do_sat=2.0))
    plant.add_unit(RecordedSignal("kla_log", signal_name="kla", record=record))
    return plant


@pytest.fixture
def aerated(make_cstr_plant):
    return _aerated(make_cstr_plant, _record())


def _reference(k=0.1):
    """``A`` at ``T_EVAL`` from SciPy, the record interpolated with NumPy."""

    def rhs(t, y):
        kla = np.interp(t, KLA_T, KLA)
        return [0.1 * (1.0 - y[0]) - k * y[0] + kla * (2.0 - y[0])]

    sol = solve_ivp(rhs, (0.0, T_END), [1.0], t_eval=np.asarray(T_EVAL), rtol=1e-11, atol=1e-13,
                    max_step=1.0)
    return sol.y[0]


def test_a_signal_record_interpolates_and_holds_its_ends():
    """Linear between samples; the first value before, the last after."""
    record = _record()
    expected = {-5.0: 0.0, 0.0: 0.0, 5.0: 0.025, 20.0: 0.035, 30.0: 0.02, 100.0: 0.02}
    for t, value in expected.items():
        assert float(record.at(t)) == pytest.approx(value, rel=1e-12, abs=0)
    log = RecordedSignal("log", signal_name="kla", record=record)
    assert float(log.signal_outputs(5.0, jnp.zeros(0), {}, jnp.zeros(0))["kla"]) == pytest.approx(0.025, rel=1e-12)
    assert (log.signal_names, log.input_ports, log.output_ports, log.state_size) == (("kla",), [], [], 0)


@pytest.mark.parametrize(
    ("t", "value", "message"),
    [
        ([0.0, 1.0], [0.0], r"a signal record needs t and value as 1-D arrays of one length"),
        ([0.0, math.nan], [0.0, 0.0], "a signal record holds a time or value that is not finite"),
        ([0.0, 0.0], [0.0, 1.0], "a signal record's times must increase strictly"),
    ],
)
def test_a_signal_record_refuses_bad_samples(t, value, message):
    with pytest.raises(ValueError, match=message):
        SignalRecord(t, value)


def test_a_recorded_signal_refuses_a_record_of_another_kind():
    with pytest.raises(TypeError, match=r"RecordedSignal 'log': record must be a SignalRecord\(t, value\); got tuple"):
        RecordedSignal("log", signal_name="kla", record=([0.0], [1.0]))


def test_a_signal_record_reads_back_bit_for_bit(tmp_path):
    record = SignalRecord([0.0, 1.0 / 3.0, 2.0], [120.0, 1e-17, 240.25])
    path = write_signal_record(record, tmp_path / "kla.csv")
    assert path.read_text().splitlines()[0] == "t,value"
    again = read_signal_record(path)
    assert isinstance(again, SignalRecord)
    np.testing.assert_array_equal(np.asarray(again.t), np.asarray(record.t))
    np.testing.assert_array_equal(np.asarray(again.value), np.asarray(record.value))
    with pytest.raises(FileNotFoundError, match=r"Signal record not found: .*absent\.csv"):
        read_signal_record(tmp_path / "absent.csv")
    (tmp_path / "bad.csv").write_text("t,kla\n0,1\n")
    with pytest.raises(ValueError, match=r"signal record .*bad\.csv must have exactly the columns 't' and 'value'"):
        read_signal_record(tmp_path / "bad.csv")


def test_the_recorded_kla_drives_the_tank_as_the_independent_ode(aerated):
    """A(t) of the plant solve equals SciPy's integration with the same record,
    and the bus carries the record's value at each saved time."""
    sol = aerated.solve((0.0, T_END), t_eval=T_EVAL, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(np.asarray(sol.C_named("tank", "A")), _reference(), rtol=1e-6)
    for i, t in enumerate(T_EVAL):
        assert float(aerated.signals_at(t, sol.state[i])["kla"]) == pytest.approx(
            float(np.interp(t, KLA_T, KLA)), rel=1e-12
        )


def test_a_record_written_in_minutes_is_put_on_the_plants_seconds_clock(make_cstr_plant):
    """A record whose times are in minutes drives the tank as the same record in
    seconds does, its sample times on the plant's clock."""
    minutes = SignalRecord(np.asarray(KLA_T) / 60.0, KLA, time_unit="min")
    plant = _aerated(make_cstr_plant, minutes)
    sol = plant.solve((0.0, T_END), t_eval=T_EVAL, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(np.asarray(sol.C_named("tank", "A")), _reference(), rtol=1e-6)
    np.testing.assert_allclose(plant.units["kla_log"].input_sample_times(), KLA_T, rtol=1e-15)


def test_a_records_time_unit_is_read_written_and_checked(tmp_path):
    """``t [h]`` in the header is the record's time unit, written back the same;
    a unit for the values, or a time unit that is not a time, is refused, and a
    plant with no clock cannot take a record that states one."""
    hours = SignalRecord([0.0, 1.5], [1.0, 2.0], time_unit="h")
    path = write_signal_record(hours, tmp_path / "kla.csv")
    assert path.read_text().splitlines()[0] == "t [h],value"
    again = read_signal_record(path)
    assert again.time_unit == "h"
    assert path.read_bytes() == write_signal_record(again, tmp_path / "again.csv").read_bytes()

    assert hours.clock_factor("h") == 1.0 and SignalRecord([0.0], [1.0]).clock_factor(None) == 1.0
    np.testing.assert_allclose(hours.times_on("d"), [0.0, 1.5 / 24.0], rtol=1e-15)
    assert float(hours.at(0.75 / 24.0, "d")) == pytest.approx(1.5, rel=1e-12)
    with pytest.raises(ValueError, match=r"states its times in 'h', but the plant declares no time_unit"):
        hours.clock_factor(None)
    with pytest.raises(ValueError, match=r"a signal record's time_unit must be a unit of time"):
        SignalRecord([0.0], [1.0], time_unit="kg")

    (tmp_path / "valued.csv").write_text("t [h],value [1/h]\n0,1\n")
    with pytest.raises(ValueError, match=r"states the unit '1/h' for its values"):
        read_signal_record(tmp_path / "valued.csv")
    with pytest.raises(ValueError, match=r"states its times in 'h'"):
        RecordedSignal("log", signal_name="kla", record=hours).set_time_unit(None)


def test_the_gradient_through_a_recorded_signal_matches_a_finite_difference(aerated):
    """Reverse mode through the solve to the decay constant, against a central
    difference of the same solve (the record itself is no parameter)."""
    i = next(j for j, name in enumerate(aerated.parameter_names()) if name.endswith(".k"))

    def a_end(p):
        sol = aerated.solve((0.0, T_END), params=p, t_eval=jnp.asarray([T_END]), rtol=1e-10, atol=1e-12)
        return sol.C_named("tank", "A")[0]

    params = aerated.parameter_values()
    grad = float(jax.grad(a_end)(params)[i])
    assert grad < 0.0  # more decay leaves less A
    assert grad == pytest.approx(central_fd(a_end, params, i), rel=1e-5)


def _pumped(model, record):
    """Feed ``Q = 40`` of ``A = 1`` to a splitter whose pump follows the record
    ``q`` into a tank: fed ``u``, the tank holds ``B = k V / (u + k V)``."""
    p = Plant("pumped", time_unit="s")
    p.add_unit(SetpointSplitter(name="split", model=model, output_port_flows={}, flow_signals={"pump": "q"},
                                remainder_port="rest"))
    p.add_unit(CSTRUnit(name="tank", model=model, volume=100.0, input_port_names=["inlet"],
                        conditions={"T": 293.15}))
    p.connect("split.pump", "tank")
    p.add_influent("feed", constant_feed(model, Q=40.0, t_end=1e4), to="split")
    p.add_unit(RecordedSignal("pump_log", signal_name="q", record=record))
    return p


def test_a_pump_follows_its_recorded_flow(simple_model):
    """The pump flows the record at each time and the rest of the feed passes;
    held at its last flow ``u = 10 = k V``, the tank settles at ``B = 0.5``."""
    plant = _pumped(simple_model, SignalRecord([0.0, 5.0], [30.0, 10.0]))
    y = plant.initial_state()
    for t, flow in ((0.0, 30.0), (2.5, 20.0), (50.0, 10.0)):
        streams = plant.outputs_at(t, y)
        assert float(streams[("split", "pump")].Q) == pytest.approx(flow, rel=1e-12)
        assert float(streams[("split", "rest")].Q) == pytest.approx(40.0 - flow, rel=1e-12)
    sol = plant.solve((0.0, 400.0), t_eval=jnp.asarray([400.0]), rtol=1e-10, atol=1e-12)
    assert float(sol.C_named("tank", "B")[0]) == pytest.approx(0.5, rel=1e-8)


def test_the_catalogue_reads_a_record_from_a_table_file(tmp_path):
    """``record`` is a ``table`` setting: a path relative to ``base_dir``,
    written back as the file it was read from."""
    write_signal_record(_record(), tmp_path / "kla.csv")
    kind = unit_kind("recorded_signal")
    assert {s.name: s.type for s in kind.settings} == {"signal_name": "string", "record": "table"}
    unit = build_unit("recorded_signal", "log", {"signal_name": "kla", "record": "kla.csv"}, models={},
                      base_dir=tmp_path)
    np.testing.assert_array_equal(np.asarray(unit.record.value), KLA)
    _, written = unit_settings(unit)
    assert written == {"signal_name": "kla", "record": str((tmp_path / "kla.csv").resolve())}


def test_a_recorded_signal_is_saved_as_a_table_beside_the_spec(make_cstr_plant, tmp_path):
    """Written to ``data/<unit>_record.csv``, read back into the same plant, its
    content in the fingerprint."""
    plant = _aerated(make_cstr_plant, _record())
    with pytest.raises(SpecError, match="'record' of unit 'kla_log' was read from no file; write the spec to a file"):
        plant.to_spec()
    spec = plant.to_spec(tmp_path / "plant.yaml")
    table = tmp_path / "data" / "kla_log_record.csv"
    assert spec["units"]["kla_log"]["record"] == "data/kla_log_record.csv"
    assert spec["files"]["data/kla_log_record.csv"] == spec_inputs(tmp_path / "plant.yaml")["table:kla_log.record"]
    assert spec["files"]["data/kla_log_record.csv"] == hashlib.sha256(table.read_bytes()).hexdigest()
    again = Plant.from_spec(tmp_path / "plant.yaml")
    y = plant.initial_state().at[:].add(0.3)
    for t in (5.0, 20.0, 45.0):
        assert float(again.signals_at(t, y)["kla"]) == float(plant.signals_at(t, y)["kla"])
        np.testing.assert_array_equal(np.asarray(again.derivative(y, t=t)), np.asarray(plant.derivative(y, t=t)))
    assert again.to_spec(tmp_path / "plant.yaml") == spec
    before = spec_fingerprint(tmp_path / "plant.yaml")
    write_signal_record(SignalRecord([0.0, 1.0], [0.0, 0.1]), table)
    assert spec_fingerprint(tmp_path / "plant.yaml") != before
    assert spec_changes(tmp_path / "plant.yaml") == ["data/kla_log_record.csv has changed"]
