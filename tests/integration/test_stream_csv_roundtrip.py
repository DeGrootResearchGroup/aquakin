"""A stream written with ``to_csv`` reads back as the same stream (#1611, step 1).

``StreamSeries.to_csv`` heads each column with its name and unit (``t [h]``,
``SI [kg_COD/m3]``); ``read_influent_csv`` must read the columns by those names,
in those units, and return the series in the model's own units. Every shipped
model is written on its own clock and on two others, plainly and with its first
species in a unit a thousand times or a thousandth its own, and read back. ``t``, ``Q`` and
``C`` must be what was written, converted by factors this module states itself
(seconds per time unit, a factor of 1000 per prefix), not by the library's
unit reader. A header read in the wrong order or in the wrong unit shows here
(#1641: an ASM1 stream read in the BSM1 order took its flow from SALK).

Every column holds its own values, so a column read under another name cannot
pass. The conversions are one multiplication each way, so the comparison is to
``1e-14``.
"""

import csv
import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import CSTRUnit, Plant, StreamSeries
from aquakin.plant.influent import read_influent_csv
from aquakin.schema.loader import load_model, shipped_model_names

#: Seconds per unit of each clock a stream is written on.
SECONDS = {"s": 1.0, "min": 60.0, "h": 3600.0, "d": 86400.0}
#: The clocks each model's stream is written on, besides its own.
CLOCKS = ("h", "min")
RTOL = 1e-14


def _rescaled(unit: str) -> str | None:
    """``unit`` with its mass or mole prefix changed by a factor of 1000
    (``g`` -> ``kg``, ``kg`` -> ``g``, ``mol`` -> ``mmol``), or ``None`` when it
    has none (the model's declared units are read, never a species' name)."""
    if unit.startswith("kg"):
        return unit[1:]
    if unit.startswith("g"):
        return "k" + unit
    if unit.startswith("mol"):
        return "m" + unit
    return None


def _stream(model, clock):
    """Two samples in which every column holds a value of its own."""
    n = model.n_species
    C = jnp.asarray([[10.0 + i for i in range(n)], [20.0 + i for i in range(n)]])
    return StreamSeries(
        t=jnp.asarray([0.0, 0.5]),
        Q=jnp.asarray([18446.0, 18000.5]),
        C=C,
        model=model,
        _requested_time_unit=None if clock == model.time_unit else clock,
    )


CASES = [
    (name, clock, scaled)
    for name in shipped_model_names()
    for clock in (None, *CLOCKS)
    for scaled in (False, True)
]


@pytest.mark.parametrize(("name", "clock", "scaled"), CASES)
def test_a_stream_reads_back_from_its_csv(name, clock, scaled, tmp_path):
    """``t`` on the model's clock, ``Q`` per its time unit and ``C`` in its
    species' units, from a stream written on ``clock`` with (``scaled``) the
    first species in a unit 1000 times or 1/1000 its own."""
    model = load_model(name)
    clock = clock or model.time_unit
    stream = _stream(model, clock)
    first = model.species[0]
    units = None
    if scaled:
        other = _rescaled(model.species_units[first])
        assert other is not None, f"{name}: {first} has no prefix to scale"
        units = {first: other}
    path = tmp_path / "stream.csv"
    stream.to_csv(path, units=units)
    if scaled:
        # The file holds the first species rescaled, so reading it back tests
        # the conversion rather than a column written as it was.
        with open(path, newline="", encoding="utf-8") as fh:
            header, row = next(csv.reader(fh)), next(csv.reader(fh))
        column = next(i for i, h in enumerate(header) if h.split(" [")[0] == first)
        ratio = float(row[column]) / float(stream.C[0, 0])
        assert ratio == pytest.approx(1e3, rel=RTOL) or ratio == pytest.approx(1e-3, rel=RTOL)
    back = read_influent_csv(path, model)

    to_model = SECONDS[clock] / SECONDS[model.time_unit]
    expected_C = np.array(stream.C)
    np.testing.assert_allclose(back.t, np.asarray(stream.t) * to_model, rtol=RTOL, atol=0)
    np.testing.assert_allclose(back.Q, np.asarray(stream.Q) / to_model, rtol=RTOL, atol=0)
    np.testing.assert_allclose(back.C, expected_C, rtol=RTOL, atol=0)


@pytest.mark.parametrize("units_in_columns", [True, False])
def test_a_streams_temperature_reads_back_from_its_csv(units_in_columns, tmp_path):
    """The temperature was left out, so a plant fed from the file ran at its
    tanks' own; a stream without one still writes no column."""
    model = load_model("asm1")
    plain = _stream(model, model.time_unit)
    warm = dataclasses.replace(plain, T=jnp.asarray([283.15, 285.0]))
    path = tmp_path / "stream.csv"
    warm.to_csv(path, units_in_columns=units_in_columns)
    back = read_influent_csv(path, model)
    np.testing.assert_array_equal(back.T, warm.T)
    np.testing.assert_array_equal(back.C, warm.C)
    assert warm.to_dataframe().attrs["units"]["T"] == "K"
    plain.to_csv(path)
    assert read_influent_csv(path, model).T is None


@pytest.mark.parametrize("clock", ["d", "h"])
@pytest.mark.parametrize("asked", [None, "d", "h"])
def test_a_solved_streams_flow_reads_back_whatever_clocks_the_plant_and_the_solve_have(
    clock, asked, tmp_path
):
    """A solve's ``time_unit`` moves the times, not the flow, which stays per the
    plant's clock: a flow with no unit beside ``t [h]`` was read as per hour, 24
    times too large. The header states both now, and a frame lists the flow's unit
    beside the species'. 480 m3/d for a day, into a model per day."""
    model = load_model("asm1")
    plant = Plant("tank", time_unit=clock)
    plant.add_unit(
        CSTRUnit("tank", model, volume=300.0, input_port_names=["in"], conditions=model.condition_defaults())
    )
    plant.add_influent("feed", model.influent({"SS": 60.0}, Q=480.0), to="tank.in")
    end = SECONDS["d"] / SECONDS[asked or clock]
    solution = plant.solve((0.0, end), t_eval=jnp.asarray([0.0, end]), time_unit=asked)
    stream = plant.stream(solution, "tank.out")
    path = tmp_path / "effluent.csv"
    stream.to_csv(path)
    header = path.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert header[:2] == [f"t [{asked or clock}]", f"Q [m3/{clock}]"]
    back = read_influent_csv(path, model)
    np.testing.assert_allclose(back.t, [0.0, 1.0], rtol=1e-12)
    np.testing.assert_allclose(back.Q, 480.0, rtol=1e-12)
    np.testing.assert_allclose(back.C, stream.C, rtol=RTOL, atol=0)
    frame = stream.to_dataframe()
    assert "Q" in frame.columns and frame.attrs["units"]["Q"] == f"m3/{clock}"
