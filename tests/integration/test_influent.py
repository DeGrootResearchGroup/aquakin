"""Tests for influent CSV / text parsing."""

import re

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant.influent import (
    InfluentSeries,
    _influent_from_text,
    _looks_like_header,
    _tokenize,
    load_bsm1_influent,
    load_bsm2_influent,
    read_influent_csv,
)


def _csv_text(model):
    # One header row + two data rows, in the default BSM1 column order.
    from aquakin.plant.influent import _BSM1_COLUMN_ORDER

    header = ",".join(_BSM1_COLUMN_ORDER)
    zeros = dict.fromkeys(_BSM1_COLUMN_ORDER, 0.0)
    rows = []
    for i, tval in enumerate((0.0, 0.25)):
        vals = dict(zeros, t=tval, Q=18000.0 + i, SNH=30.0, SS=70.0)
        rows.append(",".join(f"{vals[c]:g}" for c in _BSM1_COLUMN_ORDER))
    return header + "\n" + "\n".join(rows) + "\n"


def test_influent_constant_is_zero_based(asm1):
    """``model.influent`` builds a zero-based constant feed: only the named
    species are present, everything else is absent (not at its YAML default)."""
    from aquakin.plant.influent import InfluentSeries

    inf = asm1.influent({"SS": 60.0, "SNH": 25.0}, Q=18446.0)
    assert isinstance(inf, InfluentSeries)
    # Constant over time: same stream at any t.
    s0 = inf.at(0.0)
    s5 = inf.at(5.0e3)
    assert float(s0.Q) == pytest.approx(18446.0)
    assert float(s5.Q) == pytest.approx(18446.0)
    assert float(s0.C[asm1.species_index["SS"]]) == pytest.approx(60.0)
    assert float(s0.C[asm1.species_index["SNH"]]) == pytest.approx(25.0)
    # Unlisted species are zero (would be nonzero if defaults leaked in).
    assert float(s0.C[asm1.species_index["XI"]]) == 0.0
    assert float(s0.C[asm1.species_index["SALK"]]) == 0.0


def test_influent_carries_temperature(asm1):
    inf = asm1.influent({"SS": 400.0}, Q=2.0, T=288.15)
    s = inf.at(1.0)
    assert s.scalars.get("T") is not None
    assert float(s.scalars["T"]) == pytest.approx(288.15)
    # No T given -> temperature-agnostic.
    assert asm1.influent(SS=400.0, Q=2.0).at(1.0).scalars.get("T") is None


def test_influent_series_constant_classmethod(asm1):
    """``InfluentSeries.constant`` is the same builder as ``model.influent``."""
    from aquakin.plant.influent import InfluentSeries

    a = asm1.influent({"SS": 60.0}, Q=100.0)
    b = InfluentSeries.constant(asm1, {"SS": 60.0}, Q=100.0)
    assert jnp.allclose(a.C, b.C)
    assert jnp.allclose(a.Q, b.Q)


def test_influent_base_defaults_keeps_reference_values(asm1):
    """base='defaults' starts from the YAML reference composition."""
    inf = asm1.influent({"SS": 60.0}, Q=100.0, base="defaults")
    s = inf.at(0.0)
    # XI keeps its (nonzero) YAML default under base='defaults'.
    assert float(s.C[asm1.species_index["XI"]]) == pytest.approx(
        float(asm1.default_concentrations()[asm1.species_index["XI"]])
    )


def test_tokenize_matches_the_positional_and_headered_parsers():
    """The single tokenizer reproduces both call sites: comma-count-aware when a
    field count is expected, comma-if-present otherwise, explicit delimiter wins."""
    # No delimiter, count expected: comma-split iff it yields the count.
    assert _tokenize("1, 2 ,3", None, expected_n=3) == ["1", "2", "3"]
    assert _tokenize("1 2 3", None, expected_n=3) == ["1", "2", "3"]
    # Comma count mismatch -> fall back to whitespace.
    assert _tokenize("1,2 3", None, expected_n=3) == ["1,2", "3"]
    # No count required: comma-split only when a comma is present (the old
    # ``_split_row`` contract used by the headered-table parser).
    assert _tokenize("1, 2, 3", None) == ["1", "2", "3"]
    assert _tokenize("1 2 3", None) == ["1", "2", "3"]
    # Explicit delimiter is used verbatim (count ignored).
    assert _tokenize("a;b;c", ";", expected_n=99) == ["a", "b", "c"]


def test_looks_like_header_distinguishes_names_from_numbers():
    assert _looks_like_header("t, SS, Q") is True
    assert _looks_like_header("0.0 1.0 2.0") is False
    # Scientific notation contains a letter but parses numerically -> data.
    assert _looks_like_header("1e5 2.0 3") is False
    # Pure symbols, no letters -> not a header.
    assert _looks_like_header("0, 0, 0") is False


def test_influent_from_text_parses_without_a_file(asm1):
    series = _influent_from_text(_csv_text(asm1), asm1)
    assert series.t.shape == (2,)
    assert series.C.shape == (2, asm1.n_species)
    assert float(series.Q[0]) == pytest.approx(18000.0)
    assert float(series.C[0, asm1.species_index["SNH"]]) == pytest.approx(30.0)


def test_read_influent_csv_matches_text(asm1, tmp_path):
    text = _csv_text(asm1)
    p = tmp_path / "inf.csv"
    p.write_text(text)
    from_file = read_influent_csv(p, asm1)
    from_text = _influent_from_text(text, asm1)
    assert jnp.allclose(from_file.C, from_text.C)
    assert jnp.allclose(from_file.Q, from_text.Q)


def test_read_influent_csv_missing_file(asm1, tmp_path):
    with pytest.raises(FileNotFoundError, match="Influent file not found"):
        read_influent_csv(tmp_path / "nope.csv", asm1)


def test_influent_from_text_captures_T_column(asm1):
    """A 'T' column is captured into InfluentSeries.T (in the file's units);
    its absence leaves T = None."""
    from aquakin.plant.influent import _BSM1_COLUMN_ORDER

    order = _BSM1_COLUMN_ORDER + ["T"]
    header = ",".join(order)
    zeros = dict.fromkeys(order, 0.0)
    rows = []
    for tval, temp in ((0.0, 285.15), (0.25, 289.15)):
        vals = dict(zeros, t=tval, Q=18000.0, T=temp)
        rows.append(",".join(f"{vals[c]:g}" for c in order))
    text = header + "\n" + "\n".join(rows) + "\n"
    series = _influent_from_text(text, asm1, column_order=order)
    assert series.T is not None
    assert float(series.T[0]) == pytest.approx(285.15)
    assert float(series.T[1]) == pytest.approx(289.15)
    # No T column -> T is None (default, back-compatible).
    assert _influent_from_text(_csv_text(asm1), asm1).T is None


def test_load_bsm2_influent_carries_temperature_kelvin(asm1):
    """The BSM2 influent files carry a temperature column; load_bsm2_influent
    returns it in Kelvin (the degC file values + 273.15), seasonally varying."""
    for profile in ("dry", "rain", "storm"):
        inf = load_bsm2_influent(profile, asm1)
        assert inf.T is not None
        assert inf.T.shape == inf.t.shape
        # 11.5-18.5 degC window -> ~284.6-291.7 K.
        assert 283.0 < float(inf.T.min()) < float(inf.T.max()) < 293.0
        # at(t) interpolates the temperature onto the returned stream.
        s = inf.at(jnp.asarray(7.0))
        assert s.scalars.get("T") is not None and 285.0 < float(s.scalars["T"]) < 291.0


def test_load_bsm1_influent_has_no_temperature(asm1):
    """BSM1 files have no temperature column, so T stays None (back-compatible)."""
    assert load_bsm1_influent("dry", asm1).T is None


@pytest.mark.parametrize("profile", ["dry", "rain", "storm"])
def test_load_bsm1_influent_no_tempfile(asm1, profile, monkeypatch):
    # The package data must be parsed directly from text; loading must not
    # create a temporary file (the old disk round-trip).
    import tempfile

    def _boom(*a, **k):
        raise AssertionError("load_bsm1_influent must not use a tempfile")

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", _boom)
    series = load_bsm1_influent(profile, asm1)
    assert series.t.shape[0] > 1
    assert series.C.shape[1] == asm1.n_species


# --------------------------------------------------------------------------- #
# InfluentSeries.__post_init__ shape validation
# --------------------------------------------------------------------------- #


def test_influent_series_rejects_2d_t(asm1):
    """A 2-D ``t`` array is rejected."""
    from aquakin.plant.influent import InfluentSeries

    t = jnp.zeros((2, 1))
    Q = jnp.zeros(2)
    C = jnp.zeros((2, asm1.n_species))
    with pytest.raises(ValueError, match="t must be 1-D"):
        InfluentSeries(t=t, Q=Q, C=C, model=asm1)


def test_influent_series_rejects_mismatched_Q_shape(asm1):
    """``Q`` whose shape differs from ``t`` is rejected."""
    from aquakin.plant.influent import InfluentSeries

    t = jnp.zeros(2)
    Q = jnp.zeros(3)
    C = jnp.zeros((2, asm1.n_species))
    with pytest.raises(ValueError, match=r"Q shape .* does not match t shape"):
        InfluentSeries(t=t, Q=Q, C=C, model=asm1)


def test_influent_series_rejects_wrong_C_rows(asm1):
    """A ``C`` whose row count differs from ``t`` (or is not 2-D) is rejected."""
    from aquakin.plant.influent import InfluentSeries

    t = jnp.zeros(2)
    Q = jnp.zeros(2)
    C = jnp.zeros((3, asm1.n_species))  # 3 rows vs 2 times
    with pytest.raises(ValueError, match=r"C shape .* expected \(2, n_species\)"):
        InfluentSeries(t=t, Q=Q, C=C, model=asm1)


def test_influent_series_rejects_wrong_species_columns(asm1):
    """A ``C`` with the wrong number of species columns is rejected."""
    from aquakin.plant.influent import InfluentSeries

    t = jnp.zeros(2)
    Q = jnp.zeros(2)
    C = jnp.zeros((2, asm1.n_species + 1))  # one column too many
    with pytest.raises(ValueError, match="species columns but model has"):
        InfluentSeries(t=t, Q=Q, C=C, model=asm1)


def test_influent_series_rejects_mismatched_T_shape(asm1):
    """A ``T`` whose shape differs from ``t`` is rejected."""
    from aquakin.plant.influent import InfluentSeries

    t = jnp.zeros(2)
    Q = jnp.zeros(2)
    C = jnp.zeros((2, asm1.n_species))
    T = jnp.zeros(3)
    with pytest.raises(ValueError, match=r"T shape .* does not match t shape"):
        InfluentSeries(t=t, Q=Q, C=C, model=asm1, T=T)


# --------------------------------------------------------------------------- #
# _influent_from_text positional-parser validation
# --------------------------------------------------------------------------- #


def test_influent_from_text_rejects_wrong_field_count(asm1):
    """A data row with the wrong number of fields is rejected."""
    from aquakin.plant.influent import _BSM1_COLUMN_ORDER

    header = ",".join(_BSM1_COLUMN_ORDER)
    bad_row = ",".join(["0.0"] * (len(_BSM1_COLUMN_ORDER) - 1))  # one field short
    text = header + "\n" + bad_row + "\n"
    with pytest.raises(ValueError, match="fields but"):
        _influent_from_text(text, asm1)


def test_influent_from_text_rejects_non_numeric_field(asm1):
    """A non-numeric field in a data row is rejected. The first row must parse
    as data (a non-numeric first row is swallowed as a column-name header), so a
    good row precedes the bad one."""
    from aquakin.plant.influent import _BSM1_COLUMN_ORDER

    header = ",".join(_BSM1_COLUMN_ORDER)
    good = ",".join(["0.0"] * len(_BSM1_COLUMN_ORDER))
    bad_vals = ["0.0"] * len(_BSM1_COLUMN_ORDER)
    bad_vals[1] = "not_a_number"
    text = header + "\n" + good + "\n" + ",".join(bad_vals) + "\n"
    with pytest.raises(ValueError, match="non-numeric field"):
        _influent_from_text(text, asm1)


def test_influent_from_text_rejects_no_data_rows(asm1):
    """Text with no data rows (only comments) is rejected."""
    text = "# just a comment\n# and another\n"
    with pytest.raises(ValueError, match="contained no data rows"):
        _influent_from_text(text, asm1, source="<empty>")


def test_influent_from_text_requires_Q_column(asm1):
    """A ``column_order`` without a 'Q' column is rejected."""
    order = [c for c in ["t", "SS", "SNH"] if c != "Q"]  # no Q
    header = ",".join(order)
    text = header + "\n" + ",".join(["0.0"] * len(order)) + "\n"
    with pytest.raises(ValueError, match="column_order must contain 'Q'"):
        _influent_from_text(text, asm1, column_order=order)


def test_influent_from_text_requires_all_species_columns(asm1):
    """A ``column_order`` missing a model species column is rejected."""
    order = ["t", "Q", "SS"]  # missing most ASM1 species
    header = ",".join(order)
    text = header + "\n" + ",".join(["0.0"] * len(order)) + "\n"
    with pytest.raises(ValueError, match="missing species column"):
        _influent_from_text(text, asm1, column_order=order)


# --------------------------------------------------------------------------- #
# _influent_from_column_map (headered-table) validation
# --------------------------------------------------------------------------- #


def test_column_map_rejects_non_numeric_field(asm1):
    """A non-numeric data field in a column_map-parsed table is rejected."""
    text = "time,flow\n0.0,oops\n"
    column_map = {"t": "time", "Q": "flow"}
    with pytest.raises(ValueError, match="non-numeric field"):
        _influent_from_text(text, asm1, column_map=column_map)


def test_column_map_requires_header_and_data(asm1):
    """A column_map table with a header but no data rows is rejected."""
    text = "time,flow\n"  # header only, no data
    column_map = {"t": "time", "Q": "flow"}
    with pytest.raises(ValueError, match="header row and at least one data row"):
        _influent_from_text(text, asm1, column_map=column_map)


def test_column_map_requires_t_and_Q_roles(asm1):
    """A column_map missing the required 't'/'Q' roles is rejected."""
    text = "time,flow\n0.0,1.0\n"
    column_map = {"t": "time"}  # no 'Q' role
    with pytest.raises(ValueError, match="column_map must map the 'Q' role"):
        _influent_from_text(text, asm1, column_map=column_map)


def test_column_map_rejects_role_missing_from_header(asm1):
    """A column_map role pointing at a header name not in the file is rejected."""
    text = "time,flow\n0.0,1.0\n"
    column_map = {"t": "time", "Q": "missing_col"}
    with pytest.raises(ValueError, match="is not in the file header"):
        _influent_from_text(text, asm1, column_map=column_map)


# --------------------------------------------------------------------------- #
# load_bsm1_influent / load_bsm2_influent profile + missing-file validation
# --------------------------------------------------------------------------- #


def test_load_bsm1_influent_rejects_bad_profile(asm1):
    with pytest.raises(ValueError, match="profile must be 'dry', 'rain', or 'storm'"):
        load_bsm1_influent("sunny", asm1)


def test_load_bsm2_influent_rejects_bad_profile(asm1):
    with pytest.raises(ValueError, match="profile must be 'dry', 'rain', or 'storm'"):
        load_bsm2_influent("sunny", asm1)


def test_load_bsm1_influent_missing_file(asm1, monkeypatch):
    """A valid profile whose package-data file is absent raises FileNotFoundError."""
    import aquakin.plant.influent as influent_mod

    class _FakeResource:
        def __truediv__(self, other):
            return self

        def is_file(self):
            return False

    monkeypatch.setattr(influent_mod, "files", lambda pkg: _FakeResource())
    with pytest.raises(FileNotFoundError, match="BSM1 influent file"):
        load_bsm1_influent("dry", asm1)


def test_load_bsm2_influent_missing_file(asm1, monkeypatch):
    """A valid profile whose package-data file is absent raises FileNotFoundError."""
    import aquakin.plant.influent as influent_mod

    class _FakeResource:
        def __truediv__(self, other):
            return self

        def is_file(self):
            return False

    monkeypatch.setattr(influent_mod, "files", lambda pkg: _FakeResource())
    with pytest.raises(FileNotFoundError, match="BSM2 influent file"):
        load_bsm2_influent("dry", asm1)


# ----- a record run past its ends warns ------------------------------------


def _ramp_plant(simple_model, t_end=100.0, t_start=0.0):
    """One CSTR on the decay model fed by a record whose flow ramps from 5 to 15
    over ``[t_start, t_end]`` (plant clock: seconds)."""
    from aquakin.plant import CSTRUnit, InfluentSeries, Plant

    plant = Plant("ramp", time_unit="s")
    plant.add_unit(
        CSTRUnit(name="tank", model=simple_model, volume=100.0, input_port_names=["inlet"],
                 conditions={"T": 293.15})
    )
    record = InfluentSeries(
        t=jnp.asarray([t_start, t_end]),
        Q=jnp.asarray([5.0, 15.0]),
        C=jnp.asarray([[1.0, 0.0], [1.0, 0.0]]),
        model=simple_model,
    )
    plant.add_influent("ramp_feed", record, to="tank.inlet")
    return plant


def _range_warnings(record):
    from aquakin.plant import InfluentRangeWarning

    return [w for w in record if issubclass(w.category, InfluentRangeWarning)]


def test_solve_past_the_last_sample_warns_once_naming_the_influent(simple_model):
    """A solve that ends after a time-varying record's last sample warns once,
    naming the influent, the record's range and the requested span; following
    its advice (a record covering the span) silences it."""
    import warnings

    from aquakin.plant import InfluentRangeWarning

    plant = _ramp_plant(simple_model)
    with pytest.warns(InfluentRangeWarning) as record:
        plant.solve(t_span=(0.0, 150.0))
    (w,) = _range_warnings(record)
    message = str(w.message)
    assert "'ramp_feed'" in message
    assert "t = 0 to 100" in message
    assert "t = 0 to 150" in message
    assert "last sample" in message

    covered = _ramp_plant(simple_model, t_end=150.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", InfluentRangeWarning)
        sol = covered.solve(t_span=(0.0, 150.0))
    assert float(sol.t[-1]) == pytest.approx(150.0, rel=1e-12)


def test_solve_before_the_first_sample_warns(simple_model):
    """A solve starting before a record's first sample warns about the start."""
    from aquakin.plant import InfluentRangeWarning

    plant = _ramp_plant(simple_model, t_start=10.0, t_end=100.0)
    with pytest.warns(InfluentRangeWarning, match="before its first sample") as record:
        plant.solve(t_span=(0.0, 50.0))
    (w,) = _range_warnings(record)
    assert "t = 10 to 100" in str(w.message)


def test_solve_within_the_record_does_not_warn(simple_model):
    """The absence of the warning is the property under test: a span inside the
    record, and a constant feed (two equal samples, or ``InfluentSeries.constant``)
    run far past its samples, do not warn."""
    import warnings

    from aquakin.plant import CSTRUnit, InfluentRangeWarning, InfluentSeries, Plant

    plant = _ramp_plant(simple_model)
    flat = Plant("flat", time_unit="s")
    flat.add_unit(CSTRUnit(name="tank", model=simple_model, volume=100.0,
                           input_port_names=["inlet"], conditions={"T": 293.15}))
    flat.add_influent(
        "flat_feed",
        InfluentSeries(t=jnp.asarray([0.0, 10.0]), Q=jnp.asarray([10.0, 10.0]),
                       C=jnp.asarray([[1.0, 0.0], [1.0, 0.0]]), model=simple_model),
        to="tank.inlet",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", InfluentRangeWarning)
        plant.solve(t_span=(0.0, 100.0))
        flat.solve(t_span=(0.0, 500.0))


def test_solve_sensitivity_past_the_last_sample_warns(simple_model):
    """The forward-sensitivity solve checks the span too."""
    from aquakin.plant import InfluentRangeWarning

    plant = _ramp_plant(simple_model)
    with pytest.warns(InfluentRangeWarning, match="'ramp_feed'"):
        plant.solve_sensitivity(
            plant.default_parameters(), ["simple_decay.A_to_B.k"], t_span=(0.0, 150.0)
        )


def test_traced_records_warn_only_when_their_range_is_known(simple_model):
    """Under a trace (a record built inside ``jax.jit``) a record whose values are
    traced cannot be shown constant, so a span past its concrete range warns;
    a record whose sample times are traced has no range to compare, so it does
    not warn."""
    import warnings

    import jax

    from aquakin.plant import InfluentRangeWarning
    from aquakin.plant.influent import InfluentSeries, warn_if_outside_records

    C = jnp.asarray([[1.0, 0.0], [1.0, 0.0]])
    t = jnp.asarray([0.0, 100.0])  # built outside the trace, so concrete inside it

    @jax.jit
    def traced_values(Q):
        record = InfluentSeries(t=t, Q=Q, C=C, model=simple_model)
        warn_if_outside_records({"feed": record}, 0.0, 150.0, "s")
        return Q

    @jax.jit
    def traced_times(times):
        record = InfluentSeries(t=times, Q=jnp.asarray([5.0, 15.0]), C=C, model=simple_model)
        warn_if_outside_records({"feed": record}, 0.0, 150.0, "s")
        return times

    with pytest.warns(InfluentRangeWarning, match="t = 0 to 100 s"):
        traced_values(jnp.asarray([10.0, 10.0]))
    with warnings.catch_warnings():
        warnings.simplefilter("error", InfluentRangeWarning)
        traced_times(jnp.asarray([0.0, 100.0]))


def _comma_decimal(text: str) -> str:
    """``text`` as a spreadsheet saves a CSV where the decimal mark is a comma."""
    return text.replace(",", ";").replace(".", ",")


def test_an_influent_saved_with_decimal_commas_reads_as_the_same_feed(asm1, tmp_path):
    """The positional reader, the headered table and a column map each read the
    ``;``-separated, decimal-comma form to exactly the standard form's values."""
    from aquakin.plant.influent import read_influent_table, write_influent_table

    text = _csv_text(asm1).replace("0.25", "0.125")  # a fractional time
    standard = _influent_from_text(text, asm1)
    comma = _influent_from_text(_comma_decimal(text), asm1)
    assert float(comma.t[1]) == 0.125
    for field in ("t", "Q", "C"):
        np.testing.assert_array_equal(getattr(comma, field), getattr(standard, field))

    feed = asm1.influent({"SS": 60.5, "SNH": 25.25}, Q=18446.5)
    table = write_influent_table(feed, tmp_path / "a.csv")
    saved = tmp_path / "b.csv"
    saved.write_text(_comma_decimal(table.read_text()))
    a, b = read_influent_table(table, asm1), read_influent_table(saved, asm1)
    for field in ("t", "Q", "C"):
        np.testing.assert_array_equal(getattr(b, field), getattr(a, field))
    assert float(b.Q[0]) == 18446.5

    lab = tmp_path / "lab.csv"
    lab.write_text("day;flow;ammonia\n0,5;100,25;30,5\n1;101;31\n")
    mapped = read_influent_csv(lab, asm1, column_map={"t": "day", "Q": "flow", "SNH": "ammonia"})
    np.testing.assert_array_equal(mapped.t, [0.5, 1.0])
    np.testing.assert_array_equal(mapped.Q, [100.25, 101.0])
    np.testing.assert_array_equal(mapped.C[:, asm1.species_index["SNH"]], [30.5, 31.0])
    # A ";" given as the delimiter reads decimal commas too.
    explicit = read_influent_csv(lab, asm1, column_map={"t": "day", "Q": "flow"}, delimiter=";")
    np.testing.assert_array_equal(explicit.Q, mapped.Q)


def test_a_steady_state_read_outside_the_record_warns_at_its_time(simple_model):
    """``steady_state(influent_time=...)`` after a time-varying record's last
    sample warns once, naming the influent, the record's range and the single
    time it is read at; following the advice (a time inside the record) is
    silent and gives the closed-form steady state of the feed read there."""
    import warnings

    from aquakin.plant import InfluentRangeWarning

    plant = _ramp_plant(simple_model)
    with pytest.warns(InfluentRangeWarning) as record:
        plant.steady_state(influent_time=500.0)
    (w,) = _range_warnings(record)
    message = str(w.message)
    assert "'ramp_feed'" in message and "t = 0 to 100 s" in message
    assert "is read at t = 500 s, after its last sample" in message

    with pytest.warns(InfluentRangeWarning, match=r"is read at t = -5 s, before its first sample"):
        plant.steady_state(influent_time=-5.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error", InfluentRangeWarning)
        ss = plant.steady_state(influent_time=50.0)
    # Q(50) = 10 into V = 100 at k = 0.1: A = D / (D + k) with D = Q / V = 0.1.
    # Q(50) = 10 into V = 100 at k = 0.1: D = Q / V = 0.1, A = D / (D + k) and
    # B = k A / D. The steady solve stops at a scaled residual of 1e-6 and the
    # slowest rate is 0.1, so the state is good to about 1e-5.
    np.testing.assert_allclose(np.asarray(ss.state), [0.5, 0.5], rtol=1e-4)


# --------------------------------------------------------------------------- #
# Headers read by name, blank cells kept in place (#1469)
# --------------------------------------------------------------------------- #


def _distinct_feed(model):
    """A two-sample feed with temperature in which every column holds its own
    value, so a column read under the wrong name cannot go unnoticed."""
    from aquakin.plant.influent import InfluentSeries

    n = model.n_species
    C = jnp.asarray([[10.0 + i for i in range(n)], [20.0 + i for i in range(n)]])
    return InfluentSeries(
        t=jnp.asarray([0.0, 0.5]),
        Q=jnp.asarray([18446.0, 18000.5]),
        C=C,
        model=model,
        T=jnp.asarray([288.15, 290.65]),
    )


@pytest.mark.parametrize("decimal_comma", [False, True], ids=["standard", "decimal-comma"])
def test_read_influent_csv_reads_back_write_influent_table(asm1, tmp_path, decimal_comma):
    """A table from ``write_influent_table`` (header ``t,Q,T,SI,...``) read with
    ``read_influent_csv`` gives back exactly the written ``t``, ``Q``, ``T`` and
    concentrations: the header names the columns, not the BSM1 position order.
    The ``;``-separated, decimal-comma form a spreadsheet saves reads the same."""
    from aquakin.plant.influent import write_influent_table

    feed = _distinct_feed(asm1)
    path = write_influent_table(feed, tmp_path / "inf.csv")
    if decimal_comma:
        path.write_text(_comma_decimal(path.read_text()))
    back = read_influent_csv(path, asm1)
    for field in ("t", "Q", "T", "C"):
        np.testing.assert_array_equal(getattr(back, field), getattr(feed, field))


def test_read_influent_csv_maps_a_model_header_in_any_order(asm1, tmp_path):
    """A whitespace-separated file whose header names ``Q``, the species in
    reverse and ``t`` last is read by those names."""
    names = ["Q", *reversed(asm1.species), "t"]
    values = {"Q": 500.0, "t": 2.0, **{sp: 1.0 + i for i, sp in enumerate(asm1.species)}}
    path = tmp_path / "inf.txt"
    path.write_text(" ".join(names) + "\n" + " ".join(f"{values[c]:g}" for c in names) + "\n")
    series = read_influent_csv(path, asm1)
    assert float(series.Q[0]) == 500.0
    assert float(series.t[0]) == 2.0
    np.testing.assert_array_equal(series.C[0], [1.0 + i for i in range(asm1.n_species)])


def test_read_influent_csv_reads_headerless_and_foreign_header_files_by_position(asm1, tmp_path):
    """With no header, or a header of names that are not the model's, the
    columns are read by position in the BSM1 order (``t``, the species, ``Q``
    last), as before."""
    from aquakin.plant.influent import _BSM1_COLUMN_ORDER

    row = ",".join(str(float(i)) for i in range(len(_BSM1_COLUMN_ORDER)))
    foreign = ",".join(f"col{i}" for i in range(len(_BSM1_COLUMN_ORDER)))
    expected_C = [float(_BSM1_COLUMN_ORDER.index(sp)) for sp in asm1.species]
    for name, text in (("bare.csv", row + "\n"), ("foreign.csv", foreign + "\n" + row + "\n")):
        path = tmp_path / name
        path.write_text(text)
        series = read_influent_csv(path, asm1)
        assert float(series.t[0]) == 0.0
        assert float(series.Q[0]) == float(len(_BSM1_COLUMN_ORDER) - 1)
        np.testing.assert_array_equal(series.C[0], expected_C)


def test_read_influent_csv_refuses_a_column_order_the_header_contradicts(asm1, tmp_path):
    """A ``column_order`` that disagrees with a header naming the model's
    columns is refused rather than one of them silently winning."""
    from aquakin.plant.influent import _BSM1_COLUMN_ORDER, write_influent_table

    path = write_influent_table(_distinct_feed(asm1), tmp_path / "inf.csv")
    with pytest.raises(ValueError, match="disagrees with column_order"):
        read_influent_csv(path, asm1, column_order=[*_BSM1_COLUMN_ORDER, "T"])


def _mixed_header_table(asm1, tmp_path):
    """A table of :func:`_distinct_feed` in the BSM1 column count, with the
    header's ``SNH`` misspelled ``NH4`` (``t,Q,SI,...`` order, not BSM1's)."""
    import dataclasses

    from aquakin.plant.influent import write_influent_table

    feed = dataclasses.replace(_distinct_feed(asm1), T=None)
    path = write_influent_table(feed, tmp_path / "inf.csv")
    header, rest = path.read_text().split("\n", 1)
    path.write_text(header.replace("SNH", "NH4") + "\n" + rest)
    return feed, path


def _same_feed(series, feed):
    for field in ("t", "Q", "C"):
        np.testing.assert_array_equal(getattr(series, field), getattr(feed, field))


def test_a_header_mixing_species_with_unknown_names_is_refused(asm1, tmp_path):
    """One misspelled species in an otherwise named header is refused, naming
    it (issue #1688): the file used to be read in the BSM1 order, so the flow
    came from the ``SALK`` column. Each remedy the message gives (rename the
    column, ``column_order``, ``column_map``) reads the feed as written."""
    feed, path = _mixed_header_table(asm1, tmp_path)
    with pytest.raises(ValueError, match=r"names it does not know: \['NH4'\]\. Rename") as err:
        read_influent_csv(path, asm1)
    assert "column_order=" in str(err.value) and "column_map=" in str(err.value)

    order = ["t", "Q", *asm1.species]
    _same_feed(read_influent_csv(path, asm1, column_order=order), feed)
    mapping = {name: name for name in order} | {"SNH": "NH4"}
    _same_feed(read_influent_csv(path, asm1, column_map=mapping), feed)
    path.write_text(path.read_text().replace("NH4", "SNH"))
    _same_feed(read_influent_csv(path, asm1), feed)


@pytest.mark.parametrize("missing", ["t", "Q"])
def test_a_header_of_species_without_t_or_q_is_refused(asm1, tmp_path, missing):
    """``t, <species>, T`` has as many columns as the BSM1 order, so without
    ``Q`` the temperature used to be read as the flow (and without ``t`` the
    flow as the time). The missing column is named; adding it, or giving a
    ``column_order`` for a header that is wrong, reads the feed as written."""
    from aquakin.plant.influent import write_influent_table

    feed = _distinct_feed(asm1)
    path = write_influent_table(feed, tmp_path / "inf.csv")
    whole = path.read_text()
    rows = [line.split(",") for line in whole.splitlines()]
    drop = rows[0].index(missing)
    path.write_text("\n".join(",".join(r[:drop] + r[drop + 1 :]) for r in rows) + "\n")
    with pytest.raises(ValueError, match=f"no '{missing}' column. Add what is missing"):
        read_influent_csv(path, asm1)
    path.write_text(whole)
    _same_feed(read_influent_csv(path, asm1), feed)

    # The column is there but headed "T", beside the temperature's own "T".
    path.write_text(whole.replace(f"{missing},", "T,", 1))
    order = ["t", "Q", "T", *asm1.species]
    with pytest.raises(ValueError, match=f"no '{missing}' column"):
        read_influent_csv(path, asm1)
    back = read_influent_csv(path, asm1, column_order=order)
    _same_feed(back, feed)
    np.testing.assert_array_equal(back.T, feed.T)


def test_a_species_named_twice_in_place_of_another_is_refused(asm1, tmp_path):
    """``SS`` twice and no ``SNH``: the repeated name is the fault, and is what
    the error names."""
    feed, path = _mixed_header_table(asm1, tmp_path)
    path.write_text(path.read_text().replace("NH4", "SS"))
    with pytest.raises(ValueError, match=r"more than one column 'SS' \(columns 4 and 12\)"):
        read_influent_csv(path, asm1)


def _repeated_ss_table(asm1, tmp_path):
    """A table of :func:`_distinct_feed` with a second, different ``SS`` last."""
    import dataclasses

    from aquakin.plant.influent import write_influent_table

    feed = dataclasses.replace(_distinct_feed(asm1), T=None)
    path = write_influent_table(feed, tmp_path / "inf.csv")
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0] + ",SS", *(line + ",99" for line in lines[1:])]) + "\n")
    return feed, path


def test_a_repeated_column_is_refused_however_the_influent_is_read(asm1, tmp_path):
    """``SS`` twice beside every other species (issue #1806): by header and
    ``column_order`` the first was read, through a ``column_map`` and
    ``read_influent_table`` the last. All four name the column and both its
    positions; renaming the one not meant reads the feed as written."""
    from aquakin.plant.influent import read_influent_table

    feed, path = _repeated_ss_table(asm1, tmp_path)
    order = ["t", "Q", *asm1.species]
    message = r"inf\.csv has more than one column 'SS' \(columns 4 and 16\)"
    reads = {
        "header": lambda: read_influent_csv(path, asm1),
        "table": lambda: read_influent_table(path, asm1),
        "map": lambda: read_influent_csv(path, asm1, column_map={n: n for n in order}),
        "order": lambda: read_influent_csv(path, asm1, column_order=[*order, "SS"]),
    }
    for read in reads.values():
        with pytest.raises(ValueError, match=message):
            read()
    # A column_order that tells the two apart says which one is meant.
    _same_feed(read_influent_csv(path, asm1, column_order=[*order, "old_SS"]), feed)
    path.write_text(path.read_text().replace(",SS\n", ",old_SS\n"))
    _same_feed(read_influent_csv(path, asm1, column_map={n: n for n in order}), feed)


def test_a_repeated_column_that_is_not_read_is_passed_over(asm1, tmp_path):
    """Two ``comment`` columns a ``column_map`` does not use, and a repeated
    placeholder in ``column_order``, leave no doubt about what is read."""
    path = tmp_path / "lab.csv"
    path.write_text("time,comment,flow,comment,NH4\n0,a,100,b,25\n1,a,101,b,26\n")
    series = read_influent_csv(path, asm1, column_map={"t": "time", "Q": "flow", "SNH": "NH4"})
    assert series.C[:, asm1.species_index["SNH"]].tolist() == [25.0, 26.0]

    feed, table = _repeated_ss_table(asm1, tmp_path)
    lines = table.read_text().splitlines()[1:]
    table.write_text("\n".join(line + ",7" for line in lines) + "\n")
    order = ["t", "Q", *asm1.species, "skip", "skip"]
    _same_feed(read_influent_csv(table, asm1, column_order=order), feed)


def test_an_extra_column_beside_the_species_is_refused_until_removed(asm1, tmp_path):
    """A header naming every species and one more column (``TSS [g/m3]``) is
    refused by that name; with the column removed, or named in
    ``column_order``, the feed reads as written."""
    feed, path = _mixed_header_table(asm1, tmp_path)
    named = path.read_text().replace("NH4", "SNH").splitlines()
    extra = [line + tail for line, tail in zip(named, (",TSS [g/m3]", ",7", ",8"), strict=True)]
    path.write_text("\n".join(extra) + "\n")
    with pytest.raises(ValueError, match=r"names it does not know: \['TSS'\]"):
        read_influent_csv(path, asm1)
    order = ["t", "Q", *asm1.species, "TSS"]
    _same_feed(read_influent_csv(path, asm1, column_order=order), feed)
    path.write_text("\n".join(named) + "\n")
    _same_feed(read_influent_csv(path, asm1), feed)


def test_a_header_of_only_t_q_and_unknown_names_is_read_by_position(asm1, tmp_path):
    """``t`` and ``Q`` are not species, so a header naming them beside only
    unknown names holds no species and is still read in the BSM1 order."""
    from aquakin.plant.influent import _BSM1_COLUMN_ORDER

    feed = _distinct_feed(asm1)
    n = asm1.n_species
    rows = [
        ",".join(str(float(v)) for v in (feed.t[i], *feed.C[i], feed.Q[i])) for i in range(2)
    ]
    assert ["t", *asm1.species, "Q"] == _BSM1_COLUMN_ORDER
    path = tmp_path / "foreign.csv"
    path.write_text("\n".join([",".join(["t", *(f"x{i}" for i in range(n)), "Q"]), *rows]) + "\n")
    _same_feed(read_influent_csv(path, asm1), feed)


def test_the_bsm_files_load_for_a_model_with_some_of_their_species(asm1):
    """The BSM files' columns are known, so a model declaring only some of
    their species still loads them: each of its species has the full model's
    values."""
    import types

    kept = ["SS", "SNH"]
    small = types.SimpleNamespace(
        name="small",
        species=kept,
        n_species=len(kept),
        species_index={sp: i for i, sp in enumerate(kept)},
        species_units={sp: asm1.species_units[sp] for sp in kept},
        time_unit=asm1.time_unit,
    )
    columns = [asm1.species_index[sp] for sp in kept]
    for load in (load_bsm1_influent, load_bsm2_influent):
        full, part = load("dry", asm1), load("dry", small)
        np.testing.assert_array_equal(part.C, full.C[:, columns])
        np.testing.assert_array_equal(part.Q, full.Q)


def _distinct_stream(model, time_unit=None):
    """:func:`_distinct_feed`'s samples as a ``StreamSeries`` (no temperature),
    on ``time_unit``'s clock when given."""
    from aquakin.plant import StreamSeries

    feed = _distinct_feed(model)
    return StreamSeries(
        t=feed.t, Q=feed.Q, C=feed.C, model=model, _requested_time_unit=time_unit
    )


def test_a_stream_written_by_to_csv_reads_back_by_name(asm1, tmp_path):
    """A stream written with ``StreamSeries.to_csv`` (its header naming each
    column with its unit, ``SI [g_COD/m3]``) reads back column for column
    (issue #1641). The header used to fall back to the BSM1 order, which also
    has 15 columns, so Q read as the SALK column and SI as the flow."""
    stream = _distinct_stream(asm1)
    path = tmp_path / "stream.csv"
    stream.to_csv(path)
    back = read_influent_csv(path, asm1)
    for field in ("t", "Q", "C"):
        np.testing.assert_array_equal(getattr(back, field), getattr(stream, field))


def test_a_stream_csv_in_other_units_is_converted_from_its_header(asm1, tmp_path):
    """The units a ``to_csv`` header states are the units the columns are read
    in: a stream on an hourly clock, with ``SI`` in kg_COD/m3, reads back on
    the model's daily clock (``t / 24``, the flow, unlabelled, in m3/h, so
    ``Q * 24``) and with ``SI`` in g_COD/m3 (``* 1000``)."""
    stream = _distinct_stream(asm1, time_unit="h")
    path = tmp_path / "stream.csv"
    stream.to_csv(path, units={"SI": "kg_COD/m3"})
    back = read_influent_csv(path, asm1)
    feed = _distinct_feed(asm1)
    np.testing.assert_allclose(back.t, feed.t / 24.0, rtol=1e-15, atol=0)
    np.testing.assert_allclose(back.Q, feed.Q * 24.0, rtol=1e-15, atol=0)
    np.testing.assert_allclose(back.C, feed.C, rtol=1e-15, atol=0)


def test_units_that_contradict_a_csv_header_are_refused(asm1, tmp_path):
    """``units`` that give a column another unit than the file's header
    states are refused rather than one silently winning; the same unit, or
    one for a column the header leaves bare, is accepted."""
    path = tmp_path / "stream.csv"
    _distinct_stream(asm1).to_csv(path, units={"SI": "kg_COD/m3"})
    with pytest.raises(ValueError, match=r"states SI in 'kg_COD/m3' in its header, but units"):
        read_influent_csv(path, asm1, units={"SI": "mg/L"})
    back = read_influent_csv(path, asm1, units={"SI": "kg_COD/m3", "Q": "m3/d"})
    np.testing.assert_allclose(back.C, _distinct_feed(asm1).C, rtol=1e-15, atol=0)


_LAB_MAP = {"t": "time", "Q": "flow", "total_cod": "COD", "tkn": "TKN", "ammonia": "NH4"}


@pytest.mark.parametrize(
    "blank",
    [
        "time,flow,comment,COD,TKN,NH4,pH\n0,100,,300,40,25,7.2\n1,100,,300,40,25,7.2\n",
        "time;flow;comment;COD;TKN;NH4;pH\n0;100;;300;40;25;7,2\n1;100;;300;40;25;7,2\n",
        "time,flow,comment,COD,TKN,NH4,pH\n0,100,dry,300,40,25,7.2\n1,100,,300,40,25,7.2\n",
    ],
    ids=["comma", "semicolon", "text"],
)
def test_column_map_keeps_a_blank_column_in_place(asm1, tmp_path, blank):
    """An unmapped column left blank (or holding text) does not shift the
    columns after it: the feed equals the one read from the file without it,
    and the ammonia column gives SNH = 25 exactly."""
    plain = tmp_path / "plain.csv"
    plain.write_text("time,flow,COD,TKN,NH4\n0,100,300,40,25\n1,100,300,40,25\n")
    path = tmp_path / "blank.csv"
    path.write_text(blank)
    expected = read_influent_csv(plain, asm1, column_map=_LAB_MAP)
    series = read_influent_csv(path, asm1, column_map=_LAB_MAP)
    np.testing.assert_array_equal(series.C[:, asm1.species_index["SNH"]], [25.0, 25.0])
    for field in ("t", "Q", "C"):
        np.testing.assert_array_equal(getattr(series, field), getattr(expected, field))


def test_column_map_refuses_a_blank_cell_in_a_mapped_column(asm1, tmp_path):
    """A blank cell in a column the map reads is an error naming the column,
    not a shift of the later columns onto it."""
    path = tmp_path / "lab.csv"
    path.write_text("time,flow,COD,TKN,NH4\n0,100,,40,25\n")
    with pytest.raises(ValueError, match="non-numeric field in column 'COD'"):
        read_influent_csv(path, asm1, column_map=_LAB_MAP)


def test_a_named_table_refuses_a_row_of_the_wrong_length(asm1, tmp_path):
    """Every row of a headed table has as many fields as its header names; a
    row with a field too many (all rows alike) is refused, not read short."""
    path = tmp_path / "lab.csv"
    path.write_text("time,flow,NH4\n0,100,25,9\n1,100,25,9\n")
    with pytest.raises(ValueError, match="has 4 fields but the header"):
        read_influent_csv(path, asm1, column_map={"t": "time", "Q": "flow", "SNH": "NH4"})


def test_tokenize_keeps_blank_fields():
    """A blank field between delimiters is kept as ``""``; a single-space
    delimiter splits on runs of whitespace."""
    assert _tokenize("0,100,,300", None) == ["0", "100", "", "300"]
    assert _tokenize("0;;1", ";") == ["0", "", "1"]
    assert _tokenize("0  1   2", " ") == ["0", "1", "2"]


#: Each column of a feed in units other than asm1's, and what it holds there.
_KG_FEED = {"t": ("h", [0.0, 24.0]), "Q": ("m3/h", [750.0, 800.0]), "T": ("degC", [12.0, 13.0]),
            "SNH": ("kg_N/m3", [0.030, 0.032])}


def _kg_csv(model, names, stated=True, extra=()):
    """The feed :data:`_KG_FEED` (species it does not name at 0.007 of the
    model's unit) under the header names ``names``, and the column roles."""
    roles = ["t", "Q", "T", *model.species]
    cells = {r: _KG_FEED.get(r, (None, [0.007, 0.007])) for r in roles}
    heads = [names.get(r, r) + (f" [{cells[r][0]}]" if stated and cells[r][0] else "") for r in roles]
    rows = [[cells[r][1][k] for r in roles] + [9.0] * len(extra) for k in (0, 1)]
    text = "\n".join(",".join(map(str, row)) for row in ([*heads, *extra], *rows)) + "\n"
    return text, [*roles, *extra], dict(zip(roles, heads, strict=True))


def _assert_kg_feed(series, model):
    np.testing.assert_allclose(series.t, [0.0, 1.0], rtol=1e-14)
    np.testing.assert_allclose(series.Q, [18000.0, 19200.0], rtol=1e-14)
    np.testing.assert_allclose(series.T, [285.15, 286.15], rtol=1e-14)
    np.testing.assert_allclose(series.C[:, model.species_index["SNH"]], [30.0, 32.0], rtol=1e-14)
    np.testing.assert_allclose(series.C[:, model.species_index["SS"]], 0.007, rtol=1e-14)


@pytest.mark.parametrize("names, extra", [({"t": "time"}, ()), ({}, ("pH",)), ({}, ())])
def test_a_headers_units_are_read_whichever_way_its_columns_are_named(asm1, tmp_path, names, extra):
    """A header may state units and still need ``column_order=`` or
    ``column_map=`` (it says ``time``, or has a pH column). The units were then
    dropped: 1 d read as 24 d, 18000 m3/d as 750 and 30 g_N/m3 as 0.030."""
    text, order, heads = _kg_csv(asm1, names, extra=extra)
    path = tmp_path / "feed.csv"
    path.write_text(text)
    _assert_kg_feed(read_influent_csv(path, asm1, column_order=order), asm1)
    _assert_kg_feed(read_influent_csv(path, asm1, column_map=heads), asm1)
    # A flow stating no unit is per the time unit stated beside it.
    path.write_text(text.replace("Q [m3/h]", "Q"))
    _assert_kg_feed(read_influent_csv(path, asm1, column_order=order), asm1)


def test_the_units_of_a_header_in_the_standard_order_are_read(asm1, tmp_path):
    """A header with none of the model's species is read in the BSM1 order; its
    units are those of the columns at those places."""
    path = tmp_path / "feed.csv"
    heads = ["time [h]", *(f"c{i}" for i in range(13)), "flow [m3/h]"]
    path.write_text(",".join(heads) + "\n" + ",".join(["24", *["1"] * 13, "750"]) + "\n")
    series = read_influent_csv(path, asm1)
    assert float(series.t[0]) == pytest.approx(1.0) and float(series.Q[0]) == pytest.approx(18000.0)


def test_units_given_beside_a_named_header_agree_with_it_or_are_refused(asm1, tmp_path):
    """``units=`` may repeat what the header states, in any spelling, and wins
    where the header's unit cannot be read; a contradiction is refused."""
    text, order, heads = _kg_csv(asm1, {"t": "time"})
    path = tmp_path / "feed.csv"
    path.write_text(text)
    same = {"Q": "m^3/h", "T": "°C", "SNH": "g_N/L"}
    _assert_kg_feed(read_influent_csv(path, asm1, column_order=order, units=same), asm1)
    for named in ({"column_order": order}, {"column_map": heads}):
        with pytest.raises(ValueError, match=r"states Q in 'm3/h' in its header, but units"):
            read_influent_csv(path, asm1, units={"Q": "m3/d"}, **named)
    path.write_text(text.replace("m3/h", "cubic metres an hour"))
    given = read_influent_csv(path, asm1, column_order=order, units={"Q": "m3/h"})
    _assert_kg_feed(given, asm1)
    with pytest.raises(ValueError, match="'cubic metres an hour' of the column 'Q "):
        read_influent_csv(path, asm1, column_order=order)


@pytest.mark.parametrize("column, header, wrong, given, right", [
    ("Q", "Q [MGD]", 18.0, {"Q": "ML/d"}, 18000.0),
    ("SNH", "NH4 [mg NH4/L]", 30.0, None, None),
])
def test_a_named_column_in_a_unit_that_cannot_be_read_is_refused(
    asm1, tmp_path, column, header, wrong, given, right
):
    """It was read as the model's unit: 18 ML/d as 18 m3/d, a thousand times too
    small, and 30 mg NH4/L as 30 mg N/L, 29 % too high. ``units=`` names the unit;
    another quantity has to be converted."""
    order = ["t", "Q", *asm1.species]
    heads = [header if r == column else "time" if r == "t" else r for r in order]
    row = [wrong if r == column else 1.0 for r in order]
    path = tmp_path / "feed.csv"
    path.write_text("\n".join(",".join(map(str, x)) for x in (heads, row, [2.0, *row[1:]])) + "\n")
    for named in ({"column_order": order}, {"column_map": dict(zip(order, heads, strict=True))}):
        with pytest.raises(ValueError, match=re.escape(f"of the column {header!r}")):
            read_influent_csv(path, asm1, **named)
        if given:
            assert float(read_influent_csv(path, asm1, units=given, **named).Q[0]) == right
    # Also where the header names every column itself.
    if column == "Q":
        path.write_text(path.read_text().replace("time,", "t,", 1))
        with pytest.raises(ValueError, match=re.escape(f"of the column {header!r}")):
            read_influent_csv(path, asm1)
        assert float(read_influent_csv(path, asm1, units=given).Q[0]) == right


def test_a_unit_that_cannot_be_read_is_refused_in_the_standard_order_too(asm1, tmp_path):
    """A header naming none of the model's species is read in the BSM1 order; its
    ``flow [MGD]`` was read as m3/d. ``units=`` settles it."""
    path = tmp_path / "feed.csv"
    heads = ["time", *(f"c{i}" for i in range(13)), "flow [MGD]"]
    row = ",".join(["1"] * 14 + ["18"])
    path.write_text(",".join(heads) + f"\n{row}\n")
    message = re.escape("'MGD' of the column 'flow [MGD]'") + ".*" + re.escape("units={'Q': 'm3/d'}")
    with pytest.raises(ValueError, match=message):
        read_influent_csv(path, asm1)
    assert float(read_influent_csv(path, asm1, units={"Q": "ML/d"}).Q[0]) == 18000.0
    assert float(read_influent_csv(path, asm1, units={"Q": "m3/d"}).Q[0]) == 18.0


def test_a_title_line_states_no_unit(asm1, tmp_path):
    """A first line with another number of columns than the data heads none of
    them, so what looks like a unit in it is not one."""
    path = tmp_path / "feed.csv"
    row = ",".join(["1"] * 14 + ["750"])
    for title in ("Dry weather [14 days]", "Plant A [MLD],dry weather [?]"):
        path.write_text(f"{title}\n{row}\n")
        assert float(read_influent_csv(path, asm1).Q[0]) == 750.0


def test_a_title_padded_to_the_width_of_the_data_states_no_unit(asm1, tmp_path):
    """A spreadsheet pads a title line with empty cells: text in one cell alone is
    a title. Two named cells are a header, and one that reads as a unit is one."""
    path = tmp_path / "feed.csv"
    row = ",".join(["24"] * 14 + ["750"])
    path.write_text("Dry weather [IWA]" + "," * 14 + f"\n{row}\n")
    feed = read_influent_csv(path, asm1)
    assert float(feed.t[0]) == 24.0 and float(feed.Q[0]) == 750.0
    path.write_text("Dry weather [IWA]" + "," * 14 + f"flow\n{row}\n")
    with pytest.raises(ValueError, match=re.escape("'IWA' of the column 'Dry weather [IWA]'")):
        read_influent_csv(path, asm1)
    path.write_text("time [h]" + "," * 14 + f"\n{row}\n")
    assert float(read_influent_csv(path, asm1).t[0]) == pytest.approx(1.0)


def test_a_constant_influent_starts_from_the_base_asked_for(asm1):
    """A species not named is absent by default, and at the model's own default
    with ``base="defaults"``; the one named is at its value in both."""
    default = np.array(asm1.default_concentrations())
    i = asm1.species_index["SS"]
    absent = InfluentSeries.constant(asm1, {"SS": 60.0}, Q=10.0).at(jnp.asarray(5.0))
    based = InfluentSeries.constant(asm1, {"SS": 60.0}, Q=10.0, base="defaults").at(jnp.asarray(5.0))
    default[i] = 60.0
    np.testing.assert_array_equal(based.C, default)
    np.testing.assert_array_equal(absent.C, np.where(np.arange(default.size) == i, 60.0, 0.0))
