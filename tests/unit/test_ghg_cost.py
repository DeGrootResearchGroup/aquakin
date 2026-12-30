"""Unit tests for the GHG / cost reporting kernels and KPI comparison.

These are pure numerical kernels (no ODE solve), so they belong in the fast
gate. The plant-coupled ``direct_n2o_emission`` is exercised in
``tests/integration/test_bsm2_evaluation.py`` on the shared BSM2 solve.
"""

import copy
import math
import pickle
from dataclasses import asdict, replace

import jax.numpy as jnp
import pytest
import yaml

import aquakin as ak
from aquakin.plant.cost import DEFAULT_PRICES_NOTE, default_prices
from aquakin.plant.ghg import _N2O_PER_N, GWP_CH4, GWP_N2O

# --- GHG kernels -------------------------------------------------------------

def test_co2e_from_energy_linear():
    assert ak.co2e_from_energy(1000.0, 0.4) == pytest.approx(400.0)
    assert ak.co2e_from_energy(0.0, 0.4) == 0.0


def test_n2o_n_to_co2e_uses_molar_ratio_and_gwp():
    # 1 kg N2O-N -> 44/28 kg N2O -> * GWP.
    assert ak.n2o_n_to_co2e(1.0) == pytest.approx(_N2O_PER_N * GWP_N2O)
    # Override GWP.
    assert ak.n2o_n_to_co2e(2.0, gwp=300.0) == pytest.approx(2.0 * 44 / 28 * 300.0)


def test_methane_to_co2e():
    assert ak.methane_to_co2e(10.0) == pytest.approx(10.0 * GWP_CH4)


def test_stripped_n2o_only_aerated_tanks_emit():
    # Two tanks, two times. Tank 0 aerated (kLa>0), tank 1 anoxic (kLa=0).
    t = jnp.array([0.0, 1.0])
    kla = jnp.array([[100.0, 0.0], [100.0, 0.0]])      # (n_t, n_reac)
    s_n2o = jnp.array([[0.5, 5.0], [0.5, 5.0]])         # g N/m3
    vol = jnp.array([1000.0, 2000.0])
    # Only tank 0 strips: 100 * 0.5 * 1000 = 50000 g N/d = 50 kg N/d.
    assert ak.stripped_n2o(t, kla, s_n2o, vol) == pytest.approx(50.0)


def test_stripped_n2o_ratio_and_saturation():
    t = jnp.array([0.0, 1.0])
    kla = jnp.array([[200.0], [200.0]])
    s_n2o = jnp.array([[1.0], [1.0]])
    vol = jnp.array([500.0])
    # kLa_N2O = 0.5 * 200 = 100; (S - S*) = 1 - 0.2 = 0.8; * 500 = 40000 g/d.
    got = ak.stripped_n2o(t, kla, s_n2o, vol, kla_ratio=0.5, s_n2o_sat=0.2)
    assert got == pytest.approx(40.0)


def test_carbon_footprint_total_is_sum_with_credit_subtracted():
    fp = ak.carbon_footprint(
        5000.0, grid_factor=0.4, n2o_emission=10.0,
        methane_production=1000.0, ch4_fugitive_fraction=0.02,
        biogas_recovered_kwh=3000.0,
    )
    assert fp.direct_n2o_co2e == pytest.approx(ak.n2o_n_to_co2e(10.0))
    assert fp.energy_co2e == pytest.approx(2000.0)
    assert fp.ch4_fugitive == pytest.approx(20.0)            # 2% of 1000
    assert fp.ch4_fugitive_co2e == pytest.approx(20.0 * GWP_CH4)
    assert fp.biogas_credit_co2e == pytest.approx(1200.0)    # 3000 kWh * 0.4
    expected = (fp.direct_n2o_co2e + fp.energy_co2e
                + fp.ch4_fugitive_co2e - fp.biogas_credit_co2e)
    assert fp.total_co2e == pytest.approx(expected)


def test_carbon_footprint_defaults_zero_emissions():
    fp = ak.carbon_footprint(1000.0, grid_factor=0.5)
    assert fp.direct_n2o_co2e == 0.0
    assert fp.ch4_fugitive_co2e == 0.0
    assert fp.biogas_credit_co2e == 0.0
    assert fp.total_co2e == pytest.approx(500.0)


def test_carbon_footprint_report_and_kpis():
    fp = ak.carbon_footprint(1000.0, grid_factor=0.4, n2o_emission=5.0)
    text = str(fp)
    assert "Carbon footprint" in text and "kg CO2e/d" in text
    kpis = fp.kpis()
    assert kpis["GHG total (kgCO2e/d)"] == pytest.approx(fp.total_co2e)
    # The biogas KPI is reported as a (negative) credit.
    assert kpis["Biogas credit (kgCO2e/d)"] == pytest.approx(-fp.biogas_credit_co2e, rel=1e-6, abs=0)


def test_the_default_warming_potentials_are_the_documented_ones():
    """273 for N2O and 27.0 for methane of non-fossil origin over 100 years: IPCC
    AR6 WGI, Table 7.15, read as the GHG Protocol's list of AR6 values (August
    2024) quotes it, not from the table itself. The footprint of 1 kg N2O-N and 1 kg of leaked
    CH4, with no grid energy, is written out from them."""
    assert ak.n2o_n_to_co2e(1.0) == pytest.approx(44.0 / 28.0 * 273.0, rel=1e-12)
    assert ak.methane_to_co2e(1.0) == pytest.approx(27.0, rel=1e-12)
    fp = ak.carbon_footprint(0.0, n2o_emission=1.0, methane_production=10.0, ch4_fugitive_fraction=0.1)
    assert fp.total_co2e == pytest.approx(429.0 + 27.0, rel=1e-12)


def test_the_footprint_left_to_its_defaults_leaks_nothing_and_uses_the_documented_grid():
    """Without a leak fraction the methane produced is not an emission, a leak
    fraction without a production leaks nothing, and the energy is charged at
    the documented representative 0.4 kg CO2e/kWh."""
    assert ak.carbon_footprint(100.0).total_co2e == pytest.approx(40.0, rel=1e-12)
    assert ak.carbon_footprint(100.0, methane_production=50.0).total_co2e == pytest.approx(40.0, rel=1e-12)
    assert ak.carbon_footprint(100.0, ch4_fugitive_fraction=0.5).total_co2e == pytest.approx(40.0, rel=1e-12)


def _rows(text):
    """A report's lines as ``{label: [numbers]}``: a label is a line's text
    before its first run of two spaces."""
    rows = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        label, *cells = [c.strip() for c in line.strip().split("  ") if c.strip()]
        values = []
        for cell in cells:
            try:
                values.append(float(cell))
            except ValueError:
                continue
        rows[label] = values
    return rows


def test_the_warming_potentials_given_are_the_ones_counted():
    """1 kg N/d as N2O at 300, and 2 % of 100 kg CH4/d at 30: ``44/28 x 300`` and
    ``2 x 30`` kg CO2e/d, in the parts and in the total."""
    fp = ak.carbon_footprint(
        energy_kwh_per_d=0.0, n2o_emission=1.0, methane_production=100.0,
        ch4_fugitive_fraction=0.02, gwp_n2o=300.0, gwp_ch4=30.0,
    )  # fmt: skip
    n2o = _N2O_PER_N * 300.0
    assert fp.direct_n2o_co2e == pytest.approx(n2o, rel=1e-12)
    assert fp.ch4_fugitive_co2e == pytest.approx(60.0, rel=1e-12)
    assert fp.total_co2e == pytest.approx(n2o + 60.0, rel=1e-12)
    assert (fp.gwp_n2o, fp.gwp_ch4) == (300.0, 30.0)


def test_the_footprint_report_and_kpis_subtract_the_biogas_credit():
    """2 kg N2O-N, 100 kWh, 1 kg CH4 leaked and 50 kWh recovered at 0.4 kg/kWh:
    858 + 40 + 27 - 20 = 905 kg CO2e/d. The report's lines and the KPIs carry
    the credit with its minus sign, so each adds up to the total it states."""
    fp = ak.carbon_footprint(
        100.0, grid_factor=0.4, n2o_emission=2.0, methane_production=10.0,
        ch4_fugitive_fraction=0.1, biogas_recovered_kwh=50.0,
    )
    rows = _rows(fp.report())
    assert rows["Direct N2O"] == [2.0, 858.0]
    assert rows["Energy (grid)"] == [100.0, 40.0]
    assert rows["CH4 fugitive"] == [1.0, 27.0]
    assert rows["Biogas credit"] == [50.0, -20.0]
    assert "Net footprint =          905.0  kg CO2e/d" in fp.report()
    kpis = fp.kpis()
    parts = [v for k, v in kpis.items() if not k.startswith("GHG total")]
    assert len(parts) == 4
    assert kpis["Biogas credit (kgCO2e/d)"] == pytest.approx(-20.0, rel=1e-12)
    assert sum(parts) == pytest.approx(905.0, rel=1e-12)


# --- Cost kernels ------------------------------------------------------------

def test_operating_cost_components_and_total():
    f = ak.CostFactors(energy_price=0.10, carbon_price=0.5,
                       sludge_disposal_price=0.3, biogas_value=0.2)
    oc = ak.operating_cost(
        energy_kwh_per_d=5000.0, carbon_kg_cod_per_d=100.0,
        sludge_kg_tss_per_d=2000.0, methane_kg_per_d=1000.0, factors=f,
    )
    assert oc.energy_cost == pytest.approx(500.0)
    assert oc.carbon_cost == pytest.approx(50.0)
    assert oc.sludge_cost == pytest.approx(600.0)
    assert oc.biogas_credit == pytest.approx(200.0)
    assert oc.ghg_cost == 0.0
    assert oc.opex_per_day == pytest.approx(500 + 50 + 600 - 200)
    assert oc.capex_per_day == 0.0
    assert oc.total_per_day == pytest.approx(oc.opex_per_day)
    assert oc.annual_total == pytest.approx(oc.total_per_day * 365.0)


def test_operating_cost_capex_annualised_and_ghg_charge():
    f = ak.CostFactors(energy_price=0.0, carbon_price=0.0,
                       sludge_disposal_price=0.0, biogas_value=0.0,
                       ghg_price=0.05, capex_annual=365000.0)
    oc = ak.operating_cost(energy_kwh_per_d=0.0, co2e_per_d=1000.0, factors=f)
    assert oc.ghg_cost == pytest.approx(50.0)        # 1000 * 0.05
    assert oc.capex_per_day == pytest.approx(1000.0)  # 365000 / 365
    assert oc.total_per_day == pytest.approx(50.0 + 1000.0)


def test_operating_cost_co2e_none_means_no_charge():
    f = ak.CostFactors(ghg_price=10.0)
    oc = ak.operating_cost(energy_kwh_per_d=100.0, factors=f, co2e_per_d=None)
    assert oc.ghg_cost == 0.0


def test_operating_cost_report_and_kpis():
    oc = ak.operating_cost(energy_kwh_per_d=1000.0, factors=ak.CostFactors())
    assert "Operating cost" in str(oc)
    kpis = oc.kpis()
    assert any("OPEX" in k for k in kpis)
    assert any("Annual" in k for k in kpis)


def test_the_cost_states_each_price_and_which_were_not_given():
    # 0.12 is also the default: given all the same.
    f = ak.CostFactors(energy_price=0.12, currency="CAD")
    oc = ak.operating_cost(energy_kwh_per_d=1000.0, sludge_kg_tss_per_d=100.0, factors=f, co2e_per_d=5.0)
    assert {n: (p.value, p.unit, p.default) for n, p in oc.prices.items()} == {
        "energy_price": (0.12, "CAD/kWh", False),
        "carbon_price": (0.50, "CAD/kg_COD", True),
        "sludge_disposal_price": (0.35, "CAD/kg_TSS", True),
        "biogas_value": (0.20, "CAD/kg_CH4", True),
        "ghg_price": (0.0, "CAD/kg_CO2e", True),
        "capex_annual": (0.0, "CAD/yr", True),
    }
    assert oc.total_per_day == 1000.0 * 0.12 + 100.0 * 0.35
    report = str(oc).splitlines()
    assert next(x for x in report if "CAD/kWh" in x).split() == ["Energy", "price", "0.12", "CAD/kWh"]
    # A label names one line, a cost or a price.
    labels = [x.strip().split("  ")[0] for x in report if x.strip()]
    assert len(labels) == len(set(labels))
    assert next(x for x in report if "CAD/kg_TSS" in x).endswith("0.35 CAD/kg_TSS  (default)")
    assert "representative figure in USD" in report[-1]


def test_a_carbon_charge_that_is_not_used_is_not_among_the_prices():
    f = ak.CostFactors(ghg_price=0.05)
    assert "ghg_price" not in ak.operating_cost(energy_kwh_per_d=1.0, factors=f).prices
    charged = ak.operating_cost(energy_kwh_per_d=1.0, factors=f, co2e_per_d=1.0)
    assert charged.prices["ghg_price"].value == 0.05 and not charged.prices["ghg_price"].default


def test_a_report_with_every_price_given_has_no_word_on_defaults():
    prices = dict(energy_price=0.1, carbon_price=0.5, sludge_disposal_price=0.3, biogas_value=0.2,
                  capex_annual=0.0)
    report = str(ak.operating_cost(energy_kwh_per_d=1.0, factors=ak.CostFactors(**prices)))
    assert "Prices used" in report and "default" not in report


def test_copied_prices_remember_which_were_given():
    f = ak.CostFactors(energy_price=0.12)
    for copied in (replace(f, currency="CAD"), copy.deepcopy(f), pickle.loads(pickle.dumps(f))):
        prices = ak.operating_cost(energy_kwh_per_d=1.0, factors=copied).prices
        assert [n for n, p in prices.items() if not p.default] == ["energy_price"]
    changed = ak.operating_cost(energy_kwh_per_d=1.0, factors=replace(f, carbon_price=0.50)).prices
    assert not changed["carbon_price"].default


# CSafeDumper only where PyYAML was built with libyaml.
@pytest.mark.parametrize(
    "dumper", [d for d in ("SafeDumper", "Dumper", "CSafeDumper") if hasattr(yaml, d)]
)
def test_default_prices_are_written_to_yaml_as_numbers(dumper):
    prices = asdict(ak.CostFactors(currency="CAD"))
    text = yaml.dump(prices, Dumper=getattr(yaml, dumper))
    assert yaml.safe_load(text) == prices and "!" not in text


def test_a_cost_without_its_prices_still_reports():
    """One built by hand, as before the prices were recorded."""
    made = ak.OperatingCost("USD", 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 365.0)
    assert made.prices == {} and "Prices" not in made.report()
    assert hash(made) == hash(replace(made))


def test_the_default_prices_and_what_is_not_given_costs_nothing():
    """One unit of each flow at the default prices (USD): 0.12 per kWh, 0.50
    per kg COD, 0.35 per kg TSS, 0.20 per kg CH4 credited. Energy alone is
    charged for energy alone, and a footprint is free until a carbon price is set."""
    oc = ak.operating_cost(
        energy_kwh_per_d=1.0, carbon_kg_cod_per_d=1.0, sludge_kg_tss_per_d=1.0, methane_kg_per_d=1.0
    )
    assert oc.opex_per_day == pytest.approx(0.12 + 0.50 + 0.35 - 0.20, rel=1e-12)
    assert (oc.energy_cost, oc.carbon_cost, oc.sludge_cost, oc.biogas_credit) == (0.12, 0.50, 0.35, 0.20)
    alone = ak.operating_cost(energy_kwh_per_d=100.0, co2e_per_d=1000.0)
    assert alone.total_per_day == pytest.approx(12.0, rel=1e-12)


def test_the_cost_report_lists_every_item_and_the_credit_as_negative():
    """500 + 50 + 600 - 200 + 30 = 980 a day of OPEX and 1000 of CAPEX: every
    line of the report, with the biogas credit's minus sign, so the items add
    up to the subtotal; the CAPEX line only when there is one."""
    prices = dict(energy_price=0.10, carbon_price=0.5, sludge_disposal_price=0.3, biogas_value=0.2, ghg_price=0.03)
    flows = dict(energy_kwh_per_d=5000.0, carbon_kg_cod_per_d=100.0, sludge_kg_tss_per_d=2000.0,
                 methane_kg_per_d=1000.0, co2e_per_d=1000.0)
    oc = ak.operating_cost(**flows, factors=ak.CostFactors(**prices, capex_annual=365000.0))
    rows = _rows(oc.report())
    items = {
        "Energy": 500.0, "External carbon": 50.0, "Sludge disposal": 600.0,
        "Biogas credit": -200.0, "GHG carbon charge": 30.0,
    }
    assert {k: rows[k] for k in items} == {k: [v] for k, v in items.items()}
    assert rows["OPEX subtotal"] == [sum(items.values())] == [980.0]
    assert rows["CAPEX (annualised)"] == [1000.0]
    assert "Total =        1980.00  USD/d (722,700 USD/yr)" in oc.report()
    without = _rows(ak.operating_cost(**flows, factors=ak.CostFactors(**prices)).report())
    assert "CAPEX (annualised)" not in without and without["OPEX subtotal"] == [980.0]


def test_the_default_prices_are_listed_with_what_each_is_per():
    assert default_prices() == {
        "energy_price": (0.12, "kWh"),
        "carbon_price": (0.50, "kg_COD"),
        "sludge_disposal_price": (0.35, "kg_TSS"),
        "biogas_value": (0.20, "kg_CH4"),
        "ghg_price": (0.0, "kg_CO2e"),
        "capex_annual": (0.0, "yr"),
    }


def test_the_cost_report_as_it_is_printed():
    """The whole text, in another currency, of 1000 kWh at 0.10, 20 kg COD at the
    default 0.50 and 5 kg CH4 at the default 0.20: 100 + 10 - 1 = 109 a day, and
    365 times that a year."""
    oc = ak.operating_cost(
        energy_kwh_per_d=1000.0, carbon_kg_cod_per_d=20.0, methane_kg_per_d=5.0,
        factors=ak.CostFactors(currency="CAD", energy_price=0.1),
    )  # fmt: skip
    oc = replace(oc, prices={name: oc.prices[name] for name in ("energy_price", "carbon_price")})
    assert oc.report().splitlines() == [
        "Operating cost (CAD)",
        "====================",
        "  Total =         109.00  CAD/d (39,785 CAD/yr)",
        "",
        "  item                        CAD/d",
        "  Energy                     100.00",
        "  External carbon             10.00",
        "  Sludge disposal              0.00",
        "  Biogas credit               -1.00",
        "  GHG carbon charge            0.00",
        "  OPEX subtotal              109.00",
        "",
        "  Prices used",
        "  Energy price                  0.1 CAD/kWh",
        "  External carbon price         0.5 CAD/kg_COD  (default)",
        "",
        f"  {DEFAULT_PRICES_NOTE}",
    ]
    assert list(oc.kpis()) == ["OPEX (CAD/d)", "Total cost (CAD/d)", "Annual cost (CAD/yr)"]


def test_a_plant_without_biogas_has_no_credit_of_minus_zero():
    """The credit is subtracted; with none, both reports and the KPIs say 0."""
    cost = ak.operating_cost(energy_kwh_per_d=1000.0)
    footprint = ak.carbon_footprint(energy_kwh_per_d=1000.0)
    for report in (cost.report(), footprint.report()):
        line = next(line for line in report.splitlines() if "Biogas credit" in line)
        assert "-" not in line and "0" in line
    assert math.copysign(1.0, footprint.kpis()["Biogas credit (kgCO2e/d)"]) == 1.0


# --- KPI comparison ----------------------------------------------------------

def test_kpi_comparison_union_columns_and_blanks():
    fp = ak.carbon_footprint(1000.0, grid_factor=0.4)
    oc = ak.operating_cost(energy_kwh_per_d=1000.0)
    kc = ak.kpi_comparison({"footprint": fp, "cost": oc})
    assert kc.names == ["footprint", "cost"]
    # Columns are the union, first-seen order: footprint KPIs then cost KPIs.
    assert "GHG total (kgCO2e/d)" in kc.kpi_names
    assert any("OPEX" in k for k in kc.kpi_names)
    # A KPI only one report provides is NaN for the other.
    col = kc.column("GHG total (kgCO2e/d)")
    assert col["footprint"] == pytest.approx(fp.total_co2e)
    assert math.isnan(col["cost"])


def test_kpi_comparison_accepts_plain_dict():
    kc = ak.kpi_comparison({"a": {"EQI": 5.0, "OCI": 3.0},
                            "b": {"EQI": 4.0, "OCI": 6.0}})
    assert kc.kpi_names == ["EQI", "OCI"]
    assert kc.best("EQI", minimize=True) == "b"
    assert kc.best("OCI", minimize=False) == "b"


def test_kpi_comparison_best_skips_nan():
    kc = ak.kpi_comparison({"a": {"x": 5.0}, "b": {"y": 1.0}})
    # Only "a" has a finite "x".
    assert kc.best("x") == "a"


def test_kpi_comparison_table_renders():
    kc = ak.kpi_comparison({"base": {"EQI": 5000.0, "OCI": 1234.5}})
    text = kc.table()
    assert "EQI" in text and "OCI" in text and "base" in text


def test_kpi_comparison_rejects_bad_report():
    with pytest.raises(TypeError, match=r"a KPI report must be a dict or expose a kpis\(\) method"):
        ak.kpi_comparison({"bad": object()})


def test_the_footprints_note_names_the_warming_potentials_it_used():
    """It said N2O 273 whatever was given."""
    default = ak.carbon_footprint(100.0).note
    assert "IPCC AR6 GWPs: N2O 273, biogenic CH4 27" in default
    given = ak.carbon_footprint(100.0, gwp_n2o=298.0).note
    assert "GWPs as given: N2O 298, biogenic CH4 27" in given and "273" not in given
