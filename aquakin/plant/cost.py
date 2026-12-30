"""Monetised operating-cost (OPEX) accounting on top of the OCI.

The Operational Cost Index (:func:`aquakin.plant.operational_cost_index_bsm2`)
is a *dimensionless weighted* cost; for a client deliverable the same component
flows -- energy (kWh/d), external carbon (kg COD/d), wasted sludge (kg TSS/d)
and the digester biogas credit (kg CH₄/d) -- are better expressed in currency.

This module turns those physical flows into an OPEX (currency/d) using a small
set of unit prices (:class:`CostFactors`), optionally adds an annualised CAPEX
term and a GHG carbon price, and reports a labeled breakdown
(:class:`OperatingCost`). The prices are the *only* site-specific inputs; the
physical flows come from a :class:`~aquakin.plant.bsm.BSM2Evaluation` (or BSM1)
already computed by ``evaluate_bsm2``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from yaml.representer import Representer, SafeRepresenter

# Days per year for annualising CAPEX and reporting annual OPEX.
_DAYS_PER_YEAR = 365.0

#: What a report calls each price of :class:`CostFactors` (not as it calls the cost, which
#: is a line of its own), and per which unit it is stated.
PRICES = {
    "energy_price": ("Energy price", "kWh"),
    "carbon_price": ("External carbon price", "kg_COD"),
    "sludge_disposal_price": ("Sludge disposal price", "kg_TSS"),
    "biogas_value": ("Biogas value", "kg_CH4"),
    "ghg_price": ("GHG carbon price", "kg_CO2e"),
    "capex_annual": ("Annual capital cost", "yr"),
}

#: What a price marked as a default is, for the reports that mark one.
DEFAULT_PRICES_NOTE = (
    "A price marked default was not given: it is a representative figure in USD, whatever the "
    "currency named."
)


class _Default(float):
    """A price :class:`CostFactors` supplies itself: the same number, told from one a
    caller gives, also when the two are equal or the prices are copied with
    :func:`dataclasses.replace`."""


# YAML writes a number by its exact type, so it has to be told that this one is a float.
for _representer in (SafeRepresenter, Representer):
    _representer.add_representer(_Default, SafeRepresenter.represent_float)


@dataclass(frozen=True)
class CostFactors:
    """Unit prices for monetising a plant's operating cost.

    All prices are in the chosen ``currency`` per the named physical unit.
    Defaults are representative order-of-magnitude values (USD); set them to a
    site's actual tariffs for a real estimate.

    Attributes
    ----------
    currency : str
        Currency label for the report (informational).
    energy_price : float
        Electricity price (currency / kWh).
    carbon_price : float
        External-carbon (e.g. methanol) price (currency / kg COD dosed).
    sludge_disposal_price : float
        Sludge disposal / hauling cost (currency / kg TSS).
    biogas_value : float
        Value of recovered biogas methane (currency / kg CH₄) -- a credit. Set 0
        to ignore the credit (e.g. flared biogas).
    ghg_price : float
        Carbon price applied to the net CO₂e footprint (currency / kg CO₂e),
        default 0 (no carbon charge). Only used when a footprint is supplied.
    capex_annual : float
        Annualised capital cost (currency / yr), spread evenly over the year,
        default 0.
    """

    currency: str = "USD"
    energy_price: float = _Default(0.12)
    carbon_price: float = _Default(0.50)
    sludge_disposal_price: float = _Default(0.35)
    biogas_value: float = _Default(0.20)
    ghg_price: float = _Default(0.0)
    capex_annual: float = _Default(0.0)


@dataclass(frozen=True)
class PriceUsed:
    """One price an operating cost was computed with.

    Attributes
    ----------
    value : float
    unit : str
        In the cost's currency, such as ``"CAD/kWh"``.
    default : bool
        ``True`` when it was not given, so :class:`CostFactors` supplied it.
    """

    value: float
    unit: str
    default: bool


def default_prices() -> dict[str, tuple[float, str]]:
    """The price :class:`CostFactors` supplies for each one not given, and the unit
    it is stated per: ``{"energy_price": (0.12, "kWh"), ...}``."""
    supplied = CostFactors()
    return {name: (float(getattr(supplied, name)), per) for name, (_, per) in PRICES.items()}


def _prices_used(factors: CostFactors, *, footprint: bool) -> dict[str, PriceUsed]:
    """The prices of ``factors`` as a cost reports them; the carbon charge's only
    with a ``footprint``, since without one it is not used."""
    values = {name: getattr(factors, name) for name in PRICES}
    return {
        name: PriceUsed(
            float(value), f"{factors.currency}/{PRICES[name][1]}", isinstance(value, _Default)
        )
        for name, value in values.items()
        if footprint or name != "ghg_price"
    }


@dataclass(frozen=True)
class OperatingCost:
    """A plant's monetised cost as a per-day breakdown.

    ``str(cost)`` / :meth:`report` give a labeled breakdown; :meth:`kpis` exposes
    the headline numbers for a scenario KPI table.

    Attributes
    ----------
    currency : str
        Currency label.
    energy_cost, carbon_cost, sludge_cost : float
        OPEX components (currency/d): electricity, external carbon, sludge
        disposal.
    biogas_credit : float
        Biogas-methane value (currency/d) -- subtracted from the OPEX.
    ghg_cost : float
        Carbon charge on the net CO₂e footprint (currency/d), 0 when no footprint
        / carbon price is given.
    opex_per_day : float
        Net operating cost (currency/d) = energy + carbon + sludge − biogas +
        GHG charge.
    capex_per_day : float
        Annualised capital cost spread over the year (currency/d).
    total_per_day : float
        OPEX + CAPEX (currency/d).
    annual_total : float
        ``total_per_day × 365`` (currency/yr).
    prices : dict of str to PriceUsed
        Every price the cost was computed with, by its :class:`CostFactors` name,
        each marked when it is a default. ``ghg_price`` is among them only when a
        footprint was charged.
    """

    currency: str
    energy_cost: float
    carbon_cost: float
    sludge_cost: float
    biogas_credit: float
    ghg_cost: float
    opex_per_day: float
    capex_per_day: float
    total_per_day: float
    annual_total: float
    prices: dict[str, PriceUsed] = field(default_factory=dict, hash=False)

    def kpis(self) -> dict:
        """Headline cost KPIs for a comparison table (currency/d, annual/yr)."""
        c = self.currency
        return {
            f"OPEX ({c}/d)": self.opex_per_day,
            f"Total cost ({c}/d)": self.total_per_day,
            f"Annual cost ({c}/yr)": self.annual_total,
        }

    def report(self) -> str:
        c = self.currency
        title = f"Operating cost ({c})"
        terms = [
            ("Energy", self.energy_cost),
            ("External carbon", self.carbon_cost),
            ("Sludge disposal", self.sludge_cost),
            ("Biogas credit", 0.0 - self.biogas_credit),  # 0, not -0, without one
            ("GHG carbon charge", self.ghg_cost),
        ]
        width = max(len(lbl) for lbl, _ in terms)
        lines = [
            title,
            "=" * len(title),
            f"  Total = {self.total_per_day:14.2f}  {c}/d ({self.annual_total:,.0f} {c}/yr)",
            "",
            f"  {'item':<{width}}  {c + '/d':>14}",
        ]
        for lbl, val in terms:
            lines.append(f"  {lbl:<{width}}  {val:14.2f}")
        lines.append(f"  {'OPEX subtotal':<{width}}  {self.opex_per_day:14.2f}")
        if self.capex_per_day:
            lines.append(f"  {'CAPEX (annualised)':<{width}}  {self.capex_per_day:14.2f}")
        return "\n".join([*lines, *self._price_lines()])

    def _price_lines(self) -> list[str]:
        """The part of :meth:`report` that states each price used."""
        if not self.prices:
            return []
        width = max(len(PRICES[name][0]) for name in self.prices)
        lines = ["", "  Prices used"]
        for name, price in self.prices.items():
            mark = "  (default)" if price.default else ""
            lines.append(f"  {PRICES[name][0]:<{width}}  {price.value:10.4g} {price.unit}{mark}")
        if any(price.default for price in self.prices.values()):
            lines += ["", f"  {DEFAULT_PRICES_NOTE}"]
        return lines

    def __str__(self) -> str:
        return self.report()


def operating_cost(
    *,
    energy_kwh_per_d: float,
    carbon_kg_cod_per_d: float = 0.0,
    sludge_kg_tss_per_d: float = 0.0,
    methane_kg_per_d: float = 0.0,
    factors: CostFactors | None = None,
    co2e_per_d: float | None = None,
) -> OperatingCost:
    """Monetise a plant's operating cost from its physical flows.

    Parameters
    ----------
    energy_kwh_per_d : float
        Total electricity draw (kWh/d) -- e.g. ``AE + PE + ME``.
    carbon_kg_cod_per_d : float
        External-carbon dose (kg COD/d).
    sludge_kg_tss_per_d : float
        Wasted-sludge mass flow to disposal (kg TSS/d): the sludge hauled away, not
        the sludge production, which also counts what the plant stores.
    methane_kg_per_d : float
        Digester methane production (kg CH₄/d), valued at ``factors.biogas_value``.
    factors : CostFactors, optional
        Unit prices (defaults to the representative :class:`CostFactors`).
    co2e_per_d : float, optional
        Net CO₂e footprint (kg CO₂e/d). When given and ``factors.ghg_price > 0``,
        a carbon charge ``co2e_per_d × ghg_price`` is added to the OPEX.

    Returns
    -------
    OperatingCost
    """
    f = factors if factors is not None else CostFactors()
    energy_cost = float(energy_kwh_per_d) * f.energy_price
    carbon_cost = float(carbon_kg_cod_per_d) * f.carbon_price
    sludge_cost = float(sludge_kg_tss_per_d) * f.sludge_disposal_price
    biogas_credit = float(methane_kg_per_d) * f.biogas_value
    ghg_cost = 0.0 if co2e_per_d is None else float(co2e_per_d) * f.ghg_price
    opex = energy_cost + carbon_cost + sludge_cost - biogas_credit + ghg_cost
    capex_per_day = f.capex_annual / _DAYS_PER_YEAR
    total = opex + capex_per_day
    return OperatingCost(
        currency=f.currency,
        energy_cost=energy_cost,
        carbon_cost=carbon_cost,
        sludge_cost=sludge_cost,
        biogas_credit=biogas_credit,
        ghg_cost=ghg_cost,
        opex_per_day=opex,
        capex_per_day=capex_per_day,
        total_per_day=total,
        annual_total=total * _DAYS_PER_YEAR,
        prices=_prices_used(f, footprint=co2e_per_d is not None),
    )
