"""Results-level mass-balance closure check on a solved plant.

The stoichiometry-level checks in :mod:`aquakin.utils.balance` answer "is each
reaction balanced?". This answers the question an engineer actually asks of a
*result*: **does what went in equal what came out, plus what accumulated, plus
what left as gas, over my simulation window?** A closing balance is the first
evidence a plant result is trustworthy.

For each component (COD / N / P) the balance accounts, over ``[t0, t1]``:

- **inflow** -- the component carried in by every influent stream.
- **outflow** -- the component carried out by every terminal (boundary) material
  stream (final effluent, wasted sludge, disposal cake).
- **gas** -- the component leaving the bulk liquid as gas or via an electron
  acceptor that is not a tracked state: oxygen transferred in by aeration
  (removing COD), the digester biogas (CH₄ COD), and denitrification
  (nitrate-N reduced to N₂ gas, which also oxidises COD at the model's COD/N
  ratio). Computed from the aeration mass-transfer term, the digester
  headspace, and a reaction-production integral over the activated-sludge
  reactors -- *independently* of the in/out/accumulation bookkeeping, so the
  residual below is a genuine check.
- **accumulation** -- the change in the component's inventory held in every unit
  (reactor / clarifier / digester liquid + headspace / storage tank / settler
  sludge blanket) between ``t0`` and ``t1``.

The **imbalance** ``inflow − outflow − gas − accumulation`` is zero for a closed
balance. Everything is reported on one canonical gram basis (g COD / g N / g P),
so inventories and fluxes sum across models of different units (the ASM water
line in g/m³, the ADM digester in kg/m³ and kmol/m³) via
:func:`aquakin.canonical_content`.

The flows in and out and the gas terms are the
:class:`~aquakin.plant.boundary_flux.BoundaryTerms`, which each unit supplies as
its ``rhs`` saw them in the solve (its inputs, signals and operating
temperature). A solve with ``balance=True`` integrates them on its own steps and
stages (``solution.boundary_flux``): the balance is then exact to the solver's
accuracy, whatever the saved times. Otherwise they are integrated over the saved
times by the trapezoid rule, with a point either side of each phase switch:
exact at steady state (constant rates) and otherwise accurate to the ``t_eval``
sampling. :attr:`MassBalance.fluxes` says which.

One exception does not shrink with the sampling: a unit whose inventory only
approximates a component (:class:`~aquakin.plant.units.ApproximateInventoryUnit`;
the Takács settler with ``composition_mode="lumped_tss"`` values its blanket's N
and P at the model-default solids composition) leaves a closure error in that
component whenever its inventory changes -- about 2e-3 relative in N on BSM1
over days 1-3 from the warm start -- and none at steady state. The affected
components carry the unit's explanation in :attr:`ComponentBalance.notes`.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np

from aquakin.plant.boundary_flux import boundary_terms
from aquakin.plant.dosing import dose_flow_series
from aquakin.plant.solution_parameters import solution_parameters
from aquakin.plant.units import (
    ApproximateInventoryUnit,
    ComponentInventoryUnit,
    CycleEventSource,
    FixedVolumeUnit,
    LiquidVolumeUnit,
    ReagentDosingUnit,
    unit_model,
)
from aquakin.utils.composition import canonical_content

# CH4 / H2 oxygen demand (g COD per g gas): CH4 + 2 O2 -> CO2 + 2 H2O = 64/16.
_COD_PER_CH4 = 4.0

#: A gas term more negative than this fraction of the component's throughput
#: (the larger of inflow and outflow) is reported: material the reactions
#: created, beyond the sampling error of the gas integral.
NEGATIVE_GAS_RTOL = 1e-3


@dataclass
class ComponentBalance:
    """The closure of one conserved component over the simulation window.

    All terms are in canonical grams of the component (g COD, g N, g P) summed
    over the window ``[t0, t1]``. A closed balance has
    ``imbalance = inflow − outflow − gas − accumulation ≈ 0``.

    Attributes
    ----------
    component : str
        ``"COD"``, ``"N"`` or ``"P"``.
    inflow, outflow : float
        Component carried in by the influents / out by the terminal material
        streams (g).
    gas : float
        Component that left as gas / via an untracked electron acceptor (g).
    accumulation : float
        Change in the component's plant inventory, ``inventory(t1) − inventory(t0)`` (g).
    imbalance : float
        ``inflow − outflow − gas − accumulation`` (g); zero when closed.
    notes : list of str
        Why this closure cannot be taken at face value: one note per unit whose
        inventory of this component is an estimate (a ``lumped_tss`` Takács
        settler for N and P), per reaction of a model that does not conserve
        the component (whose excess the gas term absorbs, so the imbalance
        cannot show it), and when the gas term is negative (the reactions
        created the component). Empty when there is nothing to report.
    inflow_by_source : dict
        ``inflow`` by where it entered: ``{influent or dosing unit: g}``.
    outflow_by_outlet : dict
        ``outflow`` by the terminal stream it left through: ``{"unit.port": g}``.
    accumulation_by_unit : dict
        ``accumulation`` by the unit that holds it: ``{unit: g}``, every unit
        with a state.

    Each of the three sums, in its order, to its total.
    """

    component: str
    inflow: float
    outflow: float
    gas: float
    accumulation: float
    imbalance: float
    notes: list[str] = field(default_factory=list)
    inflow_by_source: dict[str, float] = field(default_factory=dict)
    outflow_by_outlet: dict[str, float] = field(default_factory=dict)
    accumulation_by_unit: dict[str, float] = field(default_factory=dict)

    @property
    def relative_imbalance(self) -> float:
        """``imbalance`` as a fraction of the throughput (max of in / out / gas).

        A scale-free closure error: ~1e-3 or below is a well-closed balance.
        """
        scale = max(abs(self.inflow), abs(self.outflow), abs(self.gas), 1e-30)
        return self.imbalance / scale


@dataclass
class MassBalance:
    """Per-component closure of a plant over a simulation window.

    Returned by :meth:`aquakin.plant.Plant.mass_balance`. Index it by component
    name (``mb["COD"]`` -> :class:`ComponentBalance`) and call :meth:`closed` for
    a pass/fail, or :meth:`summary` for a printable table.
    """

    components: dict[str, ComponentBalance]
    window: tuple[float, float]  # (t0, t1) in the solution's time unit
    influent_ports: list[str] = field(default_factory=list)
    effluent_ports: list[str] = field(default_factory=list)
    gas_detail: dict[str, float] = field(default_factory=dict)
    #: How the flows in and out and the gas terms were integrated: ``"solve"``
    #: (``Plant.solve(balance=True)``, on the solver's own steps, independent of
    #: the saved times) or ``"saved times"`` (the trapezoid rule over them).
    fluxes: str = "saved times"

    def __getitem__(self, component: str) -> ComponentBalance:
        return self.components[component]

    def closed(self, rtol: float = 1.0e-2) -> bool:
        """True when every component's ``relative_imbalance`` is within ``rtol``."""
        return all(abs(c.relative_imbalance) <= rtol for c in self.components.values())

    def summary(self) -> str:
        """A printable per-component table (canonical g over the window)."""
        t0, t1 = self.window
        lines = [
            f"Mass balance over t = [{t0:g}, {t1:g}] (canonical g of component over the window):",
            f"  {'comp':4s} {'in':>13s} {'out':>13s} {'gas':>13s} "
            f"{'accum':>13s} {'imbalance':>13s} {'rel':>10s}",
        ]
        for name, c in self.components.items():
            lines.append(
                f"  {name:4s} {c.inflow:13.4g} {c.outflow:13.4g} {c.gas:13.4g} "
                f"{c.accumulation:13.4g} {c.imbalance:13.4g} "
                f"{c.relative_imbalance:10.2e}"
            )
        lines.append(f"  closed (rtol=1e-2): {self.closed()}")
        if self.fluxes == "solve":
            lines.append("  fluxes integrated by the solve (balance=True)")
        else:
            lines.append(
                "  fluxes integrated over the saved times (trapezoid rule); "
                "solve with balance=True to integrate them with the solve"
            )
        for name, c in self.components.items():
            lines.extend(f"  note ({name}): {note}" for note in c.notes)
        return "\n".join(lines)


# --- per-unit inventory ------------------------------------------------------


def _unit_inventory(plant, unit_name, state_vec, content_by_model, params):
    """Component inventory held in one unit (a ``{component: grams}`` dict).

    Dispatches on the unit's own inventory contract, never on its private state
    layout:

    - a unit that declares ``component_inventory(state, content, params)`` (the
      layered Takács settler summing its blanket over layers, the ADM1 digester
      weighting its three gas-headspace states by ``V_gas``) returns its own
      inventory;
    - a unit holding a single well-mixed liquid volume declares that volume via
      ``liquid_volume(state, params)`` (StorageTank / MBR / SBR / the primary clarifier,
      whose states are ``[C..., one-or-more scalars]``), so the inventory is
      ``V·Σ C·content`` over the concentration head block;
    - a plain concentration-vector unit at its fixed ``volume`` (CSTR) holds
      ``volume·Σ C·content``;
    - anything else -- a stateless unit, or a non-concentration state such as an
      attached-growth biofilm -- holds nothing.

    A unit with a novel state representation participates by implementing the
    ``component_inventory`` contract, not by editing this helper.
    """
    unit = plant.units[unit_name]
    net = unit_model(unit)
    if net is None or state_vec.size == 0:
        return {}
    content = content_by_model[net.name]  # {component: (n_species,) array}

    params_unit = plant._params_for_unit(unit_name, params)
    if isinstance(unit, ComponentInventoryUnit):
        return unit.component_inventory(state_vec, content, params_unit)

    sv = np.asarray(state_vec)
    if isinstance(unit, LiquidVolumeUnit):
        V = float(unit.liquid_volume(state_vec, params_unit))
        C = sv[: net.n_species]
        return {comp: V * float(np.dot(C, vec)) for comp, vec in content.items()}

    if sv.size != net.n_species:
        return {}  # non-concentration state; skip
    if not isinstance(unit, FixedVolumeUnit):
        return {}
    volume = float(unit.volume_at(params_unit))
    return {comp: volume * float(np.dot(sv, vec)) for comp, vec in content.items()}


def _inventory_notes(plant, comps):
    """``{component: [note, ...]}``: why each component's closure is approximate,
    from every unit declaring :class:`ApproximateInventoryUnit` (in plant order)."""
    notes = {q: [] for q in comps}
    for unit in plant.units.values():
        if isinstance(unit, ApproximateInventoryUnit):
            for q, note in unit.inventory_caveats().items():
                if q in notes:
                    notes[q].append(note)
    return notes


def _flux(Q, C, content_vec, model):
    """Component flux of a liquid stream of ``model`` over time:
    ``Q·(C·content)``, shape ``(n_t,)`` (canonical g/d).

    A species of the gas phase (a digester's headspace states) is not carried by
    the liquid, so it counts for nothing here: a unit takes no gas from its feed
    (the ADM1 digester's dilution skips its gas states) and sends none out with
    its liquid, so a value an influent gives one is not an inflow.
    """
    return np.asarray(Q) * (np.asarray(C) @ _liquid_content(content_vec, model))


def _liquid_content(content_vec, model):
    """``content_vec`` with the gas-phase species of ``model`` at zero: what a
    liquid stream of ``model`` carries of the component per unit concentration
    (:func:`_flux`)."""
    gas = np.asarray([model.species_phases.get(sp) == "gas" for sp in model.species])
    return np.where(gas, 0.0, content_vec)


def _models_and_params(plant, params):
    """Every model in the plant, ``{name: CompiledModel}`` (the units' and the
    influents'), and each unit model's parameters in the run,
    ``{name: parameter vector}``, read from the first unit of that model."""
    models = {}  # name -> CompiledModel
    for u in plant.units.values():
        net = unit_model(u)
        if net is not None:
            models[net.name] = net
    for s in plant.influents.values():
        models[s.model.name] = s.model
    net_params = {}
    for uname, u in plant.units.items():
        net = unit_model(u)
        if net is not None and net.name not in net_params:
            net_params[net.name] = plant._params_for_unit(uname, params)
    return models, net_params


def _conservation_notes(plant, comps, params):
    """``{component: [note, ...]}``: the reactions of the plant's models that
    do not conserve a component (:meth:`CompiledModel.check_conservation` at the
    run's parameters).

    The gas term is what the reactions remove from the liquid, so whatever a
    non-conserving reaction creates or destroys is booked as gas and the
    closure cannot show it; these notes do. Every model has a composition table
    here: :func:`_content_by_model` has already required one.
    """
    notes = {q: [] for q in comps}
    models, net_params = _models_and_params(plant, params)
    for name, net in models.items():
        p = net_params.get(name)
        for reaction, q, residual in net.check_conservation(params=p, quantities=comps):
            notes[q].append(
                f"model '{name}' reaction '{reaction}' does not conserve {q} (residual "
                f"{residual:.3g} per unit rate): the gas term books what it creates or "
                f"destroys, so the closure cannot show it."
            )
    return notes


def _negative_gas_notes(gas, inflow, outflow, comps) -> dict:
    """``{component: [note]}`` for a component whose gas term is negative beyond
    :data:`NEGATIVE_GAS_RTOL` of its throughput: material the reactions
    created rather than released, which no gas can bring in."""
    notes = {q: [] for q in comps}
    for q in comps:
        scale = max(abs(inflow[q]), abs(outflow[q]), 1e-30)
        if gas[q] < -NEGATIVE_GAS_RTOL * scale:
            notes[q].append(
                f"the {q} gas term is negative ({gas[q]:.4g} g): the reactions created "
                f"{q} rather than releasing it, which a conserving model does not."
            )
    return notes


def _content_by_model(plant, comps, params):
    """Canonical per-species content vectors for every model in the plant.

    Returns ``{model_name: {component: (n_species,) array}}``, keeping only the
    components the model actually carries (a model with no P contributes nothing
    to the P balance).

    Lab-COD convention for reporting: nitrate / N₂ carry no COD, so a reported
    COD is the organic oxygen demand (an analyst's COD), not a total electron
    demand. The closure is self-consistent under either convention. Each model's
    composition fractions are read from the *run* parameters (a unit of that
    model), so a calibrated / BSM-specific i_XB flows through.
    """
    models, net_params = _models_and_params(plant, params)
    return {
        name: {
            q: canonical_content(
                net, q, electron_acceptor_cod=False, params=net_params.get(net.name)
            )
            for q in comps
        }
        for name, net in models.items()
    }


def _total(by_name: dict, q: str) -> float:
    """The sum of component ``q`` over ``{name: {component: g}}``, in its order."""
    total = 0.0
    for amounts in by_name.values():
        total += amounts[q]
    return total


def _inflow_terms(plant, terms, t, comps, in_names, content_by_model):
    """Component carried in by each influent series over the window,
    ``{influent: {component: g}}``, from the boundary terms at the saved times."""
    inflow = {}
    for name in in_names:
        net = plant.influents[name].model
        cvec = content_by_model[net.name]
        Q, C = terms.influents[name]
        inflow[name] = {q: float(np.trapezoid(_flux(Q, C, cvec[q], net), t)) for q in comps}
    return inflow


def _dosing_inflow(plant, solution, t, comps, content_by_model, params):
    """Reagent mass injected by dosing units over the window (g).

    A DosingUnit adds its reagent's mass to the through-stream from outside the
    plant boundary, so it is a component source -- counted as inflow (the
    through-stream's own mass already enters via its upstream influent).
    ``{dosing unit: {component: g}}``.
    """
    inflow = {}
    for uname, u in plant.units.items():
        if not isinstance(u, ReagentDosingUnit):
            continue
        cvec = content_by_model[u.model.name]
        comp_vec = np.asarray(u.reagent.composition)
        Q_dose = dose_flow_series(plant, uname, t, solution, params)
        C_dose = np.broadcast_to(comp_vec, (len(t), comp_vec.shape[0]))
        inflow[uname] = {
            q: float(np.trapezoid(_flux(Q_dose, C_dose, cvec[q], u.model), t)) for q in comps
        }
    return inflow


def _outflow_terms(plant, terms, t, comps, effluent_ports, content_by_model):
    """Component carried out by each terminal (boundary) material stream,
    ``{"unit.port": {component: g}}``."""
    outflow = {}
    if effluent_ports:
        for ep in effluent_ports:
            unit, port = plant._parse_endpoint(ep, role="source")
            Q, C = terms.outlets[(unit, port)]
            net = plant.units[unit].model
            cvec = content_by_model[net.name]
            outflow[ep] = {
                q: float(np.trapezoid(_flux(np.asarray(Q), np.asarray(C), cvec[q], net), t))
                for q in comps
            }
    return outflow


def _gas_export_terms(plant, terms, t, comps, content_by_model):
    """Each component vented through the units' own gas phases over the window
    (g): the integral of every :class:`~aquakin.plant.units.GasExportUnit`'s
    ``gas_export`` dotted with its model's component content."""
    exported = dict.fromkeys(comps, 0.0)
    for unit_name, vented in terms.gas_exports.items():
        rows = np.asarray(vented)
        model = plant.units[unit_name].model
        for q, row in _component_rows(rows, content_by_model[model.name], comps).items():
            exported[q] += float(np.trapezoid(row, t))
    return exported


def _component_rows(rows, content, comps):
    """A unit's gas exchange with the outside, ``rows`` (``(n_t, n_species)``,
    a vented or co-stripped amount per saved time), as each component's content
    per saved time, ``{component: (n_t,)}``, over every one of ``comps``: gas
    leaving a unit carries all its components, so stripping and venting are
    counted for the same components."""
    return {q: rows @ content[q] for q in comps}


def _accumulation_terms(plant, solution, comps, content_by_model, params):
    """Change in each unit's component inventory, ``inventory(t1) − inventory(t0)``,
    ``{unit: {component: g}}`` over the units with a state (a stateless unit
    holds nothing)."""
    accumulation = {}
    layout = plant._state_layout
    for unit_name, (start, size) in layout.items():
        if size == 0:
            continue
        inv0 = _unit_inventory(
            plant, unit_name, solution.state[0][start : start + size], content_by_model, params
        )
        inv1 = _unit_inventory(
            plant, unit_name, solution.state[-1][start : start + size], content_by_model, params
        )
        accumulation[unit_name] = {q: inv1.get(q, 0.0) - inv0.get(q, 0.0) for q in comps}
    return accumulation


def _gas_terms(parts, comps):
    """Component leaving as gas / via an untracked electron acceptor (g).

    By the integrated plant RHS identity, summed over all units the internal
    streams cancel, leaving:  ΔInventory = (boundary in − out) + R + aeration,
    where R is the reaction-production integral over the reactive units and
    aeration is the non-reaction O2 source. So the component leaving as gas is
    gas = −(R + aeration): for COD, O2 transferred in (aeration removes COD)
    minus R_COD (the reactions' net COD production -- negative, since
    denitrification oxidises COD and the digester gas-outflow exports biogas);
    for N, −R_N (denitrification N₂; nitrification and the digester conserve N).

    ``parts`` is ``(o2_transfer, R, stripped, exported)``, integrated either from
    the saved times (:func:`_sampled_flux_terms`) or by the solve
    (:func:`_integrated_flux_terms`). Returns ``(gas, gas_detail)``.
    """
    gas = dict.fromkeys(comps, 0.0)
    gas_detail = {}

    o2_transfer, R, stripped, exported = parts
    if "COD" in comps:
        gas["COD"] += o2_transfer - R.get("COD", 0.0)
        gas_detail["aeration_O2"] = o2_transfer
        gas_detail["reaction_COD"] = -R.get("COD", 0.0)
    if "N" in comps:
        gas["N"] += -R.get("N", 0.0)
        gas_detail["denitrification_N2"] = -R.get("N", 0.0)
    # Gases co-stripped by aeration (Aeration(stripped=...)): the transfer is
    # into the liquid, so the gas leaving is its negative.
    for q, val in stripped.items():
        if val != 0.0:
            gas[q] += -val
            gas_detail[f"stripped_{q}"] = -val
    # Material vented through a unit's own gas phase (a digester headspace that
    # belongs to the unit rather than the model), outside any reaction term.
    for q, val in exported.items():
        if val != 0.0:
            gas[q] += val
            gas_detail[f"gas_export_{q}"] = val
    return gas, gas_detail


def _sampled_flux_terms(plant, solution, params, comps, in_names, effluent_ports, content):
    """The flux terms integrated over the saved times by the trapezoid rule.

    For a solution without integrated fluxes (a solve without
    ``balance=True``, saved results): the terms are read at each saved time
    (:func:`~aquakin.plant.boundary_flux.boundary_terms`) and at a point either
    side of each phase switch inside the window. Returns ``(influents, dosing,
    outlets, gas parts)`` as :func:`_integrated_flux_terms` does.
    """
    t = np.asarray(solution.t_native)  # native: the rates are per native time unit
    # Every flux term at every saved time, from one sweep of the plant per time.
    terms = boundary_terms(plant, solution, params)
    influents = _inflow_terms(plant, terms, t, comps, in_names, content)
    dosing = _dosing_inflow(plant, solution, t, comps, content, params)
    outlets = _outflow_terms(plant, terms, t, comps, effluent_ports, content)
    o2_transfer, R, stripped = _reaction_and_aeration_gas(plant, terms, t, content, comps)
    exported = _gas_export_terms(plant, terms, t, comps, content)
    return influents, dosing, outlets, (o2_transfer, R, stripped, exported)


def _integrated_flux_terms(plant, flux, comps, in_names, effluent_ports, content):
    """The flux terms the solve integrated (``Plant.solve(balance=True)``).

    Each is what its :class:`~aquakin.plant.boundary_flux.BoundaryFlux` block
    gathered between the first and last saved times, weighed by the
    components' content; the same terms :func:`_sampled_flux_terms` integrates
    over the saved times, but integrated on the solver's own steps and stages.
    Returns ``(influents, dosing, outlets, (o2_transfer, R, stripped,
    exported))``.
    """

    def grams(kind, name, model, liquid=False):
        moved = flux.over_window(kind, name)
        weights = content[model.name]
        if liquid:  # a stream at the boundary carries no gas phase, as _flux counts it
            return {q: float(moved @ _liquid_content(weights[q], model)) for q in comps}
        return {q: float(moved @ weights[q]) for q in comps}

    influents = {
        name: grams("influent", name, plant.influents[name].model, liquid=True) for name in in_names
    }
    dosing = {
        name: grams("dose", name, plant.units[name].model, liquid=True)
        for name in flux.layout.named("dose")
    }
    outlets = {}
    for ep in effluent_ports:
        unit, port = plant._parse_endpoint(ep, role="source")
        outlets[ep] = grams("outlet", (unit, port), plant.units[unit].model, liquid=True)
    rqs = [q for q in comps if q in ("COD", "N")]
    o2_transfer, R = 0.0, dict.fromkeys(rqs, 0.0)
    stripped, exported = dict.fromkeys(comps, 0.0), dict.fromkeys(comps, 0.0)
    for name in flux.layout.named("reaction"):
        unit = plant.units[name]
        reacted = grams("reaction", name, unit.model)
        for q in rqs:
            if q in unit.reaction_gas_components:
                R[q] += reacted[q]
    for name in flux.layout.named("oxygen"):
        o2_transfer += float(np.sum(flux.over_window("oxygen", name)))
        for q, g in grams("stripped", name, plant.units[name].model).items():
            stripped[q] += g
    for name in flux.layout.named("gas_export"):
        for q, g in grams("gas_export", name, plant.units[name].model).items():
            exported[q] += g
    return influents, dosing, outlets, (o2_transfer, R, stripped, exported)


def mass_balance(
    plant,
    solution,
    *,
    components=("COD", "N", "P"),
    influent_ports: list | None = None,
    effluent_ports: list | None = None,
    params=None,
) -> MassBalance:
    """Results-level mass-balance closure for a solved plant. See
    :meth:`aquakin.plant.Plant.mass_balance`."""

    params = solution_parameters(plant, solution, params)
    plant._build_state_layout()
    plant._build_parameter_layout()
    # The window is reported in the solution's own unit (``solution.t``), but the
    # flux integrals run over native time: every flow is per native time unit
    # (e.g. m3/d for an ASM plant) and the influent / control signals are
    # sampled at native times, so the integrated grams are independent of any
    # ``solve(time_unit=...)`` override.
    window = (float(solution.t[0]), float(solution.t[-1]))
    if not window[1] > window[0]:
        raise ValueError(
            f"mass_balance needs a solution over a window of time; this one has "
            f"{len(solution.t)} saved time(s) spanning t = {window[0]:g} to {window[1]:g}, "
            "over which every term is zero and the balance shows nothing (a "
            "run_to_steady_state result is one point). Solve over a window from it, "
            "e.g. plant.solve(t_span=(0, 1), y0=solution.state[-1]), and balance that."
        )
    comps = list(components)
    content_by_model = _content_by_model(plant, comps, params)

    if effluent_ports is None:
        effluent_ports = list(plant.check().dangling_outputs)
    in_names = list(plant.influents) if influent_ports is None else list(influent_ports)

    ports = (in_names, effluent_ports, content_by_model)
    if solution.boundary_flux is not None:
        fluxes = "solve"
        flux_terms = _integrated_flux_terms(plant, solution.boundary_flux, comps, *ports)
    else:
        fluxes = "saved times"
        solution = _split_at_switches(plant, solution)
        flux_terms = _sampled_flux_terms(plant, solution, params, comps, *ports)
    influents, dosing, outlets, gas_parts = flux_terms
    units = _accumulation_terms(plant, solution, comps, content_by_model, params)
    # Each total is summed in its sources' order, the dosed reagent after the influents.
    inflow = {q: _total(influents, q) + _total(dosing, q) for q in comps}
    outflow = {q: _total(outlets, q) for q in comps}
    accumulation = {q: _total(units, q) for q in comps}
    sources = {**influents, **dosing}
    gas, gas_detail = _gas_terms(gas_parts, comps)
    biogas = _biogas_cod(plant, solution, params)  # informational only
    if biogas is not None:
        gas_detail["biogas_COD"] = biogas

    notes = _inventory_notes(plant, comps)
    for extra in (
        _conservation_notes(plant, comps, params),
        _negative_gas_notes(gas, inflow, outflow, comps),
    ):
        for q in comps:
            notes[q] += extra[q]
    out = {}
    for q in comps:
        imb = inflow[q] - outflow[q] - gas[q] - accumulation[q]
        out[q] = ComponentBalance(
            component=q,
            inflow=inflow[q],
            outflow=outflow[q],
            gas=gas[q],
            accumulation=accumulation[q],
            imbalance=imb,
            notes=notes[q],
            inflow_by_source={name: g[q] for name, g in sources.items()},
            outflow_by_outlet={name: g[q] for name, g in outlets.items()},
            accumulation_by_unit={name: g[q] for name, g in units.items()},
        )
    return MassBalance(
        components=out,
        window=window,
        influent_ports=in_names,
        effluent_ports=list(effluent_ports),
        gas_detail=gas_detail,
        fluxes=fluxes,
    )


#: How far either side of a phase switch :func:`_split_at_switches` places its
#: two points, relative to the window (or the switch time, if larger): far
#: enough that the phase each lands in is not a rounding of ``t mod period``,
#: near enough that the interval between them carries no flow worth counting.
SWITCH_OFFSET = 1e-9


def _split_at_switches(plant, solution):
    """The solution to integrate the balance over: ``solution`` itself, or, when
    a unit switches phase inside the window (an SBR's
    :class:`~aquakin.plant.units.CycleEventSource`), one with a point just before
    and just after each switch added to its saved times.

    A flow or an aeration that steps at a switch is discontinuous in time, and a
    trapezoid across the step books half the jump over the whole interval it
    falls in, an error that a coarse ``t_eval`` makes large and that shrinks only
    with the interval. With the two points every trapezoid sees one phase. The
    state there is interpolated linearly between the saved times: it is
    continuous across the switch, so this is as accurate as the trapezoid. The
    times are native (the flows are per native time unit), and the first and last
    saved states, which the accumulation reads, are unchanged.
    """
    t = np.asarray(solution.t_native, dtype=float)
    t0, t1 = float(t[0]), float(t[-1])
    # A switch on the first or last saved time counts too (that save takes the
    # phase after it), so ask for the switches just beyond the window; only the
    # points inside it are added.
    pad = SWITCH_OFFSET * (t1 - t0)
    switches = sorted(
        {
            float(tt)
            for unit in plant.units.values()
            if isinstance(unit, CycleEventSource)
            for event in unit.cycle_events(t0 - pad, t1 + pad)
            for tt in event.at_times
        }
    )
    if not switches:
        return solution
    offsets = [SWITCH_OFFSET * max(t1 - t0, abs(s)) for s in switches]
    added = [s + side * d for s, d in zip(switches, offsets, strict=True) for side in (-1.0, 1.0)]
    added = np.asarray([a for a in added if t0 < a < t1])
    times = np.concatenate([t, added])
    order = np.argsort(times, kind="stable")
    state = np.asarray(solution.state, dtype=float)
    interpolated = np.stack([np.interp(added, t, col) for col in state.T], axis=1)
    rows = np.concatenate([state, interpolated])[order]
    return dataclasses.replace(solution, t=times[order], state=rows, _requested_time_unit=None)


def _reaction_terms_at(plant, t, state_full, params_full, reactive, maps=(None, None)):
    """The reaction (chemistry) term ``dC/dt`` of each reactive unit at one
    saved instant, ``{unit: (n_species,)}``.

    Each is the same :meth:`~aquakin.plant.kinetic.KineticUnit._reaction` the
    unit's ``rhs`` calls (the canonical ``model.dCdt``, positivity limiter
    included, per the plant's time unit), at the conditions that ``rhs`` used:
    :meth:`~aquakin.plant.kinetic.KineticUnit._reaction_conditions` given the
    inputs and signals the plant's RHS assembly hands the unit at ``(t,
    state_full)``. So a reactor's kinetics run at its flow-weighted inlet
    temperature, or its heat-balance temperature state, as in the solve. For an
    ADM1 digester the term also runs the gas-liquid transfer and overpressure
    gas outflow, so the biogas export is included.

    Parameters
    ----------
    plant : Plant
        The plant, with its state and parameter layouts built.
    t : float or jnp.ndarray
        Time (the plant's native unit).
    state_full : jnp.ndarray
        Flat plant state at ``t``, shape ``(total_state_size,)``.
    params_full : jnp.ndarray
        Full plant parameter vector.
    reactive : list[str]
        The units whose reaction term to return.
    maps : tuple, optional
        The cached ``(recycle_map, flow_map)`` (``RecycleResolver.cached_maps``),
        or ``(None, None)`` to probe them.

    Returns
    -------
    dict[str, jnp.ndarray]
        ``{unit: dC/dt}`` over the unit's species, per the plant's time unit.
    """
    return _unit_terms_at(plant, t, state_full, params_full, reactive, _reaction_term, maps)


def _reaction_term(unit, t, state, inputs, signals, params):
    """A unit's reaction term (:class:`~aquakin.plant.units.ReactionBalanceUnit`)."""
    return unit.reaction_term(state, inputs, params, signals)


def _oxygen_transfer_term(unit, t, state, inputs, signals, params):
    """An aerated unit's ``(oxygen, stripped)`` transfer
    (:class:`~aquakin.plant.units.OxygenTransferUnit`), as its ``rhs`` adds it."""
    return unit.oxygen_transfer(t, state, inputs, params, signals)


def _unit_terms_at(plant, t, state_full, params_full, names, term, maps=(None, None)):
    """``term(unit, t, state, inputs, signals, params)`` of each named unit at one
    saved instant, ``{unit: term}``, fed the inputs and signals the plant's RHS
    assembly hands the unit at ``(t, state_full)``."""
    import jax.numpy as jnp

    state_full = jnp.asarray(state_full)
    states = plant._split_state(state_full)
    recycle_map, flow_map = maps
    t = jnp.asarray(t)
    inputs, signals, _ = plant._unit_inputs_and_signals(
        t, states, params_full, recycle_map=recycle_map, flow_map=flow_map
    )
    out = {}
    for name in names:
        out[name] = term(
            plant.units[name],
            t,
            states[name],
            inputs[name],
            signals[name],
            plant._params_for_unit(name, params_full),
        )
    return out


def unit_terms(plant, solution, params, names, term):
    """:func:`_unit_terms_at` over every saved time, batched by ``jax.vmap`` as
    the stream reconstruction is.

    Shared by the mass balance's reaction and aeration integrals and the SBR's
    :func:`~aquakin.plant.sbr.storage_report`, so each evaluates its unit with
    the inputs and signals the solve's right-hand side gave it.

    Parameters
    ----------
    plant : Plant
        The solved plant.
    solution : PlantSolution
        Its solution.
    params : jnp.ndarray
        The plant parameter vector the solve used.
    names : list of str
        The units to evaluate.
    term : callable
        ``term(unit, t, state, inputs, signals, unit_params)``.

    Returns
    -------
    dict
        ``{unit: term over the saved times}``, each array with a leading
        ``n_t`` axis (a tuple term stacks per entry).
    """
    import jax
    import jax.numpy as jnp

    if not names:
        return {}
    params_full = plant._coerce_params(params)
    ts = jnp.asarray(solution.t_native)
    states_flat = jnp.asarray(solution.state)
    maps = plant._recycle.cached_maps(ts[0], plant._split_state(states_flat[0]), params_full)
    return jax.vmap(
        lambda t_i, row: _unit_terms_at(plant, t_i, row, params_full, names, term, maps)
    )(ts, states_flat)


def oxygen_transfer_history(plant, solution, params, names):
    """Each named unit's aeration transfer over the saved trajectory, as its
    ``rhs`` added it in the solve.

    Parameters
    ----------
    plant : Plant
        The solved plant.
    solution : PlantSolution
        The saved trajectory.
    params : jnp.ndarray or None
        The plant parameters the solve used (``None`` for the defaults).
    names : list[str]
        Units declaring :class:`~aquakin.plant.units.OxygenTransferUnit`.

    Returns
    -------
    dict[str, tuple[jnp.ndarray, jnp.ndarray]]
        ``{unit: (oxygen, stripped)}``, each shape ``(n_t, n_species)``: the
        transfer rate per unit volume (per the plant's time unit) on the aerated
        oxygen species only, and on the co-stripped gases only. It includes the
        aeration temperature correction and the closed-loop kLa, since it is the
        term the solve integrated.
    """
    if params is None:
        params = plant.default_parameters()
    return unit_terms(plant, solution, params, names, _oxygen_transfer_term)


def _reaction_and_aeration_gas(plant, terms, t, content_by_model, comps):
    """Integrate, over the saved trajectory, the aeration oxygen transfer (g O2/d
    == g COD/d removed) and the reaction-production of each component summed over
    every reactive unit (the activated-sludge reactors, the SBR and the ADM1
    digester).

    The units taking part are those declaring
    :class:`~aquakin.plant.units.ReactionBalanceUnit`, and the aerated ones those
    declaring :class:`~aquakin.plant.units.OxygenTransferUnit`; each supplies
    its own reaction term, reaction volumes and aeration transfer, so a
    variable-volume or time-phased unit (the SBR) is weighted by its volume and
    aerated at its phase at each saved time.

    Returns ``(o2_transfer, R, stripped)`` where ``R[component]`` is the window
    integral of ``Σ_units Σ_species (dC/dt)·content·volume`` (canonical g) over
    each unit's ``reaction_gas_components``. For a component conserved among
    tracked species ``R`` is zero; where it is not (denitrification reducing
    nitrate to N₂, the digester exporting biogas) ``R`` is the negative of the
    gas that left, so ``gas = −R`` (plus the aeration oxygen for COD).
    ``stripped[component]`` is the integral of the co-stripped gases' transfer
    dotted with their content (negative: a loss), for every one of ``comps``,
    as a unit's vented gas is: CO₂ stripped is carbon leaving.
    """
    rqs = [q for q in comps if q in ("COD", "N")]
    # Each term is a rate per volume at every saved time, (n_t, n_species),
    # weighted by the unit's volumes there (a variable-volume unit reads them
    # from its state) and summed over the species and the units into one row
    # per saved time, then integrated with one trapezoid.
    o2_rows = np.zeros(t.shape[0])
    R_rows = {q: np.zeros(t.shape[0]) for q in rqs}
    strip_rows = {q: np.zeros(t.shape[0]) for q in comps}
    for name, (reaction, volumes) in terms.reactions.items():
        unit = plant.units[name]
        vols = np.asarray(volumes)
        cvec = content_by_model[unit.model.name]
        react = np.asarray(reaction) * vols
        for q in rqs:
            if q in unit.reaction_gas_components:
                R_rows[q] += react @ cvec[q]
        if name in terms.transfers:
            oxygen, stripped = (np.asarray(x) * vols for x in terms.transfers[name])
            # Aeration O2 source: transfer per volume times the volume.
            o2_rows += oxygen.sum(axis=1)
            # Co-stripped gases (N2O, NO, ...) leaving to the air: their
            # component content is a gas loss (transfer is negative), in
            # every component the gas carries (CO2 is carbon).
            for q, row in _component_rows(stripped, cvec, comps).items():
                strip_rows[q] += row

    o2_transfer = float(np.trapezoid(o2_rows, t))
    R = {q: float(np.trapezoid(R_rows[q], t)) for q in rqs}
    stripped = {q: float(np.trapezoid(strip_rows[q], t)) for q in comps}
    return o2_transfer, R, stripped


def _biogas_cod(plant, solution, params):
    """Digester biogas COD exported over the window (g COD), or ``None`` if the
    plant has no ADM1 digester. CH₄ at 4 g COD/g (H₂ is negligible)."""
    from aquakin.plant.biogas import digester_gas, per_day_factor
    from aquakin.plant.errors import NoDigesterError

    try:
        gas = digester_gas(plant, solution, params)
    except NoDigesterError:
        return None
    t = np.asarray(solution.t_native)
    # ch4 is reported per day (kg/d); integrate it per native time unit.
    ch4_g = np.asarray(gas.ch4) * 1000.0 * _COD_PER_CH4 / per_day_factor(plant)
    return float(np.trapezoid(ch4_g, t))
