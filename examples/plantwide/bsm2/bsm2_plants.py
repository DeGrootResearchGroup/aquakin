"""BSM2 with a model per unit, and the same plant on one plant-wide model.

``two_model_plant`` is the shipped BSM2 (``asm1``, ``adm1`` and an interface each
way). ``on_one_model`` makes the second plant from the first one's own units and
connections, so everything the two do not have to differ in is the same object's
setting, not a second copy of a number. ``influent_on`` carries an ASM1 influent
into the core's species with its COD and total N kept, and ``crossing`` accounts
for what a stream holds on each side of an interface.

``variant`` gives the runs that explain a difference (README, *Classes*). Those
that change a constant in the water line or the digester only put the two on
copies of the core under different names, since a plant has one set of constants
per model name.
"""

from __future__ import annotations

import dataclasses
import sys
import tempfile
from pathlib import Path

import jax.numpy as jnp
import numpy as np

import aquakin
from aquakin.plant import Plant
from aquakin.plant._constants import solids_species, tss_weights
from aquakin.plant.bsm.bsm2 import (
    BSM2_ASM1_PARAMETERS,
    BSM2_CARBON_CONC,
    BSM2_CONSTANT_INFLUENT,
    BSM2_CONSTANT_INFLUENT_T,
    bsm2_asm1_model,
    bsm2_constant_influent,
    bsm2_parameters,
    build_bsm2,
)
from aquakin.plant.bsm.warmstart import BSM2_WARM_REACTOR_COMPOSITION
from aquakin.plant.cstr import CSTRUnit
from aquakin.plant.digester import ADM1DigesterUnit
from aquakin.plant.dosing import DosingUnit, Reagent
from aquakin.plant.headspace import HeadspaceDigesterUnit
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.primary_clarifier import PrimaryClarifier
from aquakin.plant.separators import IdealThickener
from aquakin.plant.streams import FEED_T_SCALAR
from aquakin.plant.takacs import TakacsClarifier
from aquakin.plant.translators import IdentityTranslator
from aquakin.utils.yaml_text import dump_yaml, load_yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bsm1"))

from bsm1_comparison import carry_over  # noqa: E402 -- found through the path above

CORE = HERE.parent / "models" / "plantwide_core.yaml"

#: BSM2's digester pH at its steady state; pH is a condition of the core.
DIGESTER_PH = 7.26
WATER_LINE_PH = 7.0
#: A start for the core's digester (g/m3): of the order of its steady state on
#: BSM2's digester feed.
DIGESTER_START = {
    "SA": 143.0, "SPRO": 17.6, "SCH4": 57.0, "SNH4": 2070.0, "SIC": 1100.0, "SI": 28.0,
    "XI": 14850.0, "XS": 110.0, "XH": 1000.0, "XPRO": 203.0, "XAC": 724.0, "XH2M": 334.0,
}  # fmt: skip
#: Groups the other levels add and BSM2's composition does not have, with their
#: stores (g COD/m3; polyphosphate g P/m3): seeded in the tanks, so that one absent
#: from a steady state has died out rather than never been there.
SEEDS = {
    "XPAO": 100.0, "XPP": 20.0, "XGLY_PAO": 20.0, "XPHA_PAO_AC": 5.0, "XPHA_PAO_PR": 5.0,
    "XGAOC": 20.0, "XGLY_GAOC": 5.0, "XPHA_GAOC_AC": 1.0, "XPHA_GAOC_PR": 1.0,
    "XGAOA": 20.0, "XGLY_GAOA": 5.0, "XPHA_GAOA_AC": 1.0, "XPHA_GAOA_PR": 1.0,
    "XAMX": 5.0,
}  # fmt: skip
#: The core's acetate, which has no nitrogen, as ASM1's ``SS`` has none.
CARBON_SPECIES = "SA"

# BSM2's particulate organic N per unit of slowly biodegradable COD.
BSM2_XS_N = BSM2_CONSTANT_INFLUENT["XND"] / BSM2_CONSTANT_INFLUENT["XS"]

# Explaining run (b): the core's water-line constants and the ASM1 parameter each
# takes its value from, with ASM1's own temperature factor.
ASM1_COUNTERPARTS = {
    "muH": "muH", "bH": "bH", "Kh": "kh", "KX": "KX", "muAUT": "muA", "bAUT": "bA",
    "KO2_H": "KOH", "KO2_HYD": "KOH", "KNO3_H": "KNO", "KNO3_HYD": "KNO", "KF": "KS",
    "KA_H": "KS", "KO2_AUT": "KOA", "KNH4_AUT": "KNH_A", "etaNO3_H": "etag",
    "etaNO3_HYD": "etah", "YH": "Y_H", "YAUT": "Y_A", "fXI": "f_P",
}  # fmt: skip
# Explaining run (c): the core's own processes without oxygen (and the slower
# decay of its nitrifiers with nitrate), which ASM1 does not have.
OWN_PROCESSES_OFF = {
    "q_FE": 0.0, "eta_b_AN": 1.0, "eta_b_AN_AUT": 1.0, "eta_b_NOX_AUT": 1.0, "kH_AN": 0.0,
    "etafe": 0.0,
}  # fmt: skip
# Explaining run (d): A's interface leaves 32 % of the biomass it digests inert.
INTERFACE_INERTS = {"fXI": 0.32, "fXI_AN": 0.32}

VARIANTS = ("n_contents", "constants", "processes", "biomass_inerts")


class HeatExchanger(IdentityTranslator):
    """The digested sludge's return to the temperature of its feed, which BSM2's
    ``ADM1toASM1`` interface includes; the concentrations are unchanged.

    ``target_model`` may be a renamed copy of the source model.
    """

    def __init__(self, source_model, target_model=None):
        super().__init__(source_model)
        self.target_model = source_model if target_model is None else target_model

    def translate_scalars(self, scalars):
        """``scalars`` with ``T`` the digester's feed temperature, where carried."""
        feed_T = scalars.pop(FEED_T_SCALAR, None)
        return scalars if feed_T is None else {**scalars, "T": feed_T}


def two_model_plant(**options):
    """BSM2 as shipped, without its influent.

    Parameters
    ----------
    **options
        ``build_bsm2``'s.

    Returns
    -------
    plant : Plant
        The plant.
    params : jnp.ndarray
        BSM2's parameters.
    """
    asm1, adm1 = bsm2_asm1_model(), aquakin.load_model("adm1")
    return build_bsm2(asm1, adm1, **options), bsm2_parameters(asm1, adm1)


def load_core(n_contents=False):
    """The plant-wide core.

    Parameters
    ----------
    n_contents : bool, optional
        Explaining run (a): with the N contents ASM1 has at BSM2's constants. ``SF``
        holds as much N as ``XS``, so hydrolysis releases none, as in ASM1.

    Returns
    -------
    CompiledModel
        The model.
    """
    if not n_contents:
        return aquakin.load_model_from_file(CORE)
    data = load_yaml(CORE.read_text(encoding="utf-8"))
    solids, biomass = BSM2_ASM1_PARAMETERS["i_XP"], BSM2_ASM1_PARAMETERS["i_XB"]
    contents = {"SI": 0.0, "SF": BSM2_XS_N, "XS": BSM2_XS_N, "XI": solids}
    contents |= dict.fromkeys(("XH", "XAUT", "XPRO", "XAC", "XH2M"), biomass)
    for species in data["species"]:
        if species["name"] in contents:
            species["composition"]["N"] = contents[species["name"]]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "plantwide_core.yaml"
        path.write_text(dump_yaml(data), encoding="utf-8")
        return aquakin.load_model_from_file(path)


def _on_model(unit, model, digester_model, digester_ph, carbon_species):
    """``unit`` of the shipped BSM2 as the same unit on ``model``."""
    settling, tss = solids_species(model)
    if isinstance(unit, ADM1DigesterUnit):
        gas = {
            name: float(unit.model.default_parameters()[unit.model.param_index[name]])
            for name in ("V_gas", "kLa", "k_P")
        }
        return HeadspaceDigesterUnit(
            name=unit.name,
            model=digester_model,
            volume=unit.volume,
            gas_volume=gas["V_gas"],
            kla=gas["kLa"],
            k_p=gas["k_P"],
            conditions={**unit.conditions, "pH": digester_ph},
        )
    if isinstance(unit, DosingUnit):
        dose = Reagent.from_species(
            model, {carbon_species: BSM2_CARBON_CONC}, label=unit.reagent.label
        )
        return dataclasses.replace(unit, reagent=dose)
    if isinstance(unit, CSTRUnit):
        aeration = unit.aeration
        if aeration is not None:
            aeration = dataclasses.replace(aeration, species="SO2", stripped="model")
        conditions = {**unit.conditions, "pH": WATER_LINE_PH}
        return dataclasses.replace(unit, model=model, conditions=conditions, aeration=aeration)
    if isinstance(unit, PrimaryClarifier):
        return dataclasses.replace(unit, model=model, settling_species=settling)
    if isinstance(unit, IdealThickener):
        return dataclasses.replace(unit, model=model, settling_species=settling, tss_species=tss)
    if isinstance(unit, TakacsClarifier):
        return dataclasses.replace(
            unit,
            model=model,
            particulate_species=list(settling),
            tss_factors=tss_weights(model),
        )
    return dataclasses.replace(unit, model=model)


def on_one_model(shipped, model, digester_model=None, digester_ph=DIGESTER_PH,
                 carbon_species=CARBON_SPECIES):  # fmt: skip
    """The shipped BSM2 with ``model`` in every unit and no interfaces.

    Parameters
    ----------
    shipped : Plant
        BSM2 from ``two_model_plant``, with no influent added.
    model : CompiledModel
        A plant-wide level.
    digester_model : CompiledModel, optional
        A renamed copy of ``model`` for the digester, so its constants can differ;
        ``model`` itself if not given.
    digester_ph : float, optional
        The digester's fixed pH.
    carbon_species : str, optional
        The species the external carbon is dosed as.

    Returns
    -------
    Plant
        The plant, without its influent.
    """
    digester_model = model if digester_model is None else digester_model
    plant = Plant(f"{shipped.name} on {model.name}", time_unit=shipped.time_unit)
    for unit in shipped.units.values():
        plant.add_unit(_on_model(unit, model, digester_model, digester_ph, carbon_species))
    for c in shipped.connections:
        translator = None
        if c.from_unit == "digester":
            translator = HeatExchanger(digester_model, model)
        elif c.to_unit == "digester" and digester_model is not model:
            translator = HeatExchanger(model, digester_model)
        seed = c.initial_value
        if seed is not None:
            seed = dataclasses.replace(seed, C=model.default_concentrations(), model=model)
        plant.connect(
            f"{c.from_unit}.{c.from_port}",
            f"{c.to_unit}.{c.to_port}",
            translator=translator,
            initial_value=seed,
        )
    plant.influent_endpoint = shipped.influent_endpoint
    plant.effluent_endpoint = shipped.effluent_endpoint
    for name, endpoint in shipped.named_streams.items():
        plant.register_stream(name, endpoint)
    return plant


def carry_over_all(model, C):
    """ASM1 concentrations in ``model``'s species, COD and total N kept
    (``bsm1_comparison.carry_over``, which is affine, on every row).

    Parameters
    ----------
    model : CompiledModel
        A plant-wide level.
    C : array-like, shape (n_t, 13)
        ASM1 concentrations.

    Returns
    -------
    np.ndarray, shape (n_t, n_species)
        The concentrations.

    Raises
    ------
    ValueError
        If the model's organics would hold more N than the influent has.
    """
    asm1 = aquakin.load_model("asm1")

    def column(values):
        given = {s: values.get(s, 0.0) for s in asm1.species}
        return np.asarray(model.concentrations(carry_over(model, given), base="zero"))

    offset = column({})
    matrix = np.stack([column({s: 1.0}) - offset for s in asm1.species])
    out = np.asarray(C) @ matrix + offset
    lowest = float(out[:, model.species_index["SNH4"]].min())
    if lowest < 0.0:
        raise ValueError(
            f"the influent has less N than '{model.name}' puts in its organics: "
            f"ammonium would be {lowest:.3g} g N/m3"
        )
    return out


def influent_on(model, series):
    """An ASM1 influent series on ``model``: same times, flow and temperature.

    Parameters
    ----------
    model : CompiledModel
        A plant-wide level.
    series : InfluentSeries
        The ASM1 influent.

    Returns
    -------
    InfluentSeries
        The same influent in ``model``'s species.
    """
    C = jnp.asarray(carry_over_all(model, series.C))
    return InfluentSeries(t=series.t, Q=series.Q, C=C, model=model, T=series.T)


def constant_influent(asm1=None):
    """BSM2's constant influent at its temperature.

    Parameters
    ----------
    asm1 : CompiledModel, optional
        The ``asm1`` of the plant it feeds; a new BSM2 one if not given.

    Returns
    -------
    InfluentSeries
        The influent.
    """
    asm1 = bsm2_asm1_model() if asm1 is None else asm1
    return bsm2_constant_influent(asm1, T=BSM2_CONSTANT_INFLUENT_T)


def warm_start(plant):
    """An initial state for a plant from ``on_one_model``: BSM2's warm reactor
    composition in the tanks, with ``SEEDS``, and ``DIGESTER_START`` in the digester.

    Parameters
    ----------
    plant : Plant
        The plant, its influent added.

    Returns
    -------
    jnp.ndarray
        The flat plant state.
    """
    tanks = plant.activated_sludge_reactors()
    model = plant.units[tanks[0]].model
    seeds = {k: v for k, v in SEEDS.items() if k in model.species_index}
    composition = carry_over(model, BSM2_WARM_REACTOR_COMPOSITION) | seeds
    warm = model.concentrations(composition, base="zero")
    digester = plant.units["digester"].model
    liquid = digester.concentrations(DIGESTER_START, base="zero")
    if "SPO4" in digester.species_index:
        liquid = liquid.at[digester.species_index["SPO4"]].set(10.0)
    start = jnp.concatenate([liquid, jnp.zeros(len(digester.gases.entries))])
    return plant.initial_state(overrides={**dict.fromkeys(tanks, warm), "digester": start})


def _with_asm1_temperature(core):
    """``core`` with its ``ASM1_COUNTERPARTS`` on BSM2's temperature factors: ASM1's
    slopes about 15 °C, and none where ASM1 has none."""
    asm1 = bsm2_asm1_model()
    slopes = {asm1.parameters[i]: (k, ref_T) for i, k, ref_T, _ in asm1.temperature_corrections}
    entries = []
    for index, k, ref_T, condition in core.temperature_corrections:
        source = ASM1_COUNTERPARTS.get(core.parameters[index])
        if source is None:
            entries.append((index, k, ref_T, condition))
        elif source in slopes:
            entries.append((index, *slopes[source], condition))
    return dataclasses.replace(core, temperature_corrections=entries)


def variant(shipped, names=(), **settings):
    """B with the explaining runs ``names`` applied.

    Parameters
    ----------
    shipped : Plant
        BSM2 from ``two_model_plant``.
    names : sequence of str, optional
        Any of ``VARIANTS``; none gives B itself on two copies of the core.
    **settings
        ``on_one_model``'s.

    Returns
    -------
    plant : Plant
        The plant, without its influent.
    parameters : dict
        The constants to set, by plant parameter name (``set_parameters``).

    Raises
    ------
    ValueError
        For a name not in ``VARIANTS``.
    """
    unknown = set(names) - set(VARIANTS)
    if unknown:
        raise ValueError(f"unknown explaining run(s) {sorted(unknown)}; choose from {VARIANTS}")
    core = load_core(n_contents="n_contents" in names)
    water = _with_asm1_temperature(core) if "constants" in names else core
    water = dataclasses.replace(water, name="core_water_line")
    digester = dataclasses.replace(core, name="core_digester")
    line, tank = {}, {}
    if "constants" in names:
        line |= {k: BSM2_ASM1_PARAMETERS[v] for k, v in ASM1_COUNTERPARTS.items()}
    if "processes" in names:
        line |= OWN_PROCESSES_OFF
    if "biomass_inerts" in names:
        tank |= INTERFACE_INERTS
    parameters = {f"{water.name}.{k}": v for k, v in line.items()}
    parameters |= {f"{digester.name}.{k}": v for k, v in tank.items()}
    return on_one_model(shipped, water, digester, **settings), parameters


def set_parameters(plant, values):
    """The plant's default parameters with ``values`` (by name) set.

    Parameters
    ----------
    plant : Plant
        The plant.
    values : dict
        Value by plant parameter name.

    Returns
    -------
    jnp.ndarray
        The parameter vector.
    """
    params = plant.default_parameters()
    for name, value in values.items():
        params = params.at[plant.parameter_index(name)].set(value)
    return params


def content(model, C, component, params=None):
    """What a concentration vector holds of ``component``, g/m3.

    Oxygen and nitrate count as negative COD and dissolved N2 as the COD its
    nitrogen gave up, so denitrification closes in both COD and N.

    Parameters
    ----------
    model : CompiledModel
        The model of ``C``.
    C : array-like, shape (..., n_species)
        Concentrations in the model's units.
    component : str
        ``"COD"``, ``"N"`` or ``"P"``.
    params : jnp.ndarray, optional
        The model's constants, which its contents may use.

    Returns
    -------
    np.ndarray
        The content.
    """
    table = model.composition(params=params)
    per_unit = np.array([float(table.get(s, {}).get(component, 0.0)) for s in model.species])
    # A species in kg COD/m3 or kmol/m3 has its content per kg or kmol.
    grams = np.array(
        [1000.0 if model.units_of(s).startswith("k") else 1.0 for s in model.species]
    )
    return np.asarray(C) @ (per_unit * grams)


def crossing(source, C_in, target, C_out, params=(None, None)):
    """What an interface does to the COD and N of a stream, g/m3.

    Parameters
    ----------
    source, target : CompiledModel
        The models on each side.
    C_in, C_out : array-like, shape (n_species,)
        The stream on each side.
    params : tuple, optional
        The two models' constants.

    Returns
    -------
    dict
        By component: ``in``, ``out`` and ``lost`` (in minus out).
    """
    out = {}
    for component in ("COD", "N"):
        before = float(content(source, C_in, component, params[0]))
        after = float(content(target, C_out, component, params[1]))
        out[component] = {"in": before, "out": after, "lost": before - after}
    return out
