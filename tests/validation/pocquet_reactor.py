"""The laboratory nitritation reactor of Pocquet et al. (2016), shared by its
batch tests (``test_asmn_n2o_pocquet_batch.py``) and its SBR cycles
(``test_n2o_pocquet_sbr.py``).

Both ran in one 1.43 L reactor at 27.9 degC, its air flow imposed by a mass
flowmeter, with no NOB activity (p. 950). Each case is run as the aerated phase
of that reactor: the model's own rates, its DO held at the case's value, NO
stripped by the aeration (AOB consume NO, so its loss changes the kinetics) and
N2O left in the liquid (no modelled process consumes N2O without heterotrophs,
so the N2O left is all the N2O formed).

The batch tests use the plant's controlled tank (:func:`add_batch_tank`). The
SBR has 156 cycles, each at its own pH and DO, so its cycles are solved as one
ODE per model with pH, temperature and DO as traced inputs
(:func:`aerated_phase`): the DO held exactly at its set point, the oxygen
supplied equal to the oxygen taken up, and NO stripped at ``kLa_O2 =
uptake / (DO_sat - DO)``. That is the controlled tank's limit; on 13 SBR cycles
the two give the same emission factors to 0.04 %, the controller's DO error.

References
----------
Pocquet, M., Wu, Z., Queinnec, I. & Sperandio, M. (2016). A two pathway model
for N2O emissions by ammonium oxidizing bacteria supported by the NO/N2O
variation. Water Research 88, 948-959.
"""

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx

from aquakin import composition_table
from aquakin.plant import Aeration, CSTRUnit
from aquakin.plant.influent import InfluentSeries

T_K = 273.15 + 27.9  # the reactor's water jacket (p. 950)
VOLUME = 1.43e-3  # m3 of liquid (p. 950)
NH4_SPIKE = 10.5  # mg N/L, the batch tests' ammonium (Table 1)
X_AOB = 300.0  # g COD/m3, oxidizes the batch spike in about 10 minutes
#: kLa(NO)/kLa(O2): the square root of the diffusivity ratio, close to 1 for
#: NO (the batch emission factors do not change between 0.8 and 1.2).
NO_STRIPPING = 1.0
#: g O2/m3: the controlled tank's oxygen saturation (the ``Aeration`` default).
DO_SAT = 8.0

#: Per model: its oxygen, ammonium and AOB names, and its alkalinity in the
#: feed and at the start (in its own units: mol/m3 for ASMN, kmol/m3 for ASM3).
MODELS = {
    "asmn_n2o": {"SO": "SO", "SNH": "SNH", "XAOB": "XB_AOB", "SALK": (5.0, 10.0)},
    **{
        name: {"SO": "SO2", "SNH": "SNH4", "XAOB": "XAOB", "SALK": (0.005, 0.01)}
        for name in ("asm3_2step_n2o", "asm3_2step_n2o_nhx")
    },
}


def add_batch_tank(plant, name, model, names, *, ph, do, start):
    """Add the reactor to ``plant`` as the CSTR ``name``: 1.43 L at ``ph`` and
    27.9 degC, its DO held at ``do`` mg/L by the tank's controller and its NO
    stripped by the aeration, with a zero-flow feed. ``start`` is the state the
    caller starts it from (only its alkalinity is fed)."""
    alk_feed, _ = names["SALK"]
    zero = dict.fromkeys(model.species, 0.0)
    plant.add_unit(
        CSTRUnit(
            name=name,
            model=model,
            volume=VOLUME,
            input_port_names=["inlet"],
            conditions={"T": T_K, "pH": ph},
            # A laboratory reactor's kLa is far above a full-scale tank's, so
            # the controller's range and gains are widened to hold DO at 2
            # through the oxygen demand of the spike (within 0.013 mg/L for
            # every model at these gains).
            aeration=Aeration(
                species=names["SO"],
                do_setpoint=do,
                stripped={"SNO": NO_STRIPPING},
                kla_max=1e5,
                kla_offset=3000.0,
                Kp=5000.0,
                Ti=1e-4,
                Tt=5e-5,
            ),
        )
    )
    no_feed = model.concentrations({**zero, "SALK": alk_feed})
    plant.add_influent(
        f"{name}_feed",
        InfluentSeries(t=jnp.asarray([0.0, 1.0]), Q=jnp.zeros(2), C=jnp.tile(no_feed, (2, 1)), model=model),
        to=f"{name}.inlet",
    )
    return start


def nitrogen_contents(model):
    """Each species' nitrogen content (g N per unit), from the model's composition."""
    comp = composition_table(model)
    return np.array([comp[s].get("N", 0.0) for s in model.species])


def hno2_per_nitrite(model, names):
    """The model's own free nitrous acid per unit of nitrite as a compiled
    function of pH at the reactor's temperature, read through its ND-pathway
    rate (which runs on that model's HNO2 expression): with hydroxylamine
    saturating, the rate is ``S_HNO2 / (S_HNO2 + K_HNO2_AOB)`` of its value at
    saturating HNO2."""
    nd = next(k for k, r in enumerate(model.reaction_names) if "ND" in r and "N2O" in r)
    params = model.default_parameters()
    k_hno2 = params[model.param_index["K_HNO2_AOB"]]
    zero = dict.fromkeys(model.species, 0.0)
    base = model.concentrations({**zero, names["SO"]: 0.6, "SNH2OH": 1e6, names["XAOB"]: 1.0, names["SNH"]: 1.0})
    i_no2 = model.species.index("SNO2")

    def rate(no2, ph):
        cond = {"T": jnp.array([T_K]), "pH": jnp.reshape(ph, (1,))}
        return model.rates(base.at[i_no2].set(no2), params, cond, 0)[nd]

    @jax.jit
    def share(ph):
        x = rate(1.0, ph) / rate(1e12, ph)
        return k_hno2 * x / (1.0 - x)

    return share


def ph_for_hno2(share, nitrite, hno2_ug):
    """The pH at which ``nitrite`` (mg N/L) holds ``hno2_ug`` (ug N/L) of HNO2,
    ``share`` being a model's :func:`hno2_per_nitrite`, by bisection over pH
    6-10 (the HNO2 share falls with pH)."""
    low, high = 6.0, 10.0
    for _ in range(50):
        mid = 0.5 * (low + high)
        if float(share(mid)) * nitrite > hno2_ug * 1e-3:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


#: The aerated phase is followed on a 1-minute grid over 4 h; a cycle ends when
#: 99 % of its ammonium is oxidized.
GRID = jnp.linspace(0.0, 4.0 / 24.0, 241)[1:]
AMMONIUM_LEFT = 0.01
#: How long a phase is still followed once its ammonium is oxidized: just past the
#: next point of :data:`GRID`, where the cycle is read. Two minutes would already
#: reach the slow steps after the ammonium is gone.
FOLLOWED_AFTER = 1.1 / 1440.0


def aerated_phase(model, names):
    """A compiled solve of many aerated phases at once: ``f(C0, params, pH, T,
    DO)`` with one row of ``C0`` and one ``pH``, ``T`` and ``DO`` per phase,
    returning each phase's state on :data:`GRID`.

    Each phase stops :data:`FOLLOWED_AFTER` its ammonium falls below
    :data:`AMMONIUM_LEFT` of the start, and its later points are ``inf``. What
    follows is no part of a cycle, and there a few phases of the ASM3 models take
    over ten times the steps of the rest, for which every phase of the batch waits.

    The time since then is carried beside the state as a clock, which the error
    control leaves out, so it does not decide any step."""
    iso, ino = model.species.index(names["SO"]), model.species.index("SNO")
    inh = model.species.index(names["SNH"])

    def rhs(t, y, args):
        C, _ = y
        params, ph, temperature, do, nh4 = args
        cond = {"T": jnp.reshape(temperature, (1,)), "pH": jnp.reshape(ph, (1,))}
        dC = model.dCdt(C, params, cond, 0)
        kla = -dC[iso] / (DO_SAT - do)
        dC = dC.at[iso].set(0.0).at[ino].add(-NO_STRIPPING * kla * C[ino])
        return dC, jnp.where(C[inh] < AMMONIUM_LEFT * nh4, 1.0, 0.0)

    term = diffrax.ODETerm(rhs)
    controller = diffrax.PIDController(rtol=1e-7, atol=1e-9, norm=lambda y: optx.rms_norm(y[0]))
    finished = diffrax.Event(lambda t, y, args, **kwargs: y[1] > FOLLOWED_AFTER)

    def one(C0, params, ph, temperature, do):
        sol = diffrax.diffeqsolve(
            term, diffrax.Kvaerno5(), 0.0, GRID[-1], 1e-6, (C0, jnp.zeros(())),
            args=(params, ph, temperature, do, C0[inh]), stepsize_controller=controller, max_steps=400_000,
            saveat=diffrax.SaveAt(ts=GRID, fn=lambda t, y, args: y[0]), event=finished,
        )
        return sol.ys

    return jax.jit(jax.vmap(one, in_axes=(0, None, 0, 0, 0)))
