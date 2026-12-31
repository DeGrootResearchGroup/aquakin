"""Chemical dosing: inject a reagent (metal salt, acid/base, external carbon)
into a stream at a fixed or feedback-controlled flow.

A :class:`DosingUnit` is an inline unit -- one stream in, the dosed stream out --
that adds a :class:`Reagent` (a fixed composition) at a dose flow. The flow is
either a constant setpoint or driven by the plant's control-signal bus: a
feedback dose declares a sensed reactor + measured species and a setpoint, and
the plant auto-wires a PI controller (the same one the aeration loop uses) that
manipulates the dose flow to hold the setpoint.

The dose only adds the reagent's *mass* to the stream. The reactive response --
the pH shift of an acid/base, metal-phosphate precipitation, the added COD's
oxygen demand -- is the downstream reactor's chemistry, not this unit's job.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.plant._constants import EPS_Q, check_not_negative
from aquakin.plant.clock_defaults import day_default, day_value
from aquakin.plant.control_law import CHANNELS, measured_law_text
from aquakin.plant.flow_setpoint import FlowParameterized
from aquakin.plant.metrics import carbon_mass
from aquakin.plant.readings import reading
from aquakin.plant.streams import Stream
from aquakin.plant.units import ControlLoop, PILoopSettings, ReagentDosingUnit, StatelessUnit

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel


# eq=False: a Reagent holds a jnp array (unhashable by value), so use identity
# equality/hash -- honestly hashable, unlike the field-based __hash__ a frozen
# dataclass with eq=True would synthesize (which raises on the array at hash time).
@dataclass(frozen=True, eq=False)
class Reagent:
    """The neat composition of a dosing reagent: a concentration vector in the
    dosed stream's model, plus a label.

    Build it by name from the species the reagent actually contains -- a methanol
    carbon source is just readily-biodegradable COD, a ferric solution is just the
    metal -- everything else is zero::

        Reagent.from_species(asm1, SS=400000.0, label="methanol")
        Reagent.from_species(asm2d, S_Fe=130000.0, label="ferric chloride")

    Attributes
    ----------
    model : CompiledModel
        The model whose species ordering ``composition`` follows (the dosed
        stream's model).
    composition : jnp.ndarray
        Concentration vector of the neat reagent, shape ``(n_species,)``.
    label : str
        A human-readable name for the reagent (used in unit names / messages).
    """

    model: CompiledModel
    composition: jnp.ndarray
    label: str = "reagent"

    @classmethod
    def from_species(cls, model, overrides=None, /, *, label="reagent", **species) -> Reagent:
        """Build a reagent from named species concentrations (everything else 0).

        Thin wrapper over :meth:`CompiledModel.concentrations` with
        ``base="zero"`` -- the neat reagent contains only the species you name.
        A model that tracks its suspended solids as a state (``XTSS`` in ASM2d)
        needs that state named too when the reagent carries particulates: give it
        their TSS (for ASM2d's ``XMeOH``, already in g TSS/m³, the same value),
        or the plant's TSS leaves them out (``plant.check()`` names it).

        Parameters
        ----------
        model : CompiledModel
            The model whose species indexing defines the composition vector.
        overrides : dict[str, float], optional
            Species name -> concentration, positional-only. Use it for names
            that are not valid Python identifiers (``"Br-"``, ``"NH4+"``); the
            keyword form below covers identifier-safe names.
        label : str, optional
            Human-readable reagent label (default ``"reagent"``).
        **species : float
            Convenience concentration overrides for identifier-safe species
            names (``SS=4e5``).

        Returns
        -------
        Reagent
            A reagent whose composition contains only the named species (every
            other species is 0).
        """
        comp = model._concentrations(overrides, "zero", species)
        return cls(model=model, composition=comp, label=label)


def dose_signal_name(controller_id: str) -> str:
    """The control-signal name a dosing controller publishes / a unit consumes."""
    return f"_dose_{controller_id}_flow"


@dataclass
class DosingUnit(StatelessUnit, FlowParameterized):
    """Inline chemical-dosing unit: ``in`` stream -> ``out`` = inlet + reagent dose.

    The dose adds ``Q_dose`` of the :class:`Reagent` to the through-stream
    (flow-mixing the compositions). Choose exactly one flow mode:

    **Fixed** -- a constant dose flow::

        DosingUnit("carbon", Reagent.from_species(asm1, SS=4e5), flow=2.0)

    **Feedback** -- a dissolved-target setpoint; the plant auto-wires a PI
    controller that senses ``measured_species`` in ``sensor`` and manipulates the
    dose flow to hold ``setpoint`` (reusing the aeration loop's controller and the
    signal bus)::

        DosingUnit("carbon", reagent, setpoint=1.0, measured_species="SNO",
                   sensor="anoxic", Kp=-0.5, Ti=0.5, flow_max=5.0)

    The dose is ``flow_offset + Kp·(setpoint − measured)`` plus its integral, so
    **the sign of ``Kp`` says which way the reagent acts**: negative for one that
    lowers what is measured (carbon for nitrate, iron for phosphate), positive,
    the default, for one that raises it (alkalinity). With the wrong sign the
    dose runs to ``flow_min`` or ``flow_max`` and stays there. The gains depend on
    the tank and the reagent: try them, and check that the setpoint is reached.

    **From a signal** -- the dose flow is a control signal another unit
    publishes (an :class:`~aquakin.plant.control.ExpressionController`, or any
    signal producer), times ``gain``; nothing is auto-wired::

        DosingUnit("carbon", reagent, flow_signal="carbon_flow")

    The unit is stateless: a fixed dose needs no state, and a feedback dose's PI
    integral lives in the auto-wired controller. The controller senses the
    sensor's outlet as its state sets it (so the dose-flow signal is available
    during the stream sweep, where this unit's output is computed); the sensor
    must therefore be a unit whose state determines the measured species there
    (a reactor, :class:`~aquakin.plant.units.SensedUnit`).

    Parameters
    ----------
    name : str
        Unit identifier.
    reagent : Reagent
        The dosed reagent. Its ``model`` is the unit's model.
    flow : float, optional
        Fixed dose flow (m³/d), the plant parameter ``"<unit>.flow"``. Give
        exactly one of ``flow``, ``setpoint`` and ``flow_signal``.
    setpoint : float, optional
        Feedback target value for ``measured_species`` at ``sensor``. It is the
        auto-wired controller's setpoint, the plant parameter
        ``"<controller>.setpoint"`` (``"<unit>_dosing.setpoint"`` unless a
        shared ``controller`` id names it).
    flow_signal : str, optional
        Name of the control signal that sets the dose flow (m³/d, times
        ``gain``). A unit of the plant must publish it; the dose is used as
        published, so a law that could go negative should bound itself with
        ``clip``.
    measured_species : str, optional
        What the feedback controller senses (required for feedback): a species
        or a measurement channel such as ``"NOx"``, as for
        :class:`~aquakin.plant.control.PIController`.
    controller : str, optional
        Shared-controller id: dosing units giving the same id share one PI
        controller (and the controller unit takes this name). ``None`` gives this
        unit its own controller.
    gain : float
        This unit's share of the controller's flow output, or of the signal's
        with ``flow_signal`` (default 1.0), so one controller can drive several
        dose points.
    Kp : float
        Proportional gain of the feedback PI controller (dose flow per unit of
        the measured species): negative for a reagent that lowers what is
        measured, positive (the default) for one that raises it.
    Ti : float
        Integral time of the feedback PI controller (d).
    input_port, output_port : str
        Port names (defaults ``"in"`` / ``"out"``).

    Other Parameters
    ----------------
    sensor : str, optional
        Where the controller measures ``measured_species`` (required for
        feedback): a unit with one outlet, or an outlet as ``"unit.port"``
        (``"mbr.permeate"``).
    Tt : float
        Anti-windup tracking time of the feedback PI controller (d).
    flow_offset : float
        Bias dose flow (m³/d): the flow when the error and its integral are zero.
    flow_min : float
        Lowest dose flow (m³/d); 0 by default, as a dose cannot be negative.
    flow_max : float
        Highest dose flow (m³/d).
    """

    name: str
    reagent: Reagent
    flow: float | None = None
    setpoint: float | None = None
    flow_signal: str | None = None
    measured_species: str | None = None
    sensor: str | None = None
    controller: str | None = None
    gain: float = 1.0
    Kp: float | None = day_default(1.0, -1)
    Ti: float | None = day_default(0.05, 1)
    Tt: float | None = day_default(0.02, 1)
    flow_offset: float = 0.0
    flow_min: float = 0.0
    flow_max: float | None = day_default(1.0e6, -1)
    input_port: str = "in"
    output_port: str = "out"

    parameter_settings = ("flow",)

    def __post_init__(self) -> None:
        given = [m for m in ("flow", "setpoint", "flow_signal") if getattr(self, m) is not None]
        if not given:
            raise ValueError(
                f"DosingUnit '{self.name}' requires exactly one of flow= (fixed), "
                f"setpoint= (feedback) or flow_signal= (a control signal); none was given."
            )
        if len(given) > 1:
            raise ValueError(
                f"DosingUnit '{self.name}' requires exactly one of flow=, setpoint= or "
                f"flow_signal=; got {' and '.join(given)}."
            )
        if self.flow is not None and self.flow < 0.0:
            raise ValueError(f"DosingUnit '{self.name}' flow must be >= 0, got {self.flow}.")
        check_not_negative(
            f"DosingUnit '{self.name}'",
            setpoint=self.setpoint,
            flow_min=self.flow_min,
            flow_max=self.flow_max,
        )
        if self.setpoint is not None and (self.measured_species is None or self.sensor is None):
            raise ValueError(
                f"DosingUnit '{self.name}' feedback dosing needs both "
                f"measured_species= and sensor=."
            )
        what = f"DosingUnit '{self.name}'"
        if (
            self.measured_species is not None
            and measured_law_text(self.measured_species, self.model, what) is None
        ):
            raise ValueError(
                f"{what} measured species '{self.measured_species}' not in the reagent's "
                f"model, and not a measurement channel ({', '.join(CHANNELS)})."
            )

    # ----- identity / protocol -------------------------------------------
    @property
    def model(self) -> CompiledModel:
        return self.reagent.model

    @property
    def input_ports(self) -> list[str]:
        return [self.input_port]

    @property
    def output_ports(self) -> list[str]:
        return [self.output_port]

    @property
    def is_closed_loop(self) -> bool:
        return self.setpoint is not None

    def controller_id(self) -> str:
        """The id of the (shared or dedicated) controller for this dose."""
        return self.controller if self.controller is not None else f"{self.name}_dosing"

    def control_loop(self) -> ControlLoop | None:
        """The dose-flow controller a feedback dose reads
        (:class:`~aquakin.plant.units.ControlLoopSource`), or ``None`` for a
        fixed or signal-driven dose.

        The controller is named by :meth:`controller_id` and runs on the
        sensor's model.
        """
        if not self.is_closed_loop:
            return None
        assert self.setpoint is not None and self.measured_species is not None, (
            "a closed-loop dose has both (DosingUnit.__post_init__)"
        )
        assert self.sensor is not None, "a closed-loop dose has a sensor"
        cid = self.controller_id()
        return ControlLoop(
            kind="dosing",
            controller_id=cid,
            controller_name=cid,
            requested_sensor=self.sensor,
            sensor=self.sensor,
            settings=PILoopSettings(
                measured_species=self.measured_species,
                setpoint=self.setpoint,
                Kp=day_value(self, "Kp"),
                Ti=day_value(self, "Ti"),
                Tt=day_value(self, "Tt"),
                offset=self.flow_offset,
                out_min=self.flow_min,
                out_max=day_value(self, "flow_max"),
            ),
            signal_name=dose_signal_name(cid),
            model=None,
            tap_first_port=False,
        )

    @property
    def required_signals(self) -> tuple[str, ...]:
        """The dose-flow signal this unit reads from the bus: its
        ``flow_signal``, or the auto-wired controller's under feedback; none for
        a fixed dose."""
        if self.flow_signal is not None:
            return (self.flow_signal,)
        if not self.is_closed_loop:
            return ()
        return (dose_signal_name(self.controller_id()),)

    def flow_signal_names(self) -> tuple[str, ...]:
        """The signals the flow rule reads
        (:class:`~aquakin.plant.units.SignalFlowUnit`)."""
        return self.required_signals

    def scheduled_setpoints(self) -> tuple[str, ...]:
        """The flows that change during a solve: an expression of time, or a dose
        on a signal (:class:`~aquakin.plant.units.ScheduledSetpointUnit`)."""
        return (*super().scheduled_setpoints(), *self.required_signals)

    # ----- behaviour ------------------------------------------------------
    def dose_flow(self, signals: dict | None, params=None) -> jnp.ndarray:
        """The dose flow at one step: the fixed ``flow``, or the gain-scaled
        signal of a feedback or signal-driven dose.

        Parameters
        ----------
        signals : dict or None
            The control-signal bus at this step; ``None`` is enough for a fixed
            dose.
        params : jnp.ndarray, optional
            The unit's parameter vector, whose ``flow`` a fixed dose uses.
            ``None`` (default) uses the unit's own ``flow``.

        Returns
        -------
        jnp.ndarray
            The dose flow (m³/d), a scalar.

        Raises
        ------
        ValueError
            If the dose reads a signal and ``signals`` is ``None``.
        """
        if self.flow is not None:
            return self._setting("flow", params)
        if signals is None:
            raise ValueError(
                f"DosingUnit '{self.name}' reads its dose flow from a signal but no "
                f"control-signal bus was supplied; a controlled dose must be "
                f"solved inside its plant (which supplies the dose-flow signal "
                f"'{self.required_signals[0]}')."
            )
        return signals[self.required_signals[0]] * self.gain

    def compute_outputs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> dict[str, Stream]:
        s_in = inputs[self.input_port]
        q_dose = self.dose_flow(signals, params)
        q_out = s_in.Q + q_dose
        mass = s_in.Q * s_in.C + q_dose * self.reagent.composition
        c_out = mass / (q_out + EPS_Q)
        # The reagent carries no side-channels of its own; the dosed stream keeps
        # the through-stream's scalars (temperature, ...): a small ambient dose into
        # a large flow does not move the temperature appreciably.
        return {self.output_port: Stream(Q=q_out, C=c_out, model=self.model, scalars=s_in.scalars)}

    constant_flow_gain = True

    def flow_outputs(self, input_flows: dict, params: jnp.ndarray, ctx=None) -> dict:
        """Output flow = inflow + dose flow, the dose :meth:`compute_outputs`
        adds: a feedback or signal-driven one is read from the bus in ``ctx``.
        It does not depend on the inflow, so the linear flow solve stays exact."""
        q_dose = self.dose_flow(None if ctx is None else ctx.signals, params)
        return {self.output_port: input_flows[self.input_port] + q_dose}


def dose_flow_at(unit: ReagentDosingUnit, signals: dict | None, unit_params):
    """A dosing unit's dose flow at one instant, from the signal bus there.

    A fixed dose reads no signal, so it is its flow whatever ``signals`` holds;
    a dose on a control signal reads it from ``signals``. Shared by
    :func:`dose_flow_series` and the mass balance's boundary terms.

    Parameters
    ----------
    unit : ReagentDosingUnit
        The dosing unit.
    signals : dict or None
        The signal bus at the instant (``None`` for a fixed dose).
    unit_params : jnp.ndarray or None
        The unit's parameters (``None`` for its own settings).

    Returns
    -------
    jnp.ndarray
        The dose flow, a scalar.
    """
    return unit.dose_flow(signals if unit.required_signals else None, unit_params)


def dose_flow_series(plant, name: str, t, solution, params) -> np.ndarray:
    """
    A dosing unit's dose flow at each saved time of a plant solution.

    The one reconstruction the mass balance and the BSM2 carbon cost share: a
    fixed dose is its flow throughout; a dose read from a control signal is the
    unit's :meth:`~ReagentDosingUnit.dose_flow` of the signal bus rebuilt at
    each saved state.

    Parameters
    ----------
    plant : Plant
        The plant ``solution`` came from (its signal bus is rebuilt only for a
        signal-driven dose).
    name : str
        The dosing unit (a :class:`ReagentDosingUnit`).
    t : array-like
        The saved times, shape ``(n_t,)``; a fixed dose needs only their count.
    solution : PlantSolution
        For a signal-driven dose, its ``t_native`` and ``state`` give the
        times and states the signal bus is rebuilt at; unused for a fixed dose.
    params : jnp.ndarray or None
        The plant parameter vector the solve used (a fixed dose reads its
        ``flow`` parameter from it); ``None`` for the units' own settings.

    Returns
    -------
    numpy.ndarray
        The dose flow (m³/d) at each saved time, shape ``(n_t,)``.
    """
    unit: ReagentDosingUnit = plant.units[name]
    unit_params = (
        None if params is None else plant._params_for_unit(name, plant._coerce_params(params))
    )
    if not unit.required_signals:
        return np.full(len(t), float(dose_flow_at(unit, None, unit_params)))

    def flow(ti, state_row):
        return dose_flow_at(unit, plant.signals_at(ti, state_row, params), unit_params)

    # One evaluation over every saved (time, state) row.
    return np.asarray(
        jax.vmap(flow)(jnp.asarray(solution.t_native), jnp.asarray(solution.state)), dtype=float
    )


def dosed_cod(plant, solution, t, params) -> float:
    """The COD the plant's dosing units add (kg COD/d), time-averaged.

    Each :class:`~aquakin.plant.units.ReagentDosingUnit`'s dose flow
    (:func:`dose_flow_series`) times its reagent's COD
    (:func:`~aquakin.plant.readings.reading`): an external-carbon dose
    counts, a metal salt adds nothing.

    Parameters
    ----------
    plant : Plant
    solution : PlantSolution
        Read only for a signal-driven dose.
    t : array-like
        The saved times, ``(n_t,)``.
    params : jnp.ndarray or None
        The plant parameter vector the solve used.

    Returns
    -------
    float
        0 when the plant has no dosing unit.

    Raises
    ------
    ValueError
        If a dosing unit's model does not say which of its species carry COD.
    """
    total = 0.0
    for name, unit in plant.units.items():
        if isinstance(unit, ReagentDosingUnit):
            # carbon_mass takes the source's COD in g/m3.
            cod = float(reading(unit.reagent.composition, unit.model, "COD"))
            total = total + carbon_mass(t, dose_flow_series(plant, name, t, solution, params), cod)
    return total
