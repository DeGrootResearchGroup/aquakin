"""How a plant's parameters, states, units and ports are named and listed.

The flat parameter and state vectors are addressed by name here: the defaults and
the overrides of a parameter vector, an initial state and its named form, and the
units, ports and species a caller can name. The functions take the plant as
``self`` and are bound onto it as methods.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.hints import did_you_mean
from aquakin.core.model import CompiledModel
from aquakin.integrate._common import (
    default_atol,
)
from aquakin.plant import unit_group as _unit_group
from aquakin.plant.cstr import AerationUnit
from aquakin.plant.errors import (
    UnknownPortError,
    UnknownUnitError,
    WiringError,
)
from aquakin.plant.flow_setpoint import (
    FlowParameterized,
    check_setting_overrides,
    checked_settings,
)
from aquakin.plant.temperature_check import checked_temperatures
from aquakin.plant.units import (
    FixedVolumeUnit,
    Unit,
    completed_entries,
    stream_model,
    unit_model,
)


def _ordered_models(self) -> list[CompiledModel]:
    """The distinct kinetic models, in first-appearance order.

    Deduplicated by object **identity** (two units sharing the same
    compiled model see one block). Parameter blocks are keyed by
    ``model.name``, so two *distinct* models sharing a name would
    collide; reject that here rather than silently mis-slice the
    parameter vector. This is the single source of truth for both
    :meth:`_build_parameter_layout` and :meth:`default_parameters`, so the
    layout and the default vector can never disagree.
    """
    seen: list[CompiledModel] = []
    for name in self._insertion_order:
        net = unit_model(self.units[name])
        if net is None:
            continue
        if any(s is net for s in seen):
            continue
        if any(s.name == net.name for s in seen):
            raise ValueError(
                f"Two distinct models share the name '{net.name}'. "
                f"Parameter blocks are keyed by model name, so names "
                f"must be unique across the plant's models."
            )
        seen.append(net)
    return seen


def time_unit(self) -> str | None:
    """The plant's clock, or ``None``.

    ``t_span`` / ``t_eval`` passed to :meth:`solve` are in this unit (unless
    a ``time_unit=`` override is given), and flows are in m3 per this unit.
    It is the ``time_unit`` the plant was created with -- ``"d"`` for the
    BSM-family builders. A plant created without one (deprecated) uses the
    unit shared by every kinetic model's rate constants
    (:attr:`CompiledModel.time_unit`), and is ``None`` when it has no
    kinetic model or its models disagree on (or do not declare) one -- in
    which case a ``time_unit=`` conversion in :meth:`solve` cannot be
    applied.
    """
    if self._declared_time_unit is not None:
        return self._declared_time_unit
    units = {net.time_unit for net in self._ordered_models()}
    if len(units) == 1:
        return next(iter(units))
    return None


def _unit_flow_defaults(unit) -> list[float]:
    """A flow-bearing unit's ordered setpoint defaults (``[]`` otherwise)."""
    return list(unit.flow_param_defaults()) if isinstance(unit, FlowParameterized) else []


def _coerce_params(self, given: jnp.ndarray) -> jnp.ndarray:
    """Accept a full parameter vector, or a kinetic-only one (padded).

    The full vector is ``[kinetic models | flow setpoints]``. A vector of
    only the kinetic length -- e.g. one built by concatenating the model
    defaults, the convention before flow setpoints became parameters -- is
    padded with the default flow setpoints, so existing vectors keep
    working; a temperature on the wrong scale, or a value outside its unit's limits, is
    refused.
    """
    self._build_parameter_layout()
    params = jnp.asarray(given, dtype=float)
    total = self._parameter_layout.total_size
    kinetic = self._parameter_layout.kinetic_size
    if params.shape == (kinetic,) and total > kinetic:
        params = jnp.concatenate([params, self.default_parameters()[kinetic:]])
    elif params.shape != (total,):
        raise ValueError(
            f"params has shape {params.shape}, expected ({total},) "
            f"(or the kinetic-only ({kinetic},), padded with flow setpoints)."
        )
    return checked_settings(self, checked_temperatures(self, params))


def _parse_endpoint(self, spec: str, *, role: str) -> tuple[str, str]:
    """Resolve a ``"unit.port"`` / ``"unit"`` endpoint string to ``(unit, port)``.

    ``role`` is ``"source"`` (resolves against the unit's output ports) or
    ``"destination"`` (input ports). A bare unit infers its sole port for
    that role; an unknown unit, an unknown port, or an ambiguous bare unit
    (more than one port for the role) raises a clear error.
    """
    unit_name, _, port = _unit_group.member_endpoint(self, spec, role).partition(".")
    if unit_name not in self.units:
        if unit_name in self.influents:
            raise WiringError(
                f"'{unit_name}' is an influent, not a unit; wire it with "
                f"add_influent('{unit_name}', series, to=...), not connect()."
            )
        raise UnknownUnitError(f"Unknown unit '{unit_name}' in endpoint '{spec}'.")
    ports = (
        self.units[unit_name].output_ports
        if role == "source"
        else self.units[unit_name].input_ports
    )
    if port:
        if port not in ports:
            raise UnknownPortError(
                f"Unit '{unit_name}' has no {role} port '{port}'; available: {list(ports)}."
            )
        return unit_name, port
    if len(ports) != 1:
        raise WiringError(
            f"Endpoint '{spec}' omits the port, but unit '{unit_name}' has "
            f"{len(ports)} {role} ports {list(ports)}; name one explicitly "
            f"as '{unit_name}.<port>'."
        )
    return unit_name, ports[0]


def default_parameters(self) -> jnp.ndarray:
    """Default parameters: kinetic models (with a builder's overrides), flow setpoints.

    Evaluated eagerly, so it is a constant inside a ``jax.jit`` trace (a traced
    default would route a forward solve to the differentiated path).

    Builds the parameter layout on the way: it is what a unit's parameter
    slice is read through, and nothing else on this path builds it when the
    plant has no parameter defaults of its own (#1458).
    """
    self._build_parameter_layout()
    blocks = [np.asarray(net.default_parameters()) for net in self._ordered_models()]
    blocks += [self._unit_flow_defaults(o) for o in self._parameter_owners().values()]
    vector = np.concatenate([np.zeros((0,)), *blocks]).astype(float)
    if self._parameter_defaults:
        index = self._plant_param_index()
        for name, value in self._parameter_defaults.items():
            vector[index[name]] = value
    with jax.ensure_compile_time_eval():
        return jnp.asarray(vector)


def _plant_param_index(self) -> dict[str, int]:
    """Map ``"<model>.<param>"`` -> index in the flat plant parameter vector.

    Built from the per-model parameter blocks (:attr:`model_param_blocks`)
    and each model's own ``param_index``. The key prefixes a model's
    namespaced parameter name with the model name, so the same flat vector
    the integrator uses gets a friendly by-name address.
    """
    self._build_parameter_layout()
    blocks = self._parameter_layout.model_param_blocks
    index: dict[str, int] = {}
    for net in self._ordered_models():
        start, _ = blocks[net.name]
        for pname, local in net.param_index.items():
            index[f"{net.name}.{pname}"] = start + local
    # Flow setpoints are addressed ``"<unit>.<setpoint>"`` (e.g.
    # ``"underflow_split.ras"``), the differentiable design-variable knobs.
    owners = self._parameter_owners()
    for name, (fstart, _) in self._parameter_layout.unit_flow_blocks.items():
        local_names = owners[name].flow_param_local_names()
        for j, local_name in enumerate(local_names):
            key = f"{name}.{local_name}"
            if key in index:
                raise WiringError(
                    f"plant parameter name '{key}' is both a model parameter and a flow "
                    f"setpoint; rename unit '{name}' so it differs from every model name"
                )
            index[key] = fstart + j
    return index


def parameter_names(self) -> list[str]:
    """The plant's calibratable parameter names, ``"<model>.<param>"``.

    Each kinetic model contributes its (namespaced) parameter names
    prefixed by the model name -- e.g. ``"asm1.muH"`` or
    ``"adm1.k_hyd_ch"`` -- which are the keys accepted by
    :meth:`parameter_values` / :meth:`parameter_index`.
    """
    return list(self._plant_param_index())


def parameter_index(self, name: str) -> int:
    """Flat index of ``name`` (``"<model>.<param>"``) in the parameter vector.

    The companion to :meth:`parameter_values` for code that needs the
    *position* rather than a new vector -- e.g. ``jax.grad`` with respect to
    one parameter, which can't go through :meth:`parameter_values` (that
    materializes concrete values) -- without hand-computing the model
    block offset. Raises ``KeyError`` with a close-match hint for an unknown
    name.

    Examples
    --------
    >>> gidx = plant.parameter_index("adm1.k_m_ac")
    >>> grad = jax.grad(lambda th: f(params.at[gidx].set(th)))(theta0)
    """
    index = self._plant_param_index()
    if name not in index:
        suffix = did_you_mean(name, list(index))
        raise KeyError(
            f"Unknown plant parameter '{name}'. Keys are "
            f"'<model>.<param>' (see plant.parameter_names()).{suffix}"
        )
    return index[name]


def parameter_values(self, overrides: dict | None = None, /) -> jnp.ndarray:
    """Plant parameter vector: the defaults with named entries overridden.

    The plant analogue of ``CompiledModel.parameter_values``. Keys are
    ``"<model>.<param>"`` -- the model name plus the model's own
    (namespaced) parameter name -- so you can bump one rate in a
    multi-model plant (e.g. BSM2's ASM1 water line + ADM1 digester)
    without hunting the block offset and index by hand.

    Parameters
    ----------
    overrides : dict[str, float], optional
        Map of ``"<model>.<param>"`` to a new value. Unknown names raise a
        ``KeyError`` with a close-match hint. ``None`` returns the defaults.

    Returns
    -------
    jnp.ndarray
        The flat parameter vector to pass to :meth:`solve`.

    Raises
    ------
    KeyError
        For a name that is not a plant parameter.
    ValueError
        For an operating setting outside what its unit can run at, such as
        a :class:`RatioSplitter` fraction outside ``[0, 1]``.

    Examples
    --------
    >>> params = plant.parameter_values({"asm1.muH": 4.0, "adm1.k_hyd": 10.0})
    >>> plant.solve(t_span=(0.0, 200.0), params=params)

    See Also
    --------
    parameter_names : the valid keys.
    """
    base = self.default_parameters()
    if overrides is None:
        return base
    if not isinstance(overrides, dict):
        raise TypeError(
            "overrides must be a dict of '<model>.<param>' -> value; got "
            f"{type(overrides).__name__}."
        )
    if not overrides:
        return base
    index = self._plant_param_index()
    idxs, vals = [], []
    for name, value in overrides.items():
        if name not in index:
            suffix = did_you_mean(name, list(index))
            raise KeyError(
                f"Unknown plant parameter '{name}'. Keys are "
                f"'<model>.<param>' (see plant.parameter_names()).{suffix}"
            )
        idxs.append(index[name])
        vals.append(float(value))
    check_setting_overrides(self._parameter_owners(), overrides)
    return base.at[jnp.asarray(idxs)].set(jnp.asarray(vals, dtype=base.dtype))


def _unit_or_raise(self, name: str) -> Unit:
    """Return ``self.units[name]`` or a ``KeyError`` with a close-match hint."""
    if name not in self.units:
        suffix = did_you_mean(name, list(self.units))
        raise UnknownUnitError(
            f"Unknown unit '{name}'. Units (see plant.list_units()): {self.list_units()}.{suffix}"
        )
    return self.units[name]


def list_units(self) -> list[str]:
    """The plant's unit names, in the order added.

    Each name keys :attr:`units`, is the ``unit`` part of the ``"unit.port"``
    endpoints :meth:`stream` / :meth:`connect` accept, and is a key of
    :meth:`states_by_unit` / :meth:`PlantSolution.unit_state`. See
    :meth:`list_ports` for the ports and :meth:`list_species` for a kinetic
    unit's species. Available before solving (it is plant structure).
    """
    return list(self._insertion_order)


def list_ports(self, unit: str | None = None, *, role: str = "output") -> list[str]:
    """The ``"unit.port"`` endpoint strings, for discovering stream args.

    ``role="output"`` (default) returns every unit-*output* endpoint -- the
    strings :meth:`stream` reconstructs and :meth:`connect` reads from as a
    source. ``role="input"`` returns the input endpoints (:meth:`connect`
    destinations). Pass ``unit`` to restrict to one unit. No reading the
    builder source to find a port string.
    """
    if role not in ("output", "input"):
        raise ValueError(f"role must be 'output' or 'input'; got {role!r}.")
    names = [unit] if unit is not None else list(self._insertion_order)
    out: list[str] = []
    for name in names:
        u = self._unit_or_raise(name)
        ports = u.output_ports if role == "output" else u.input_ports
        out.extend(f"{name}.{p}" for p in ports)
    return out


def activated_sludge_reactors(self, *, require_volume: bool = True) -> list[str]:
    """The activated-sludge reactor units (CSTR / MBR), in plant order.

    Identified as an :class:`~aquakin.plant.cstr.AerationUnit` (a CSTR, MBR,
    IFAS tank or SBR) -- the digester and the other volumed units are not.
    ``require_volume`` (the default) additionally requires a fixed volume
    (:class:`~aquakin.plant.units.FixedVolumeUnit`): warm-starts and sizing need
    the volume, whereas the mixing-energy term wants every mechanically
    mixed reactor regardless. The single source of truth behind the
    warm-start / design / evaluation reactor heuristics.
    """
    names = []
    for name in self._unit_order:
        unit = self.units[name]
        if not isinstance(unit, AerationUnit):
            continue
        if require_volume and not isinstance(unit, FixedVolumeUnit):
            continue
        names.append(name)
    return names


def _is_concentration_unit(unit) -> bool:
    """Whether a unit's state leads with its model's concentration vector (so
    it can be indexed by species).

    Read from its declared layout
    (:meth:`~aquakin.plant.state_layout.StateLayout.species_head`): true when
    the layout starts with the model's species as concentrations (a CSTR,
    a digester, a storage tank, an MBR, an SBR, the filtered primary
    clarifier, the bulk liquid of an IFAS tank or a headspace digester).
    False for a stateless unit, the layered Takacs settler, and a hydraulic
    delay, whose state holds loads.
    """
    net = unit_model(unit)
    if net is None:
        return False
    return unit.state_layout().species_head(net)


def list_species(self, unit: str) -> list[str]:
    """The species names of a concentration-vector unit's model.

    These are the valid names for :meth:`PlantSolution.C_named` and
    :meth:`PlantSolution.to_dataframe` on that unit. Raises ``KeyError`` for
    an unknown unit (with a hint), or for a unit whose state is not a
    concentration vector (a mixer/splitter/clarifier) -- use
    :meth:`stream` to read those as flow streams instead.
    """
    u = self._unit_or_raise(unit)
    if not self._is_concentration_unit(u):
        indexable = [n for n in self._insertion_order if self._is_concentration_unit(self.units[n])]
        raise KeyError(
            f"Unit '{unit}' state is not a concentration vector, so it has "
            f"no per-species columns (read it as a stream with "
            f"plant.stream(sol, ...) instead). Concentration units: "
            f"{indexable}."
        )
    return list(stream_model(u, unit, "list its species").species)


def _default_atol(self, y0: jnp.ndarray, atol_factor: float = 1e-6) -> jnp.ndarray:
    """The default per-component ``atol``, scaled off ``y0`` and the unit defaults.

    Shared by :meth:`solve` and :meth:`run_to_steady_state`. It is evaluated
    under ``jax.ensure_compile_time_eval`` so that, inside a ``jax.jit`` /
    ``jax.grad`` trace, a concrete ``y0`` gives a concrete tolerance (the same
    value as the eager call) rather than one staged into the trace; a traced
    ``y0`` still gives a traced tolerance.

    Parameters
    ----------
    y0 : jnp.ndarray
        Flat initial state, shape ``(total_state_size,)``.
    atol_factor : float
        Fraction of each component's typical magnitude used as its floor.

    Returns
    -------
    jnp.ndarray
        Per-component absolute tolerance, shape ``(total_state_size,)``.
    """
    with jax.ensure_compile_time_eval():
        # The units' own scales, also where the plant has an ``initial_state`` of its own.
        return default_atol(y0, initial_state(self), atol_factor=atol_factor)


def initial_state(self, overrides: dict[str, jnp.ndarray] | None = None) -> jnp.ndarray:
    """Concatenated initial state from each unit's ``initial_state()``.

    Parameters
    ----------
    overrides : dict[str, array-like], optional
        Map of unit name to an initial-state vector that replaces that
        unit's own ``initial_state()``. Each vector must have length equal
        to the unit's ``state_size``. Use this to warm-start a plant --
        e.g. seed the activated-sludge reactors with a healthy biomass
        before settling a slow digester -- without reaching into the
        internal state layout::

            warm = asm1.concentrations(XB_H=2244.0, ...)   # (n_species,)
            y0 = plant.initial_state(overrides={t: warm for t in tanks})

    Returns
    -------
    jnp.ndarray
        The flat initial-state vector, shape ``(total_state_size,)``.

    Raises
    ------
    KeyError
        If an override names a unit not in the plant.
    ValueError
        If an override vector length does not match the unit's state size.
    """
    self._build_state_layout()
    if self._total_state_size == 0:
        return jnp.zeros((0,))
    overrides = overrides or {}
    unknown = set(overrides) - set(self.units)
    if unknown:
        raise UnknownUnitError(
            f"initial_state overrides name unknown units {sorted(unknown)}; "
            f"valid units are {sorted(self.units)}."
        )
    pieces: list[jnp.ndarray] = []
    # A concrete start stays concrete inside a caller's ``jax.jit``, so the solve's
    # checks can read it there too; a traced setting or override still gives a traced one.
    with jax.ensure_compile_time_eval():
        for name in self._unit_order:
            if name in overrides:
                vec = jnp.asarray(overrides[name])
                expected = self.units[name].state_size
                if vec.shape != (expected,):
                    raise ValueError(
                        f"initial_state override for unit '{name}' has shape "
                        f"{vec.shape}, expected ({expected},)."
                    )
                pieces.append(vec)
            else:
                pieces.append(self.units[name].initial_state())
        if self._temperature_block[1]:
            pieces.append(self.temperature_model.initial_state(self))
        return jnp.concatenate(pieces)


def state_names(self) -> dict[str, tuple[str, ...]]:
    """The name of every state entry, by unit, in the plant's state order.

    Each unit names its own entries (:meth:`Unit.state_names`): species for
    concentrations, short names for anything else. A unit whose temperature
    is a state (a :class:`HeatBalanceTemperature` model) has a ``"T"`` entry
    too, although it sits in the temperature block at the tail of the flat
    vector. Stored states are keyed by these names, so they survive a change
    of unit order or of the state layout.

    Returns
    -------
    dict
        ``{unit_name: (name, ...)}``; stateless units are left out.

    Raises
    ------
    WiringError
        If a unit's names do not match its state size or repeat.
    """
    self._build_state_layout()
    out: dict[str, tuple[str, ...]] = {}
    for name in self._unit_order:
        unit = self.units[name]
        if unit.state_size == 0:
            continue
        names = tuple(unit.state_names())
        if len(names) != unit.state_size or len(set(names)) != len(names):
            raise WiringError(
                f"unit '{name}' names {len(names)} state entries "
                f"({len(set(names))} distinct) for a state of size {unit.state_size}"
            )
        out[name] = names
    for name in self._temperature_units:
        out[name] = (*out.get(name, ()), "T")
    return out


def _named_positions(self) -> dict[str, dict[str, int]]:
    """``{unit: {state name: flat index}}``."""
    names = self.state_names()
    positions: dict[str, dict[str, int]] = {}
    for unit, (start, size) in self._state_layout.items():
        if size:
            positions[unit] = {n: start + i for i, n in enumerate(names[unit][:size])}
    t_start, _ = self._temperature_block
    for i, unit in enumerate(self._temperature_units):
        positions.setdefault(unit, {})["T"] = t_start + i
    return positions


def named_state(self, state_full) -> dict[str, dict[str, float]]:
    """A flat plant vector as ``{unit: {state name: value}}``.

    The by-name form of a state (an initial state, a solution's
    :attr:`~PlantSolution.final_state`, a fitted ``y0``) for storing it:
    :meth:`state_from_named` reads it back into this plant, or into one
    whose units sit in a different order.

    Parameters
    ----------
    state_full : array-like
        A flat plant vector, shape ``(total_state_size,)``.

    Returns
    -------
    dict
    """
    import numpy as np

    values = np.asarray(state_full, dtype=float)
    positions = self._named_positions()
    if values.shape != (self._total_state_size,):
        raise ValueError(f"a plant state has shape ({self._total_state_size},), got {values.shape}")
    return {
        unit: {n: float(values[i]) for n, i in entries.items()}
        for unit, entries in positions.items()
    }


def state_from_named(self, named: dict, *, base=None) -> jnp.ndarray:
    """A flat plant vector from ``{unit: {state name: value}}``.

    The inverse of :meth:`named_state`. Entries not given keep their value in
    ``base``; without one, a state from an earlier release is completed, with a warning.

    Parameters
    ----------
    named : dict
        ``{unit: {state name: value}}``; any subset of the plant's entries.
    base : array-like, optional
        The vector to start from (default :meth:`initial_state`).

    Returns
    -------
    jnp.ndarray
        Shape ``(total_state_size,)``.

    Raises
    ------
    UnknownUnitError
        If a unit is not in the plant or has no state.
    KeyError
        If a state name is not one of the unit's.
    """
    import numpy as np

    positions = self._named_positions()
    values = np.array(self.initial_state() if base is None else base, dtype=float)
    for unit, entries in named.items():
        if unit not in positions:
            hint = did_you_mean(unit, list(positions))
            raise UnknownUnitError(f"no unit with a state named '{unit}'.{hint}")
        entries = completed_entries(self, unit, entries, base)
        for n, v in entries.items():
            if n not in positions[unit]:
                hint = did_you_mean(n, list(positions[unit]))
                raise KeyError(f"unit '{unit}' has no state entry '{n}'.{hint}")
            values[positions[unit][n]] = float(v)
    return jnp.asarray(values)


def states_by_unit(self, state_full: jnp.ndarray) -> dict[str, jnp.ndarray]:
    """Split a flat plant vector into a ``{unit_name: sub-vector}`` map.

    The inverse of :meth:`initial_state` with ``overrides``: that assembles
    a flat vector from per-unit pieces, this splits one back apart. Works on
    any flat plant vector in the plant's state layout -- an initial state, a
    solution snapshot (:attr:`PlantSolution.final_state`), or a derivative
    from :meth:`derivative`::

        dig = plant.states_by_unit(sol.final_state)["digester"]
        rate = plant.states_by_unit(plant.derivative(y0))["tank5"]

    Parameters
    ----------
    state_full : jnp.ndarray
        A flat plant vector, shape ``(total_state_size,)``.

    Returns
    -------
    dict
        ``{unit_name: sub-vector}``, each of shape ``(unit.state_size,)`` in
        the unit-addition order.
    """
    self._build_state_layout()
    return self._split_state(jnp.asarray(state_full))


def list_streams(self) -> dict[str, str]:
    """The registered semantic stream names ``{name: "unit.port"}``.

    The engineering shortcuts :meth:`stream` accepts (``"effluent"``,
    ``"ras"``, ...) and the internal port each resolves to -- the discoverable
    companion to :meth:`list_ports`, so you never read the builder source to
    find a port string. Empty on a plant whose builder registered none.
    """
    return dict(self.named_streams)
