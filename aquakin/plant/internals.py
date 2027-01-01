"""The private ``Plant`` members that modules other than ``plant.py`` may use.

``Plant`` keeps its layouts, caches and the pieces of its right-hand side
behind a leading underscore: they are not public API. The plant's helper
objects and analyses still need some of them. The recycle resolver evaluates
the RHS pieces, the coloured Jacobian reads the state layout, the solve cache
clears the plant's per-structure caches, and the audits, results and calibration
read layouts and endpoints. This module lists, for each module, which of those
private members it reaches on a plant object, so the contract between
``Plant`` and the rest of the package is a list someone can read rather than
attribute accesses scattered through it.

The modules bound onto ``Plant`` as methods (``dynamic_solve``,
``steady_solve``, ``control_loops``) are the class itself: their ``self.<name>`` uses are not
listed. A bound module that takes the plant under another name (``plant``)
is listed like any other module.

``tests/unit/test_plant_internals.py`` checks that every private ``Plant``
member used outside ``plant.py`` is listed here for the module that uses it,
and that every listed name is a ``Plant`` member still used by that module.
Renaming or changing one of these is a change to the modules listed with it.
"""

SHARED_INTERNALS: dict[str, frozenset[str]] = {
    # The mass balance's flux terms at an instant, read from that sweep.
    "plant/boundary_flux.py": frozenset(
        {
            "_coerce_params",
            "_params_for_unit",
            "_recycle",
            "_split_state",
            "_state_layout",
            "_unit_order",
        }
    ),
    # The one sweep of streams and signals at an instant, which the RHS and the
    # mass balance both read.
    "plant/unit_sweep.py": frozenset(
        {
            "_collect_inputs",
            "_compute_signals",
            "_params_for_unit",
            "_resolve_streams",
            "_temperature_block",
            "_temperatures_by_unit",
            "_unit_order",
        }
    ),
    # The couplings of the coloured Jacobian, traced through one sweep.
    "plant/wiring_pattern.py": frozenset(
        {
            "_coerce_params",
            "_compute_signals",
            "_recycle_keys",
            "_resolve_streams",
            "_split_state",
            "_state_layout",
            "_sweep_outputs",
        }
    ),
    # The per-day defaults are filled in on every unit, unit groups included.
    "plant/clock_defaults.py": frozenset({"_unit_groups"}),
    # A collapsed solve's diagnosis ranks the kinetic units in plant order.
    "plant/collapse.py": frozenset({"_unit_order"}),
    # The absent-mineral check perturbs every entry of a solid in the plant's RHS.
    "plant/mineral_check.py": frozenset({"_rhs", "_solve_cache", "_state_layout", "_unit_order"}),
    # The far-below-zero check reads each unit's part of the saved states.
    "plant/negative_check.py": frozenset({"_state_layout", "_unit_order"}),
    # Audits: the mass balance and the units check walk units in order and
    # read their layouts and parameter slices; the balance's reaction integral
    # rebuilds each unit's RHS inputs and signals at the saved states.
    "plant/balance.py": frozenset(
        {
            "_build_parameter_layout",
            "_build_state_layout",
            "_coerce_params",
            "_params_for_unit",
            "_parse_endpoint",
            "_recycle",
            "_split_state",
            "_state_layout",
            "_unit_inputs_and_signals",
        }
    ),
    "plant/units_check.py": frozenset(
        {"_declared_time_unit", "_insertion_order", "_ordered_models"}
    ),
    # The aeration history and the digester gas read a tank's or the digester's
    # slice of the run's parameter vector.
    "plant/aeration_history.py": frozenset({"_coerce_params", "_params_for_unit"}),
    "plant/biogas.py": frozenset({"_build_parameter_layout", "_params_for_unit"}),
    # The BSM builders set the benchmark's ASM1 set as the plant's defaults.
    "plant/bsm/bsm2.py": frozenset({"_misread_defaults", "_parameter_defaults"}),
    # The check that those defaults are read at the temperature they hold at.
    "plant/misread_constants.py": frozenset(
        {
            "_misread_defaults",
            "_ordered_models",
            "_params_for_unit",
        }
    ),
    # The contents a stream is read with on each side, at the run's parameters.
    "plant/edited_models.py": frozenset({"_params_for_unit"}),
    # The BSM evaluation reads the activated-sludge model's composition for its
    # effluent averages.
    "plant/bsm/evaluation.py": frozenset({"_params_for_unit"}),
    # A fit is sampled on the compiled plant it was made on.
    "plant/posterior.py": frozenset({"_copied_from"}),
    # Calibration and identifiability address units and endpoints by name.
    "plant/calibrate.py": frozenset(
        {
            "_build_state_layout",
            "_coerce_params",
            "_is_concentration_unit",
            "_named_positions",
            "_ordered_models",
            "_parse_endpoint",
            "_plant_param_index",
            "_solution_plant",
            "_state_layout",
            "_unit_groups",
            "_unit_or_raise",
        }
    ),
    # Sludge metrics read the reactors' model parameters for the BOD load.
    "plant/design.py": frozenset({"_params_for_unit"}),
    # A unit's volume, read from the plant's parameter vector when it is one.
    "plant/sized.py": frozenset({"_coerce_params", "_params_for_unit"}),
    # The solids a plant holds are read at each unit's own parameters (its volume).
    "plant/solids_held.py": frozenset({"_params_for_unit"}),
    # The influent readers take an influent's offset and constants from its slots, padding
    # a kinetic-only vector as the solves do.
    "plant/flow_setpoint.py": frozenset(
        {
            "_coerce_params",
            "_parameter_layout",
            "_solve_cache",
        }
    ),
    # The dose-flow series reads a fixed dose's flow parameter from the unit's slice.
    "plant/dosing.py": frozenset({"_coerce_params", "_params_for_unit"}),
    # Identifiability pads a kinetic-only parameter vector as the solves do.
    "plant/identifiability.py": frozenset({"_coerce_params", "_parse_endpoint"}),
    # The coloured Jacobian maps the sparsity pattern onto the state layout, and
    # traces each unit's outlets with the inputs and signals the plant hands it.
    "plant/colored.py": frozenset(
        {
            "_coerce_params",
            "_inputs_by_unit",
            "_named_positions",
            "_params_for_unit",
            "_recycle",
            "_split_state",
            "_state_layout",
            "_total_state_size",
            "_unit_inputs_and_signals",
        }
    ),
    # The recycle resolver evaluates the plant's RHS pieces to resolve tears.
    "plant/recycle.py": frozenset(
        {
            "_coerce_params",
            "_compute_signals",
            "_inputs_by_unit",
            "_params_for_unit",
            "_recycle_conns",
            "_recycle_keys",
            "_recycle_seeds",
            "_rhs",
            "_split_state",
            "_sweep_outputs",
            "_unit_order",
            "_warn_if_flow_nonaffine",
        }
    ),
    "plant/results.py": frozenset({"_is_concentration_unit", "_state_layout", "_unit_or_raise"}),
    # Saving a solution pads a kinetic-only parameter vector as the solves do.
    "plant/saved/writer.py": frozenset({"_coerce_params"}),
    # An evaluation pads the parameters, reads a stream's unit and its model's parameters.
    "plant/performance.py": frozenset({"_coerce_params", "_params_for_unit", "_parse_endpoint"}),
    # Sensitivity builds its own compiled solves around the plant's RHS.
    "plant/sensitivity.py": frozenset(
        {
            "_build_parameter_layout",
            "_build_state_layout",
            "_coerce_params",
            "_colored",
            "_default_atol",
            "_parse_operating",
            "_recycle",
            "_rhs",
            "_solution_plant",
            "_solve_cache",
            "_split_state",
        }
    ),
    # The solve cache resets the plant's per-structure caches and flags, and
    # settles the structure (derived controllers, evaluation order) once.
    # A solution is read at the vector it was solved with, a given one padded first.
    # The missing-solids check asks each of the plant's models what its TSS leaves out,
    # and reads the liquid of the units whose state leads with it.
    "plant/solids_check.py": frozenset({"_is_concentration_unit", "_ordered_models"}),
    "plant/solution_parameters.py": frozenset({"_coerce_params"}),
    "plant/solve_cache.py": frozenset(
        {
            "_COLORED_MIN_STATES",
            "_colored",
            "_declared_time_unit",
            "_finalize_topology",
            "_checked_once",
            "_influents_added",
            "_influents_put",
            "_insertion_order",
            "_materialize_control_loops",
            "_parameter_defaults",
            "_params_unit_cache",
            "_recycle",
            "_solve_cache",
            "_structure_settled",
            "_time_unit_key",
        }
    ),
    # The copy a compiled plant is built from: every part a later edit could reach.
    "plant/solved_plant.py": frozenset(
        {
            "_clock_inputs",
            "_colored",
            "_copied_from",
            "_derived_settings",
            "_derived_units",
            "_influents_added",
            "_influents_put",
            "_insertion_order",
            "_parameter_defaults",
            "_recycle",
            "_solve_cache",
            "_time_unit_key",
            "_unit_groups",
            "_unit_order",
            "_units_as_built",
        }
    ),
    # A plant built from a spec shares its compiled solves under its fingerprint.
    # The control-loop auto-wiring (bound onto Plant) groups units in the order
    # they were added, which fixes the derived controllers' parameter blocks.
    "plant/control_loops.py": frozenset(
        {
            "_derived_settings",
            "_derived_units",
            "_insertion_order",
            "_parse_endpoint",
            "_structure_changed",
            "_unit_order",
        }
    ),
    # The signal bus gathers each producer's sensed streams from the states.
    "plant/signal_bus.py": frozenset({"_collect_inputs", "_inputs_by_unit", "_params_for_unit"}),
    "plant/spec.py": frozenset(
        {
            "_derived_units",
            "_influents_added",
            "_insertion_order",
            "_misread_defaults",
            "_parameter_defaults",
            "_parse_endpoint",
            "_settle_inputs",
            "_solve_cache",
        }
    ),
    # A unit group (an activated-sludge tank) checks its members' names before
    # adding them, and keeps the layout it added.
    "plant/unit_group.py": frozenset({"_check_unit_name", "_unit_groups"}),
    "plant/wiring.py": frozenset({"_parse_endpoint"}),
    "plant/state_checks.py": frozenset(
        {"_is_concentration_unit", "_params_for_unit", "_split_state", "_unit_order"}
    ),
    "plant/temperature.py": frozenset({"_temperature_units"}),
    # The right-hand side with the influents held, as a key of the compiled solves.
    "plant/steady_solve.py": frozenset({"_rhs"}),
    # The rates and the Jacobian the check of a steady state reads, compiled once per
    # plant, the units its states belong to, and what a message calls each.
    "plant/steady_check.py": frozenset(
        {"_describe_state_index", "_rhs", "_solve_cache", "_state_layout"}
    ),
    # Which organisms a steady state has lost, read from the units' states.
    "plant/washed_out.py": frozenset({"_split_state", "_unit_order"}),
    # The wrong-scale check of the temperatures a parameter vector sets.
    "plant/temperature_check.py": frozenset({"_plant_param_index"}),
    "study/simulate.py": frozenset({"_parse_endpoint"}),
    # A compiled plant takes over the structure of its plant's settled copy, and binds
    # the plant's own functions as its methods.
    "plant/compiled.py": frozenset(
        {
            "_COLORED_MIN_STATES",
            "_build_jitted_forward_fast",
            "_build_jitted_solve",
            "_build_parameter_layout",
            "_build_state_layout",
            "_checked_once",
            "_coerce_params",
            "_collect_inputs",
            "_colored",
            "_compute_signals",
            "_declared_time_unit",
            "_default_atol",
            "_derived_settings",
            "_derived_units",
            "_describe_state_index",
            "_esdirk_stable_adjoint",
            "_event_segment_solver",
            "_finalize_solution",
            "_influents_added",
            "_influents_put",
            "_inputs_by_unit",
            "_insertion_order",
            "_is_concentration_unit",
            "_misread_defaults",
            "_named_positions",
            "_ordered_models",
            "_parameter_defaults",
            "_parameter_layout",
            "_params_for_unit",
            "_parse_endpoint",
            "_parse_operating",
            "_plant_param_index",
            "_recycle",
            "_recycle_conns",
            "_recycle_keys",
            "_recycle_seeds",
            "_resolve_diff_config",
            "_resolve_streams",
            "_rhs",
            "_run_one_time_guards",
            "_signal_order",
            "_slice_unit_params",
            "_solve_cache",
            "_solve_forward_fast",
            "_solve_jax_adjoint",
            "_solve_stable_adjoint",
            "_solve_with_events",
            "_split_state",
            "_state_layout",
            "_state_map",
            "_steady_arclength_fallback",
            "_steady_continuation_fallback",
            "_steady_fallback_ladder",
            "_steady_forward_event",
            "_steady_forward_frozen",
            "_steady_forward_result",
            "_steady_scale_floor",
            "_stream_sweep",
            "_structure_changed",
            "_sweep_outputs",
            "_temperature_block",
            "_temperature_units",
            "_temperatures_by_unit",
            "_topology",
            "_total_state_size",
            "_unit_flow_defaults",
            "_unit_groups",
            "_unit_inputs_and_signals",
            "_unit_operating_pH",
            "_unit_or_raise",
            "_unit_order",
            "_validate_solve_args",
            "_warn_if_flow_nonaffine",
            "_warn_if_norm_test_overstates",
        }
    ),
}
