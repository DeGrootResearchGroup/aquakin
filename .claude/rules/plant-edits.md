---
paths:
  - "aquakin/plant/plant.py"
  - "aquakin/plant/compiled.py"
  - "aquakin/plant/working_copy.py"
  - "aquakin/plant/solved_plant.py"
  - "aquakin/plant/solve_cache.py"
  - "aquakin/plant/derived.py"
  - "aquakin/plant/engine.py"
  - "aquakin/plant/addressing.py"
  - "aquakin/plant/stream_reading.py"
---

# Rules — an edited plant, a solved one and a compiled one (`aquakin/plant/`)

A `Plant` can be edited at any time; its solutions and a `CompiledPlant` must not
follow. The caches themselves: `.claude/rules/plant-solve.md`.

- **A plant is only read; what it implies is worked out on its working copy** (`working_copy.working_copy`, bound
  as `Plant._structure`): the layouts, the controllers of its units' loops, its influents on its clock, the
  per-day defaults. Nothing writes to a unit or an influent the user gave. A function that needs any of these is
  decorated `layout.on_structure` (it then runs on the copy, or on a compiled plant itself) or starts with
  `plant._solution_plant()`; read on the plant, `influents` is as given and `units` has no derived controller.
- **One record finds every edit**: `solve_cache.plant_inputs`. The copy is made again when it changes, and nothing
  derived is compared or withdrawn. A new program input that is not in `params` or a key goes in it.
  An edit the plant cannot take is refused where the copy is made (`refuse_lost_group_edits`,
  `refuse_deleted_influents`, `refuse_impossible_settings`), so by the solve, `compile` and `to_spec` alike.
- **A unit's limits live in its `__post_init__` alone**: `check_constructible` runs it again for an edited unit
  (`refuse_impossible_settings`) and for a parameter given by name or in a vector (#2046). A fit is bounded by
  the same limits, each setting alone (`check_setting_alone`, which a unit with linked settings overrides).
- **Keep state derived from a setting in private fields read through `derived.derived`**, never set once in
  `__post_init__`. A slot is named `_<what>_memo`: `working_copy._is_library_state` tells it by that from an
  attribute a user added, which compiling copies along.
- **A setting object's private field is not compared** (`derived.settings`): an SBR writes its settling
  model's mask at every use, and comparing it recompiled the plant at every solve.
- **A plain object of a user's class** (a translator) is compared by its public attributes and copied like a
  mutable dataclass (`derived.is_plain_object`).
- **A plant that solves must compile**: a unit that building again would change is copied as it stands
  (`working_copy._build_again`), an attribute a user added is copied along, and an edit that then does nothing
  is warned of, never passed over (`_warn_of_kept_values`). `derived.same_value` counts what it cannot
  compare as different.
- **Every solve runs on the compiled plant**: a function that builds a program or fills a cache starts with
  `plant = plant._solution_plant()`, or its program closes over a plant that can be edited.
- **A plant, its working copy and its compiled plant share their caches** (`_solve_cache`, `_recycle`, `_colored`,
  `_checked_once`) until an edit; `plant_edited` then gives the plant new ones, so read
  `plant._solve_cache` again after a call that may find an edit.
- **A solution holds the compiled plant that solved it**, and a function taking `(plant,
  solution)` starts with `plant = solved_plant(plant, solution)`. What `snapshot` sees changed in place,
  `detach` must copy. A new mutable `Plant` attribute is copied in `working_copy._copy`, or stated to
  be shared, and given to `CompiledPlant.__init__`.
- **The plant's behaviour is functions taking the plant** (`engine.py`, `addressing.py`,
  `stream_reading.py`, the solve modules), bound onto both `Plant` and `CompiledPlant`. A new method that
  does not edit the plant is bound onto both; a test compares the two lists.
- **`CompiledPlant` never changes**: its layout builders and `_settle_inputs` only check that
  (`_refuse_edits`). Its programs, patterns and verdicts are caches and may be dropped, never
  invalidated by an edit.
