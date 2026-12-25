---
paths:
  - "aquakin/models/parameter_sets/**"
  - "aquakin/schema/parameter_sets.py"
  - "aquakin/core/parameter_set.py"
---

# Rules — published parameter sets (`aquakin/models/parameter_sets/<model>/<set>.yaml`)

The file format is in the docstring of `aquakin/schema/parameter_sets.py`.

- **Only values a paper prints, never ones fitted or averaged here.** A
  reading, a second printed value or a value the paper only implies is a `note`
  on that constant; a plant's own inputs (an inferred influent content) are not
  part of a set.
- **A set is one file beside the models, never a block in a model file**: a
  model's fingerprint is its whole content, so a set inside it would mark every
  saved study of the model out of date.
- **Give a model a set only through `apply_parameter_set`**
  (`schema/parameter_sets.py`), which edits the mapping before validation. A
  value list is not enough: the temperature a value holds at and its factor
  are part of the model, not of the parameter vector.
- List a constant fitted with another rate law under `other_rate_law`, with how
  the law differs; loading the set warns by name.
- A listing of a loaded set's constants says what temperature each holds at: a
  user's own value on top is read at that temperature.
