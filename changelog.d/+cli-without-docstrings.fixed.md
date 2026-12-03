The `aquakin` command line starts under `python -OO`. Before, it failed with
`AttributeError` while building its argument parser, because `-OO` strips the
docstring the parser took its description from.
