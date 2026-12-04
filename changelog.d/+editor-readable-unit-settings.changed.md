The flowsheet editor's unit form names settings in words ("DO setpoint",
"Number of layers", "kLa signal") instead of their Python names, and its choices
read the same way. Settings most plants leave at their defaults, such as port
names and correction factors, are folded into a "More settings" group. When a
unit is switched to another model, the form offers to move the units wired to it
without a translator to that model in one step, which Undo reverses. A spec
error no longer starts with a Python exception's class name.
