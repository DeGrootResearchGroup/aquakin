import aquakin
m=aquakin.load_model("asm1")
print(m)
print([x for x in dir(m) if not x.startswith('_')])
for n,v in zip(m.param_names if hasattr(m,'param_names') else [], m.default_parameters()): print(n,v)
print(m.default_conditions())
print(m.species_index)
print(m.time_unit)
