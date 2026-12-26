import aquakin
m=aquakin.load_model_from_file("iron.yaml")
print(m.summary()); print(m.petersen_matrix().to_markdown(values=True))
print("units",m.check_units()); print("cons",m.check_conservation()); print(aquakin.units_coverage(m))
r=aquakin.BatchReactor(m,m.default_conditions())
s=r.solve(m.default_concentrations(),t_span=(0,60),time_unit="min")
print(s.final_named())
