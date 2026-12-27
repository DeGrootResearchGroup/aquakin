import aquakin
for n in ("asm1","asm2d","asm2d_tud","asm3","asm3_2step","asm3_2step_anammox","asm3_2step_comammox","asm3_biop","asmn_n2o","adm1","wats_sewer"):
    m=aquakin.load_model(n); c=m.default_concentrations()
    print(n,m.time_unit if hasattr(m,"time_unit") else "",{s:round(float(c[i]),4) for s,i in m.species_index.items() },list(m.default_conditions().fields))
