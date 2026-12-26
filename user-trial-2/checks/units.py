import aquakin,warnings
warnings.simplefilter('always')
s=open('/opt/trial/users/10_newmodel/iron.yaml').read()
for a,b in ((None,None),('units: "L3/mol3/s"','units: "L2/mol2/atm/min"'),('units: "L3/mol3/s"','units: "L3/mol3/min"')):
    f='/opt/trial/hidden/iron_t.yaml'
    with open(f,'w') as h: h.write(s.replace(a,b) if a else s)
    m=aquakin.load_model_from_file(f); print(b,'time',m.time_unit,'check',m.check_units(),'| coverage',str(aquakin.units_coverage(m))[:300])
