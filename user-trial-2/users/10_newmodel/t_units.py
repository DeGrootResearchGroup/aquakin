import aquakin,re,warnings
src=open("iron.yaml").read()
def tryit(lab,*reps):
    s=src
    for a,b in reps:
        assert a in s,a; s=s.replace(a,b)
    open("t_tmp.yaml","w").write(s)
    try:
        m=aquakin.load_model_from_file("t_tmp.yaml"); print("##",lab,"| tu",m.time_unit,"|",m.check_units(),"|",aquakin.units_coverage(m))
        return m
    except Exception as e: print("##",lab,"EXC",type(e).__name__,e)
tryit("base OH^1",("OH ** 2","OH"))
tryit("no M_O2",("/ M_O2 ",""))
tryit("M_O2 g",("31998, units: mg/mol","31.998, units: g/mol"))
E2=("exp(-Ea / R_gas * (1 / {T} - 1 / T_ref))","exp(-Ea_R * (1 / {T} - 1 / T_ref))"); P2=("  Ea: {value: 96000, units: J/mol,","  Ea_R: {value: 11546.8, units: K,")
tryit("Ea_R",E2,P2)
tryit("Ea_R, OH^1",E2,P2,("OH ** 2","OH"))
tryit("Ea_R, g/mol",E2,P2,("31998, units: mg/mol","31.998, units: g/mol"))
tryit("Ea_R, atm/min k",E2,P2,("L3/mol3/s","L2/mol2/atm/min"))
tryit("arrhenius",("k * exp(-Ea / R_gas * (1 / {T} - 1 / T_ref))","arrhenius(k, Ea) / arrhenius(1, Ea)"))
tryit("kJ",("J/mol/K","kJ/mol/K"),("units: J/mol,","units: kJ/mol,"))
tryit("L^3 spelling",E2,P2,("L3/mol3/s","L^3/mol^3/s"))
tryit("(mol/L)^-3 s-1",E2,P2,("L3/mol3/s","M-3 s-1"))
