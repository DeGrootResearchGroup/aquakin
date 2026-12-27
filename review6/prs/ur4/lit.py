from aquakin.plant.performance import _load_unit
for u in ('g/m³','mg/L','g/L','mg/l','ug/L','µg/L','gCOD/L','mg N/L','mgN/L','mg_COD/L','mol/L','mmol/L','kg/m³','mg/m³','mol/m³','g_N/m³','','1/d','g','mg/kg','CFU/100mL','g/dm³','m³/d','-'):
    try: print(repr(u),_load_unit(u,'h'),_load_unit(u,'d'))
    except Exception as e: print(repr(u),type(e).__name__,e)
