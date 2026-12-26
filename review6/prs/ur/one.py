from units import *
D=shipped_model_data(name); m0=compiled(D); x=figures(plant(m0,m0,m0,m0,'d'),'d'); print({k:v for k,v in list(x['units'].items())[:12]}); print(len(x))
