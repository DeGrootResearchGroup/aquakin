"""PlantSolution.to_dataframe / to_csv of a unit whose state is not a concentration vector (hydraulic delay, layered clarifier).
RIGHT: the delay's concentration is its outlet stream's (and at steady state the feed's: A=50); the clarifier's layers are solids, not the model's species: state_names() names the entries."""
from gp import *
import pandas as pd; pd.set_option('display.width',200)
print(aquakin.__file__)
p=aquakin.Plant('d',time_unit='d'); p.add_unit(HydraulicDelayUnit('pipe',m,.05,initial_flow=1000.)); p.add_influent('feed',m.influent({'A':50.,'B':1.},Q=1000.),to='pipe.in')
s=p.solve((0.,2.),jnp.array([0.,1.,2.])); print('GOT to_dataframe(units_in_columns=True):'); print(s.to_dataframe('pipe',units_in_columns=True)); print('GOT to_csv:',s.to_csv(unit='pipe')); print('RIGHT A, B in the pipe:',np.asarray(p.stream(s,'pipe.out').C)[-1])
try: s.C_named('pipe','A')
except KeyError as e: print('C_named refuses:',str(e)[:120])
a=aquakin.load_model('asm1'); p=aquakin.Plant('c',time_unit='d')
for mode in ('per_species','lumped_tss'):
    p=aquakin.Plant('c',time_unit='d'); u=TakacsClarifier('cl',a,1000.,4.,underflow_Q=300.,composition_mode=mode); p.add_unit(u); p.add_influent('feed',a.influent({'SI':30.,'SS':5.,'XI':1000.,'XB_H':2000.,'SNH':20.},Q=1000.),to='cl.'+u.input_ports[0])
    s=p.solve((0.,2.),jnp.array([0.,2.])); 
    try: d=s.to_dataframe('cl',units_in_columns=True); print(mode,'GOT last row',dict(d.iloc[-1].round(2)))
    except Exception as e: print(mode,type(e).__name__,str(e)[:200]); continue
    st=p.named_state(s.state[-1])['cl']; print('  RIGHT names',dict(list((k,round(float(v),2)) for k,v in st.items())[:13]),'... SI in the overflow',float(p.stream(s,'cl.overflow').C_named('SI')[-1]))
