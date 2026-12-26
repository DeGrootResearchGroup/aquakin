"""For every unit kind and every numeric setting (x1.07): the plant edited in place after it was
used, the plant rebuilt from the edited plant's spec, and a plant built fresh with the changed
setting must have the same initial state, parameters, RHS and streams, bit for bit."""
import sys, copy, warnings, tempfile, os, traceback
sys.path.insert(0,'/home/user/aquakin')
import numpy as np, aquakin
from aquakin.plant import Plant, InfluentSeries, catalog
from aquakin.plant.catalog import build_unit, unit_kind
from tests.catalog_cases import BUILDABLE, MODEL_FILES
warnings.simplefilter('ignore')
EX={
 "cstr":{"aeration":{"kla":100.0}},
 "sbr":{"aeration":None,"waste_flow":None} ,
 "ifas":{"aeration":{"kla":100.0},"diffusivity":1.3e-4,"boundary_diffusivity":2e-4,"detachment_rate":.1,"dynamic_thickness":True,"biofilm_density":1e4,"matrix_diffusivity":1e-6},
 "mbr":{"waste_flow":10.,"aeration":{"kla":100.0},"fouling_rate":1e-3,"fouling_relax":.1},
 "storage":{"level_setpoint":50.,"level_gain":3.,"output_flow":0.,"output_flow_bias":10., "output_flow_max":1e4},
 "delay":{"initial_flow":10.},
 "primary_clarifier":{"t_m":.1,"initial_flow":900.},
 "uv":{"uvt":60.,"uvt_ref":65.,"inlet_density":1e5},
 "chlorine_contact":{"inlet_density":1e5,"decay_rate":1.0,"initial_residual":2.},
}
models={}
def model(n):
    if n not in models:
        models[n]=aquakin.load_model_from_file(MODEL_FILES[n]) if n in MODEL_FILES else aquakin.load_model(n)
    return models[n]
def mk(kind,settings,clock):
    p=Plant("p",time_unit=clock)
    ms={n:model(n) for n in ['asm1','adm1','plantwide_core']}
    u=build_unit(kind,"u",settings,models=ms,clock=clock)
    p.add_unit(u)
    for k,port in enumerate(list(getattr(u,'input_ports',None) or p.units[list(p.units)[0]].input_ports)):
        m=getattr(u,'model',None) or model('asm1')
        rng=np.random.default_rng(k)
        d=np.asarray(m.default_concentrations())
        p.add_influent(f"f{k}",InfluentSeries.constant(m,dict(zip(m.species,map(float,d*(.7+rng.random(d.size))))),Q=(1000.+100*k)/(24. if clock=='h' else 1),T=290.+k),to=f"u.{port}")
    return p
def reading(p,y=None):
    y0=np.asarray(p.initial_state())
    y=y0*(1+.3*np.sin(np.arange(y0.size))) + 1e-3
    pr=np.asarray(p.default_parameters())
    t=0.03
    d=np.asarray(p.derivative(y,t=t)) if y.size else y
    o=p.outputs_at(t,y) if hasattr(p,'outputs_at') else {}
    out=[]
    for k in sorted(o,key=str):
        s=o[k]
        out+= [float(s.Q),*np.asarray(s.C).tolist(),*[float(v) for _,v in sorted(s.scalars.items())]]
    return y0,pr,d,np.array(out)
def same(a,b): return [n for n,x,y in zip(['y0','params','rhs','streams'],a,b) if x.shape!=y.shape or not np.array_equal(x,y,equal_nan=True)]
bad=0
kinds=sys.argv[1:] or [k for k in BUILDABLE if k not in('influent','pi_controller','expression_controller','sensor','recorded_signal')]
import inspect
for kind in kinds:
  for clock in ('d','h'):
    base={**BUILDABLE[kind],**EX.get(kind,{})}
    try: p0=mk(kind,base,clock); r0=reading(p0)
    except Exception as e: print(kind,clock,'BASE FAIL',type(e).__name__,str(e)[:200]); continue
    q=Plant.from_spec(p0.to_spec()); s=same(r0,reading(q))
    if s: print(kind,clock,'BASE roundtrip',s); bad+=1
    full=q.to_spec()['units']['u']
    for st in unit_kind(kind).settings:
        v=full.get(st.name)
        if st.type not in('number','integer','boolean','scheduled_number') or v is None or isinstance(v,str): continue
        new = (not v) if st.type=='boolean' else v+1 if st.type=='integer' else float(v)*1.07 if v else 0.05
        try: fresh=mk(kind,{**base,st.name:new},clock); rf=reading(fresh)
        except Exception as e: print('  ',kind,clock,st.name,'fresh refused',str(e)[:100]); continue
        ed=mk(kind,base,clock); reading(ed)
        tgt=ed._unit_groups['u'].group if 'u' in ed._unit_groups else ed.units['u']
        try: setattr(tgt,st.name,new); re=reading(ed)
        except Exception as e: print('  ',kind,clock,st.name,'edit refused',type(e).__name__,str(e)[:100]); continue
        s=same(rf,re); 
        if s: print(kind,clock,st.name,'EDIT != FRESH',s); bad+=1
        try: rt=reading(Plant.from_spec(ed.to_spec()))
        except Exception as e: print('  ',kind,clock,st.name,'edited spec refused',str(e)[:150]); continue
        s=same(re,rt)
        if s: print(kind,clock,st.name,'EDIT != SPEC of edit',s); bad+=1
        if not same(r0,rf): print('  ',kind,clock,st.name,'no effect on RHS/streams')
print('GOT mismatches',bad,'RIGHT 0')
