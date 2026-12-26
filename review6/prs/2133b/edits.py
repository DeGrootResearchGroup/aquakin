"""Ordinary edits between two solves. For each: refused? moved the derivative? equal after save and reopen? equal to main (dump)?"""
import warnings,numpy as np,jax.numpy as jnp,aquakin,tempfile,sys,dataclasses,time
from pathlib import Path
from aquakin.plant import *
from aquakin.plant.bsm import *
warnings.simplefilter('ignore'); print(aquakin.__file__); a=aquakin.load_model('asm1'); D=Path(tempfile.mkdtemp()); which=sys.argv[1]; tag=Path(aquakin.__file__).parent.parent.name
FEED={"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,"SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}
rep=dataclasses.replace
def resp(p,seed=0):
    y=p.initial_state(); m=y*jnp.linspace(.7,1.3,y.shape[0])+.01
    return [np.asarray(v) for v in (y,p.default_parameters(),p.derivative(m,t=0.),p.derivative(m,t=.3))]
same=lambda A,B:all(x.shape==z.shape and np.array_equal(x,z) for x,z in zip(A,B))
near=lambda A,B:all(x.shape==z.shape and np.allclose(x,z,rtol=1e-12,atol=1e-12) for x,z in zip(A,B))
if which in('bsm1','bsm1c','bsm1h'):
    def mk():
        p=(build_bsm1 if which!='bsm1c' else build_bsm1_closed_loop)(a); p.add_influent('feed',a.influent(FEED,Q=18446.)); return p
elif which=='zoned':
    def mk():
        p=Plant('w',time_unit='d'); p.add_unit(ActivatedSludgeTank('basin',a,zones=[TankZone('anox',500.),TankZone('aer1',800.,aerated=True),TankZone('aer2',900.,aerated=True,do_setpoint=2.)],conditions={'T':293.15},aeration=Aeration(kla=120.,alpha=.7),internal_recycle=4000.)); p.add_influent('feed',a.influent(FEED,Q=2000.),to='basin.in'); return p
elif which=='bsm2':
    def mk():
        ad=aquakin.load_model('adm1'); p=build_bsm2(a,ad); p.add_influent('feed',a.influent(FEED,Q=20000.)); return p
def S(u,**k): return lambda p:[setattr(p.units[u],n,(v(getattr(p.units[u],n)) if callable(v) else v)) for n,v in k.items()]
def IN(u,f,key,v): return lambda p:getattr(p.units[u],f).__setitem__(key,v)
E={'set_temperature 10':lambda p:p.set_temperature(10.),'influent Q':lambda p:setattr(list(p.influents.values())[0],'Q',1.5*list(p.influents.values())[0].Q),'influent C':lambda p:setattr(list(p.influents.values())[0],'C',1.2*list(p.influents.values())[0].C)}
p=mk(); us=p.units; print(which,{k:type(v).__name__ for k,v in us.items()})
for n,u in list(us.items()):
    t=type(u).__name__
    if t=='CSTRUnit':
        E[f'{n} volume']=S(n,volume=lambda v:.7*v); E[f'{n} T in place']=(lambda n:lambda p:p.units[n].conditions.__setitem__('T',285.15))(n)
        if u.aeration is not None:
            if u.aeration.kla is not None: E[f'{n} kla']=S(n,aeration=lambda x:rep(x,kla=77.))
            if u.aeration.do_setpoint is not None: E[f'{n} do_setpoint']=S(n,aeration=lambda x:rep(x,do_setpoint=1.3)); E[f'{n} to kla']=S(n,aeration=lambda x:Aeration(kla=66.))
            E[f'{n} alpha']=S(n,aeration=lambda x:rep(x,alpha=.55)); E[f'{n} to DO loop']=S(n,aeration=lambda x:Aeration(do_setpoint=1.7)); E[f'{n} aeration off']=S(n,aeration=None)
        else: E[f'{n} aeration on']=S(n,aeration=Aeration(kla=50.))
    if t=='SetpointSplitter': E[f'{n} flows']=S(n,output_port_flows=lambda d:{k:(1.3*v if isinstance(v,float) else v) for k,v in d.items()}); E[f'{n} flows in place']=lambda p,n=n:p.units[n].output_port_flows.update({k:.6*v for k,v in p.units[n].output_port_flows.items() if isinstance(v,float)})
    if t=='TakacsClarifier':
        E|={f'{n} area':S(n,area=1200.),f'{n} height':S(n,height=3.),f'{n} feed_layer':S(n,feed_layer=3),f'{n} n_layers':S(n,n_layers=7),f'{n} tss_factors':S(n,tss_factors=lambda d:{k:.6 for k in d}),f'{n} tss in place':lambda p,n=n:p.units[n].tss_factors.update({k:.5 for k in p.units[n].tss_factors}),
            f'{n} X_threshold':S(n,settling_params=lambda d:{**d,'X_threshold':500.}),f'{n} v0 in place':lambda p,n=n:p.units[n].settling_params.__setitem__('v0',300.),f'{n} interface_flux':S(n,interface_flux='takacs'),f'{n} interface+X_thr':lambda p,n=n:(setattr(p.units[n],'interface_flux','takacs'),p.units[n].settling_params.__setitem__('X_threshold',50.)),f'{n} underflow':lambda p,n=n:setattr(p.units[n],'underflow_Q',.8*p.units[n].underflow_Q) if isinstance(p.units[n].underflow_Q,float) else None}
    if t=='PIController' and n not in p._derived_units: E[f'{n} setpoint']=S(n,setpoint=lambda v:1.4*v); E[f'{n} Kp']=S(n,Kp=lambda v:1.4*v)
    if t in('IdealClarifier','PrimaryClarifier','ADM1Digester','CSTRUnit','DewateringUnit','ThickenerUnit') and hasattr(u,'volume') and t!='CSTRUnit': E[f'{n} volume']=S(n,volume=lambda v:.7*v)
if which=='zoned':
    E['shared alpha']=lambda p:[setattr(p.units[f'basin_{z}'],'aeration',rep(p.units[f'basin_{z}'].aeration,alpha=.5)) for z in ('aer1','aer2')]
    E['every zone T in place']=lambda p:[p.units[f'basin_{z}'].conditions.__setitem__('T',284.) for z in ('anox','aer1','aer2')]
    E['recycle expression']=S('basin_recycle',output_port_flows={'internal_recycle':'4000+1000*sin(t)'})
base=resp(p); dump={'base':base}; L=[]
only=sys.argv[2:]
for n,e in E.items():
    if only and not any(o in n for o in only): continue
    r=''; q=mk(); 
    try: resp(q); q._structure_changed if 0 else None; e(q); x=resp(q); dump[n]=x; r='same as unedited' if same(x,base) else 'moved'
    except Exception as ex: r=f'REFUSED/{type(ex).__name__} {str(ex)[:170]}'; dump[n]=None
    try:
        f=D/'f.yaml'; q.to_spec(f); z=Plant.from_spec(f); o=resp(z); s='reopen same' if same(o,x) else 'reopen near' if near(o,x) else 'reopen DIFFERS'
    except Exception as ex: s=f'save {type(ex).__name__} {str(ex)[:170]}'
    L.append((n,r,s)); print(f'{n:34} {r:18} | {s}',flush=True)
np.save(f'd_{which}_{tag}',dump,allow_pickle=True)
