import sys,warnings,numpy as np,aquakin,time
print('FILE',aquakin.__file__)
from aquakin.plant.bsm import build_bsm1,build_bsm1_closed_loop,evaluate_bsm1,load_bsm1_influent,bsm1_warm_start
from aquakin.plant import evaluate_plant
new='v060' not in aquakin.__file__
model=aquakin.load_model('asm1')
P=model.default_parameters() if new else None
FEED={"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,"SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}
def show(k,v): print(k,' '.join(f'{x:.6g}' for x in np.atleast_1d(np.asarray(v,float))),flush=True)
def run(tag,b,**kw):
    t=time.time()
    pl=b(model,**kw); pl.add_influent('feed',model.influent(FEED,Q=18446.0))
    try:
        ss=pl.run_to_steady_state(P,**({'criterion':'norm'} if new else {}))
        eff=pl.stream(ss.solution,'effluent')
        show(tag+' ss',eff.C[-1]); 
        d=pl.steady_state(P); show(tag+' steady_state',d.state[:13])
        sol=pl.solve(t_span=(0.,1.),t_eval=np.linspace(0,1,11),params=P,y0=bsm1_warm_start(pl))
        show(tag+' dyn',pl.stream(sol,'effluent').C[-1])
        e=evaluate_bsm1(pl,sol,P); show(tag+' eval',[e.eqi,e.oci,e.aeration_energy,e.pumping_energy,e.sludge_production,e.mixing_energy,*e.effluent.values()])
        if new:
            e=evaluate_bsm1(pl,sol); show(tag+' eval noparam',[e.eqi,e.oci])
        ev=evaluate_plant(pl,sol,P); print(tag,'EP',ev.effluent,ev.energy,ev.indices)
    except Exception as x: print(tag,'EXC',type(x).__name__,str(x)[:400],flush=True)
    print(tag,'time',round(time.time()-t))
if len(sys.argv)<2: run('open',build_bsm1); run('closed',build_bsm1_closed_loop)
else: run('ideal',build_bsm1,use_takacs=False); run('bench',build_bsm1_closed_loop,sensors='benchmark')
