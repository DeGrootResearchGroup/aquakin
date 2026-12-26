import sys;sys.path.insert(0,'old/examples')
import aquakin,ifas_vs_cstr as I
from aquakin.plant import *
net=aquakin.load_model('asm1')
def mk(k):
    a=Aeration(kla=600.)
    return CSTRUnit("r",net,volume=1000.,input_port_names=["in"],conditions={"T":293.15},aeration=a) if k=='c' else IFASUnit("r",net,volume=1000.,input_port_names=["in"],specific_surface_area=500.,fill_fraction=.4,biofilm_thickness=5e-4,n_layers=4,conditions={"T":293.15},aeration=a,biofilm_initial=net.concentrations({"XB_H":3000.,"XB_A":150.}))
for k in 'ci':
    for c in('norm','scaled_residual'):
        p=I._single_tank_plant(mk(k),net);r=p.run_to_steady_state(criterion=c);print(k,c,r.time,p.stream(r.solution,'r.out').final_named(['SS','SNH']),r.converged)
    s=p.solve(t_span=(0.,1000.));print(k,'1000 d',p.stream(s,'r.out').final_named(['SS','SNH']))
