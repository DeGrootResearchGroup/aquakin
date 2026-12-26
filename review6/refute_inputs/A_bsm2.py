"""BSM2 (open loop) with a one-inlet adm1 mixer between digester and dewatering; RIGHT = BSM2 without it."""
from lib import *
import dataclasses,time
warnings.simplefilter('ignore')
from aquakin.plant.bsm.bsm2 import build_bsm2,bsm2_asm1_model,bsm2_constant_influent,bsm2_parameters
def go(mix):
    am=bsm2_asm1_model(); p=build_bsm2(asm1_model=am); p.add_influent("feed",bsm2_constant_influent(am),to="front_mix.fresh")
    if mix:
        dm=p.units['digester'].model; p.add_unit(MixerUnit('post',['in'],dm)); 
        for k,c in enumerate(p.connections):
            if c.from_unit=='digester': 
                p.connections[k]=dataclasses.replace(c,from_unit='post',from_port='out')
        p.connect('digester','post')
    t=time.time(); ss=p.steady_state(); o=p.outputs_at(0.,ss.state);
    print('mixer',mix,'conv',bool(ss.converged),round(time.time()-t),'s')
    for k,v in o.items():
        if len(np.asarray(v.C))==am.n_species and any(s in str(k) for s in ('dewatering','effluent','tank5','front_mix')): print('  ',k,f"Q {float(v.Q):.1f} SALK {float(v.C[am.species_index['SALK']]):.4f} SNH {float(v.C[am.species_index['SNH']]):.4f} T {float(v.scalars.get('T',np.nan)):.3f}")
go(0); go(1)
