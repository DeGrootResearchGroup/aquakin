"""BSM2, 3 days of a dynamic feed (daily cycle), saved every 5 min: N and COD balances by hand from saved states and stream flows.
RIGHT: N2 = N in - N out - dN must equal the denitrification rate integrated by hand (ASM1 rho2) plus nitrate entering the digester interface;
COD (with O2=-1, NO3=-64/14, N2=-24/14): in - out - dCOD - O2 transferred + 1.714 N2 = methane leaving, against digester_gas and the headspace law."""
import time,pickle
import numpy as np, jax.numpy as jnp, aquakin
from aquakin.plant import InfluentExpression
from aquakin.plant.bsm import *
print(aquakin.__file__)
a=bsm2_asm1_model(); d=aquakin.load_model('adm1'); q0=bsm2_parameters(a,d); D=3.
p=build_bsm2(a,d,do_control=False); q=None; c=bsm2_constant_influent(a); s0=c.at(0.); C0=dict(zip(a.species,map(float,s0.C))); T0=float(s0.scalars['T']) if 'T' in s0.scalars else None
comp={k:(v if k not in('SNH','SS','XS') else f"{v}*(1+0.3*sin(2*pi*t))") for k,v in C0.items() if v}
F=InfluentExpression(a,Q=f"{float(s0.Q)}*(1+0.25*sin(2*pi*t-0.4))",composition=comp,**({} if T0 is None else {'T':T0})); p.add_influent('feed',F); q=p._coerce_params(q0)
print({n:type(u).__name__ for n,u in p.units.items()}, 'T0',T0); print({n:(u.aeration.kla,u.aeration.do_sat,u.aeration.temperature_correction) for n,u in p.units.items() if getattr(u,'aeration',None)})
t=np.linspace(0,D,865); w=time.time(); s=p.solve((0.,D),jnp.asarray(t),params=q,y0=bsm2_warm_start(p),rtol=1e-6,atol=1e-4,integrator=aquakin.IntegratorConfig(max_steps=500_000)); print('solve',round(time.time()-w))
A=lambda n: float(q[p.parameter_names().index('asm1.'+n)]) if 'asm1.'+n in p.parameter_names() else float(q[[i for i,x in enumerate(p.parameter_names()) if x.endswith('.'+n)][0]])
Nc={'SNO':1.,'SNH':1.,'SND':1.,'XND':1.,'XB_H':A('i_XB'),'XB_A':A('i_XB'),'XP':A('i_XP'),'XI':A('i_XP')}
Cc={**{k:1. for k in('SI','SS','XI','XS','XB_H','XB_A','XP')},'SO':-1.,'SNO':-64/14}
def vec(m,w): return np.array([w.get(x,0.) for x in m.species])
comp_d=d.composition(); f=lambda x:1000. ; ND=np.array([comp_d.get(x,{}).get('N',0.)*1000 for x in d.species]); CD=np.array([comp_d.get(x,{}).get('COD',0.)*1000 for x in d.species])
Z={'N':(vec(a,Nc),ND),'C':(vec(a,Cc),CD)}
Iq=np.array([float(F.at(x).Q) for x in t]); IC=np.array([np.asarray(F.at(x).C) for x in t]); I=lambda y: np.trapezoid(y,t)
out={}; mb=p.mass_balance(s,params=q); print(mb); print('outlets',mb.effluent_ports)
streams={n:p.stream(s,n,q) for n in mb.effluent_ports}
import collections
for k in 'NC':
    inflow=I(Iq*(IC@Z[k][0])); o=sum(I(np.asarray(x.Q)*(np.asarray(x.C)@Z[k][0 if x.model.name==a.name else 1])) for x in streams.values()); dI=0.
    for n,u in p.units.items():
        st,sz=p._state_layout[n]
        if not sz: continue
        y=np.asarray(s.state)[[0,-1],st:st+sz]; m=u.model; z=Z[k][0 if m.name==a.name else 1]
        ty=type(u).__name__
        if ty in('CSTRUnit','StorageTank'):
            V=y[:,m.n_species] if ty=='StorageTank' else np.full(2,u.volume); g=V*(y[:,:m.n_species]@z)
        elif ty=='ADM1DigesterUnit':
            liq=np.array([not x.startswith('S_gas') for x in d.species]); Vg=getattr(u,'V_gas',300.); Vl=getattr(u,'V_liq',3400.); g=y[:,:m.n_species]@(z*np.where(liq,Vl,Vg)); vv=(Vl,Vg)
        else:
            inv=[c_ for c_ in [mb.components['N' if k=='N' else 'COD'].accumulation_by_unit.get(n)]]; g=np.array([0.,inv[0] or 0.]); print('   from aquakin:',n,ty,g[1])
        dI+=g[1]-g[0]
    if k=='C': cd=p.units['external_carbon']; dose=float(q[p.parameter_names().index('external_carbon.flow')])*4e5*D; print('dosed carbon',dose); inflow+=dose
    out[k]=(inflow,o,dI); print(k,'in',inflow,'out',o,'dInv',dI,'in-out-d',inflow-o-dI)
N2=out['N'][0]-out['N'][1]-out['N'][2]
# hand denitrification and oxygen transfer
Tk=T0; dn=0.; O2=0.; ix=a.species_index
for n,u in p.units.items():
    if type(u).__name__!='CSTRUnit' or u.model.name!=a.name: continue
    y=np.asarray(s.unit_state(n)); TT=np.full(len(t),288.15); SAT=lambda T: .9997743214*8/10.5*56.12*np.exp(-66.7354+87.4755/(T/100)+24.4526*np.log(T/100)); cor=u.aeration is not None and u.aeration.temperature_correction; print(n,'T',TT[0],'sat',SAT(TT[0])); g=lambda x: y[:,ix[x]]; 
    r2=A('muH')*g('SS')/(A('KS')+g('SS'))*A('KOH')/(A('KOH')+g('SO'))*g('SNO')/(A('KNO')+g('SNO'))*A('etag')*g('XB_H') *1.059224**(TT-288.15)
    dn+=I(r2)*(1-A('Y_H'))/(2.86*A('Y_H'))*u.volume
    if u.aeration is not None: O2+=I(u.aeration.kla*(1.024**(TT-288.15) if cor else 1.)*(u.aeration.do_sat*(SAT(TT)/SAT(288.15) if cor else 1.)-g('SO')))*u.volume
print('N2 from the balance',N2,'denitrification by hand',dn,'aquakin gas N',mb.components['N'].gas)
ch4=out['C'][0]-out['C'][1]-out['C'][2]-O2+24/14*N2
gas=p.digester_gas(s,q); print('O2 by hand',O2,'aquakin',mb.gas_detail.get('aeration_O2')); print('CH4+H2 COD left over from the balance',ch4,'digester_gas CH4 x4',I(np.asarray(gas.ch4))*4000)
