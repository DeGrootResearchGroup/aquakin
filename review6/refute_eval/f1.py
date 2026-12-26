"""adm1 in CSTR / MBR / digester. RIGHT methane from the methanogens' own uptake rates in the liquid:
V*[(1-Y_ac) rho_ac + (1-Y_h2) rho_h2] kg COD/d / 4, minus dissolved S_ch4 leaving."""
import warnings, dataclasses; warnings.simplefilter('default')
import aquakin, jax.numpy as jnp, numpy as np, sys
from aquakin.plant import *
from aquakin.plant.mbr import MBRUnit
m=aquakin.load_model('adm1')
iS={s:i for i,s in enumerate(m.species)}
def go(kind,V,Q,par=None):
    p=aquakin.Plant('d',time_unit='d'); c={'T':308.15}
    u={'cstr':lambda:aquakin.CSTRUnit('dig',m,volume=V,input_port_names=['feed'],conditions=c),
       'dig':lambda:ADM1DigesterUnit('dig',m,volume=V,input_port_names=['feed'],conditions=c),
       'mbr':lambda:MBRUnit('dig',m,volume=V,conditions=c,waste_flow=0.5*Q)}[kind]()
    p.add_unit(u)
    p.add_influent('feed',InfluentSeries.constant(m,Q=Q,base='zero',X_ch=10.,X_pr=10.,X_li=5.,X_I=10.,S_cat=0.04,S_IC=0.04,S_IN=0.01),to='dig.feed')
    P=p.default_parameters()
    if par: P=p.parameters(par) if hasattr(p,'parameters') else P
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter('always')
        s=p.solve(t_span=(0,600),t_eval=jnp.array([0.,590,600]),params=P)
        g=p.digester_gas(s)
    pl=p._params_for_unit('dig',P)
    x=np.asarray(s.unit_state('dig'))[-1]
    vg=[i for i,n in enumerate(m.reaction_names) if n]
    cond={'T':jnp.array([308.15])}
    xs=jnp.asarray(x[:m.n_species]); r=np.asarray(m.rates(xs,pl,cond,0))
    S=np.asarray(m.compute_stoich(pl))
    out=dict(ch4=float(g.ch4[-1]),pch4=float(g.p_ch4[-1]),pH2=float(g.p_h2[-1]),pco2=float(g.p_co2[-1]),Q=float(g.Q[-1]))
    print(kind,V,out,'warn',[str(w.message)[:200] for w in W])
    print('   liquid',{k:round(float(x[iS[k]]),5) for k in ('S_ch4','S_ac','S_IC','S_IN','S_h2','X_ac','S_gas_ch4')})
    if r is not None:
        # methane made in liquid by all reactions except the transfer ones (which touch S_gas)
        # stoichiometric coefficient of S_ch4 with transfer excluded
        gi=iS['S_gas_ch4']; make=0
        for j,n in enumerate(m.reaction_names):
            if S[j,iS['S_ch4']]>0: make+=S[j,iS['S_ch4']]*r[j]
        effl=Q*x[iS['S_ch4']]
        print('   RIGHT from methanogen rates: made',make*V/4,'less dissolved',(make*V-effl)/4,'kg CH4/d; COD fed',Q*25/4,'; S_gas leaving in "effluent"',Q*x[gi]/4)
    return p,s
if __name__=='__main__':
    for a in (('dig',1000.,50.),('cstr',1000.,50.),('cstr',3400.,170.),('dig',3400.,170.),('mbr',1000.,50.)):
        try: go(*a)
        except Exception as e: print(a,type(e).__name__,str(e)[:400])
