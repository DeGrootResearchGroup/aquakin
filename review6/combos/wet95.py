"""python wet.py <out.pkl> <bsm2|bsm2_bypass|bsm1|bsm1cl> <rain|storm> <as_is|both_old|bsm_set|textbook>: 14 d of the shipped wet-weather file, scored on days 7-14, on either version.
Variants: both_old = checkout with adm1's 0.6.0 decay stoichiometry (#1465) and pKa_IN (#1881); bsm_set / textbook = BSM1 at an explicit asm1 parameter set.
HAND: water balance at every save; COD and N balances over days 7-14 from saved states and streams (trapezoid, 15 min): dCOD = in - out - O2 transferred - biogas + 12/7 N2-N, N2 from the N balance,
ThOD of nitrate -64/14, blanket solids 0.75 g TSS/g COD."""
import sys,os,pickle,time,warnings; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *; from aquakin.plant.bsm import *; from dump import flat; import jax
out,kind,prof,var=sys.argv[1:5]; H=os.path.dirname(os.path.abspath(__file__)); print(aquakin.__file__,kind,prof,var,flush=True); R={}
TE=jnp.linspace(0,14,1345); I=aquakin.IntegratorConfig(max_steps=500_000)
two=kind.startswith('bsm2')
if two:
    a=mod('adm1') if var=='as_is' else aquakin.load_model_from_file(H+'/adm1_both_old.yaml'); m=bsm2_asm1_model(); kw=dict(bypass=InfluentBypass()) if 'bypass' in kind else {}
    p=build_bsm2(m,a,do_control=True,**kw); p.add_influent('feed',load_bsm2_influent(prof,m)); q=bsm2_parameters(m,a); y=bsm2_warm_start(p)
    if var=='both_old': q=q.at[p.parameter_index('adm1.pKa_IN')].set(8.955)
else:
    m=mod('asm1'); p=(build_bsm1_closed_loop if kind=='bsm1cl' else build_bsm1)(m); p.add_influent('feed',load_bsm1_influent(prof,m),to=p.influent_endpoint); q=p.default_parameters(); y=bsm1_warm_start(p)
    if var=='textbook': q=p.parameter_values({f'asm1.{k}':v for k,v in zip(m.parameters,m.default_parameters())})
    if var=='bsm_set':
        from aquakin.plant.bsm.bsm2 import BSM2_ASM1_PARAMETERS as B; q=p.parameter_values({f'asm1.{k}':v for k,v in B.items()})
t0=time.time(); s=p.solve((0.,14.),TE,params=q,y0=y,integrator=I); print('solve',round(time.time()-t0),flush=True)
t=np.asarray(s.t); w=t>=7-1e-9; tw=t[w]; ta=lambda v:np.trapezoid(np.asarray(v)[w],tw)/7; x=m.species_index
import dataclasses; sw=dataclasses.replace(s,t=s.t[w],state=s.state[w])
R['state']=s.state; R['bev']=(evaluate_bsm2 if two else evaluate_bsm1)(p,sw,q)
LIM=(('SNH',4.),('TN',18.),('COD',100.),('BOD',10.),('TSS',30.))
try: ev=p.evaluate(s,q,settings=aquakin.EvaluationSettings(window=(7.,14.),limits=tuple(aquakin.Limit('effluent',c,v,basis='time_above',allowed=.05) for c,v in LIM))); R['ev']=ev; R['lim']={r.limit.channel:r.value for r in ev.compliance}
except Exception as e: R['ev']=repr(e)[:200]
from aquakin.plant.solids_held import solids_held as _sh; _h=np.asarray(_sh(p,sw,q)); print("SLUDGE", R["bev"].sludge_production, "change", R["bev"].sludge_storage_change, "OCI", R["bev"].oci, "held", _h[0]/1e3, _h[-1]/1e3, flush=True); sys.exit()
if two: g=p.digester_gas(s,q); R['gas']=g
S={k:p.stream(s,k,q) for k in p.list_streams()}; e=S['effluent']; C=np.asarray(e.C); Q=np.asarray(e.Q); c=lambda s_,n:np.asarray(s_.C)[:,x[n]]
R['eff']=e
part=('XI','XS','XB_H','XB_A','XP'); COD=lambda s_:sum(c(s_,n) for n in part+('SI','SS')); TSS=lambda s_:.75*sum(c(s_,n) for n in part)
P=dict(zip([n.split('.')[-1] for n in p.parameter_names() if n.startswith('asm1')],np.asarray(q))) ; ixb,ixp=P['i_XB'],P['i_XP']
Nc={'SNO':1.,'SNH':1.,'SND':1.,'XND':1.,'XB_H':ixb,'XB_A':ixb,'XP':ixp,'XI':ixp}; TN=lambda s_:sum(v*c(s_,n) for n,v in Nc.items()); BOD=lambda s_:.25*(c(s_,'SS')+c(s_,'XS')+(1-P['f_P'])*(c(s_,'XB_H')+c(s_,'XB_A')))
F={'SNH':c(e,'SNH'),'SNO':c(e,'SNO'),'TN':TN(e),'COD':COD(e),'TSS':TSS(e),'BOD':BOD(e)}
R['hand']={**{k+'_mean':ta(Q*v)/ta(Q) for k,v in F.items()},**{k+'_max':float(v[w].max()) for k,v in F.items()},**{k+'_pct_over':100*ta((F[k]>l).astype(float)) for k,l in LIM}}
# water
fe=p.influents['feed']; Qi=np.interp(t,np.asarray(fe.t),np.asarray(fe.Q)); Ci=np.stack([np.interp(t,np.asarray(fe.t),np.asarray(fe.C)[:,j]) for j in range(len(m.species))],1)
wst=p.stream(s,'dewatering.underflow' if two else 'underflow_split.waste',q); dose=[u for u in p.units.values() if isinstance(u,DosingUnit)]; Qd=sum(float(u.flow) for u in dose)
R['water']={'max|in-out|':float(np.abs(Qi+Qd-Q-np.asarray(wst.Q)).max()),'dose':Qd,'in m3':7*ta(Qi)}
if 'bypass' in kind:
    b=p.stream(s,'bypass_split.bypass',q); R['water']['max|bypass-hand|']=float(np.abs(np.asarray(b.Q)-np.maximum(Qi-60000,0)).max()); R['water']['bypassed m3']=7*ta(b.Q); R['water']['hours']=168*ta((np.asarray(b.Q)>0).astype(float))
# COD, N by hand
con=lambda f:np.array([f.get(n,0.) for n in m.species]); vC=con({**{n:1. for n in part+('SI','SS')},'SO':-1.,'SNO':-64/14}); vN=con(Nc); ed=lambda v:v[w][-1]-v[w][0]
inC=ta(Qi*(Ci@vC))*7+sum(float(u.flow)*float(np.asarray(u.reagent.composition)@vC)*7 for u in dose); inN=ta(Qi*(Ci@vN))*7
outC=7*(ta(Q*(C@vC))+ta(np.asarray(wst.Q)*(np.asarray(wst.C)@vC))); outN=7*(ta(Q*(C@vN))+ta(np.asarray(wst.Q)*(np.asarray(wst.C)@vN)))
aC=aN=otr=biog=0.; from aquakin.plant.aeration_history import kla_history
tanks=[f'tank{i}' for i in range(1,6)]; k=np.asarray(kla_history(p,s,q,tanks)); inv={}
NN={'S_aa':.007,'X_pr':.007,'X_c':.0376/14,'S_I':.06/14,'X_I':.06/14,'S_IN':1.,**{f'X_{b}':.08/14 for b in('su','aa','fa','c4','pro','ac','h2')}}
for u,names in p.state_names().items():
    if not len(names): continue
    st=np.asarray(s.unit_state(u)); un=p.units[u]
    if u in tanks or u=='primary':
        i=[list(names).index(n) for n in m.species] if set(m.species)<=set(names) else None
        if i is None: inv[u]='skipped'; continue
        V=un.volume; aC+=V*ed(st[:,i]@vC); aN+=V*ed(st[:,i]@vN); inv[u]=V*ed(st[:,i]@vC)
        if u in tanks: j=tanks.index(u); otr+=7*V*ta(k[:,j]*(8-st[:,i[x['SO']]]))
    elif any('layer' in n for n in names):
        V=un.area*un.height/un.n_layers; t5=np.asarray(s.unit_state('tank5')); r5=(sum(Nc.get(n,0.)*t5[:,x[n]] for n in part+('XND',)))/sum(t5[:,x[n]] for n in part); d=0
        for j,n in enumerate(names):
            sp=n.split('.',1)[1]
            if sp=='TSS': d+=V*ed(st[:,j])/.75; aN+=V*ed(st[:,j]/.75*r5)
            else: d+=V*ed(st[:,j])*vC[x[sp]]; aN+=V*ed(st[:,j])*vN[x[sp]]
        inv[u]=d; aC+=d
    elif 'S_ac' in names or any(n.endswith('S_ac') for n in names):
        d=0
        for j,n in enumerate(names):
            v=300. if 'gas' in n else un.volume
            if n not in('S_IC','S_IN','S_cat','S_an','S_gas_co2') and (n.startswith('X_') or n in('S_su','S_aa','S_fa','S_va','S_bu','S_pro','S_ac','S_h2','S_ch4','S_I','S_gas_h2','S_gas_ch4')): d+=1000*v*ed(st[:,j])
            if n in NN: aN+=14000*v*NN[n]*ed(st[:,j])
        inv[u]=d; aC+=d; biog=7*ta(np.asarray(g.ch4))*1000*4+7*0; R['h2']=7*ta(np.asarray(g.p_h2))
    else: inv[u]=('other',list(names)[:3],len(names))
N2=inN-outN-aN; imb=inC-outC-otr-biog+12/7*N2-aC
R['cod']=dict(inp=inC,out=outC,otr=otr,biogas=biog,n2=N2,acc=aC,imbalance=imb,rel=imb/inC)
print('inventory',inv); print('hand',{a:round(b,5) for a,b in R['hand'].items()}); print('water',R['water']); print('COD',R['cod']); print('lim',R.get('lim')); b=R['bev']; print('EQI',b.eqi,'OCI',b.oci,'sludge',b.sludge_production,'AE',b.aeration_energy,'SRT',R['age'].SRT); two and print('CH4',b.methane_production,'heat',b.heating_energy)
SF={}; [flat(v,k_,SF) for k_,v in R.items()]; pickle.dump([(kind,prof,None,SF,'',[])],open(out,'wb'))
