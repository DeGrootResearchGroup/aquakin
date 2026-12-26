"""size_activated_sludge against the textbook (V=Q*HRT; Qw=V/SRT; Qw=V/(SRT*Xr/X), Xr/X=(Q+R)/(R+Qw) for a full-capture clarifier: Metcalf & Eddy) and against the solved plant built from it.
RIGHT SRT = V*X/(Qw*Xw), X from the saved state, by hand. characterize_influent: COD, TKN, SALK re-added by hand from the model's composition."""
import sys; sys.path.insert(0,'/tmp/claude-0/s/258095737608/scratchpad/r6/combos')
from plants import *
m=mod('asm1'); Q=5000.; print(aquakin.__file__)
from aquakin.plant.characterize import fractionate
I=characterize_influent(m,flow=Q,total_cod=420.,tkn=40.,ammonia=26.,alkalinity=300.,T=288.15); st=I.at(0.); c=dict(zip(m.species,map(float,st.C))); print({k:round(v,3) for k,v in c.items() if v})
cod=420; sc=.405*cod; s=.202*cod; su=.118*sc; H=dict(SI=su,SS=s-su,XI=.2*(sc-s)+.14*cod,XS=.8*(sc-s)+cod-sc-.14*cod-.05*cod-.01*cod,XB_H=.05*cod,XP=.01*cod,SNH=26,SND=.04*(s-su),SALK=6.0)
print('hand',{k:round(v,3) for k,v in H.items()},'Q',float(st.Q)); d=m.default_parameters(); par=lambda n: float(d[m.param_index[n]]); print('TKN from states',c['SNH']+c['SND']+c['XND']+par('i_XB')*(c['XB_H']+c['XB_A'])+par('i_XP')*(c['XP']+c['XI']),'should be 40; COD',sum(c[k] for k in('SI','SS','XI','XS','XB_H','XB_A','XP')))
def plant(z,wf):
    p=aquakin.Plant('z',time_unit='d'); n=len(z.tank_volumes)
    for i,v in enumerate(z.tank_volumes): p.add_unit(aquakin.CSTRUnit(f'a{i}',m,v,['feed','ras'] if i==0 else ['in'],conditions={'T':288.15},aeration=aquakin.Aeration(do_setpoint=2.)))
    for i in range(n-1): p.connect(f'a{i}',f'a{i+1}')
    p.add_influent('feed',I,to='a0.feed'); last=f'a{n-1}'
    if wf=='mixed_liquor':
        p.add_unit(SetpointSplitter('ws',m,{'waste':z.wastage_flow},remainder_port='out')); p.add_unit(IdealClarifier('clar',m,underflow_Q=z.ras_flow)); p.connect(last,'ws'); p.connect('ws.out','clar'); p.connect('clar.underflow','a0.ras'); p.register_stream('wastage','ws.waste')
    else:
        p.add_unit(IdealClarifier('clar',m,underflow_Q=z.ras_flow+z.wastage_flow)); p.add_unit(SetpointSplitter('ws',m,{'ras':z.ras_flow},remainder_port='waste')); p.connect(last,'clar'); p.connect('clar.underflow','ws'); p.connect('ws.ras','a0.ras'); p.register_stream('wastage','ws.waste')
    p.register_stream('effluent','clar.overflow'); return p
for wf in ('mixed_liquor','underflow'):
    for nt in (1,3):
        V=Q*10/24; R=.8*Q; tr=1.
        if wf=='underflow':
            for _ in range(50): Qw=V/(12*tr); tr=(Q+R)/(R+Qw)
        z=size_activated_sludge(SRT=12.,Q=Q,HRT_h=10.,n_tanks=nt,wastage_from=wf,thickening_ratio=tr,ras_ratio=.8); p=plant(z,wf); r=p.steady_state(); s=aquakin.PlantSolution(t=jnp.zeros(1),state=r.state[None,:],plant=p,params=p.default_parameters()); e=p.evaluate(s)
        part=[k for k in m.species if k[0]=='X' and k!='XND']; ix=[m.species_index[k] for k in part]; X=[float(np.asarray(s.unit_state(f'a{i}'))[0,ix].sum())*.75 for i in range(nt)]; w=p.stream(s,'wastage'); srt=sum(x*v for x,v in zip(X,z.tank_volumes))/(float(w.Q[0])*.75*float(np.asarray(w.C)[0,ix].sum()))
        print(wf,nt,'V',z.volume,'RIGHT',V,'Qw',round(z.wastage_flow,2),'converged',bool(r.converged),'SRT reported',round(e.sludge['SRT'],3),'by hand',round(srt,3),'asked 12; HRT',e.sludge['HRT']*24,'MLSS',e.sludge['MLSS'],np.dot(X,z.tank_volumes)/V,'FM',e.sludge['FM_COD'],420*Q/np.dot(X,z.tank_volumes),'prod',e.sludge['production'],float(w.Q[0])*.75e-3*float(np.asarray(w.C)[0,ix].sum()))
