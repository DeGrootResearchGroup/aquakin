import warnings, traceback, yaml, numpy as np, jax.numpy as jnp, aquakin, math
from pathlib import Path
from aquakin.plant.cstr import CSTRUnit, Aeration
from aquakin.plant.dosing import DosingUnit, Reagent
from aquakin.plant.sbr import SBRUnit, SBRPhase
from aquakin.plant.settling import LayeredSettling
from aquakin.plant.interfaces import ASM1toADM1
from aquakin.plant.separators import IdealThickener
from aquakin.plant.metrics import derived_TKN, derived_COD, effluent_quality_index
from aquakin.plant.streams import Stream, StreamSeries
from aquakin.plant._constants import model_tss_grams, lumped_tss_state
warnings.simplefilter('always')
def T(f):
    print('=====',f.__name__,flush=True)
    try: f()
    except Exception: traceback.print_exc(limit=3)
D=Path('.')
(D/'ext.yaml').write_text('''model: {name: ext, extends: asm1, description: x}
species:
- {name: XN2, units: g_COD/m3, default_concentration: 0.0, composition: {COD: 1.0, N: i_XB}, phase: particulate}
reactions:
- {name: dec, rate: "0.1*[XN2]", stoichiometry: {XN2: -1.0, XS: "1.0 - f_P", XP: f_P, XND: "i_XB - f_P*i_XP"}}
''')
def tkn_iface():
    x=aquakin.load_model_from_file('ext.yaml'); adm=aquakin.load_model('adm1')
    print('extends desc', x.name, x.species[-1])
    base=dict(SI=30.,XI=1000.,XS=100.,SNH=2.,SND=1.,XND=5.,SALK=4.,XP=500.)
    for lab,b in(('all XB_H',dict(XB_H=2000.)),('half XN2',dict(XB_H=1000.,XN2=1000.))):
        C=jnp.asarray(x.concentrations({**base,**b},base='zero'))
        s=StreamSeries(t=jnp.array([0.,1.]),Q=jnp.array([1000.,1000.]),C=jnp.stack([C,C]),model=x)
        from aquakin.plant import ASM1toADM1 as A
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always'); D_=A(x,adm).translate(C)
        tot=lambda v,m,q:float(sum((m.composition().get(k,{}).get(q,0) or 0)*float(v[i]) for i,k in enumerate(m.species)))
        print(lab,'derived_TKN %.2f'%float(derived_TKN(C,x)),'EQI %.0f'%effluent_quality_index(s),'measured TKN',float(np.asarray(s.C_named('TKN'))[0]) if False else None,'COD in',tot(C,x,'COD'),'ADM COD kg',tot(D_,adm,'COD'),'warn',[str(q.message)[:80] for q in w])
        hand=2+1+5+.086*2000+.06*1500; print('   hand TKN',hand)
def dosing():
    for n,f,ox,nh,feed in(('asm1',1.,'SO','SNH',dict(SS=60.,XS=100.,XB_A=60.,XB_H=1500.,SNH=40.)),('asm3',1e-3,'SO2','SNH4',dict(SS=60.,XS=100.,XA=60.,XH=1500.,SNH4=40.))):
        m=aquakin.load_model(n)
        for kp in ((None,-0) if n=='asm1' else (None,1000.)):
            if kp==0: continue
            kw={} if kp is None else {'Kp':kp}
            p=aquakin.Plant('a',time_unit='d')
            p.add_unit(DosingUnit('dose',Reagent.from_species(m,{'SALK':1000*f}),setpoint=2*f,measured_species='SALK',sensor='t',**kw))
            p.add_unit(CSTRUnit(name='t',input_port_names=['in'],model=m,volume=1000.,conditions={'T':293.15},aeration=Aeration(kla=400.,species=ox)))
            p.connect('dose','t'); p.add_influent('feed',m.influent(dict(feed,SALK=3*f),Q=1000.,T=293.15),to='dose.in')
            te=np.array([0.,5.,20.,60.,200.,600.])
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always'); rep=p.check(); s=p.solve((0.,600.),t_eval=te)
            print(n,'Kp',kp,'t',te,'SALK mol',np.round(np.asarray(s.C_named('t','SALK'))/f,2),'NH',np.round(np.asarray(s.C_named('t',nh)),2),'issues',len(rep.unit_issues),'warn',[str(q.message)[:90] for q in w],flush=True)
def layered():
    m=aquakin.load_model('asm1')
    for lab,st in(('default',LayeredSettling()),('area 250',LayeredSettling(area=250.))):
        ph=[SBRPhase('fill',.05,feed=True),SBRPhase('settle',.05,settle=True),SBRPhase('decant',.05,decant=True),SBRPhase('react',.05,kla=100.)]
        p=aquakin.Plant('s',time_unit='d'); p.add_unit(SBRUnit('sbr',m,phases=ph,full_volume=1000.,feed_flow=6000.,decant_flow=6000.,settling=st,feed='batch',conditions={'T':293.15}))
        from aquakin.plant.influent import InfluentExpression
        p.add_influent('f',InfluentExpression(m,Q='6000*(1-step(mod(t,0.2)-0.05))',time_unit='d',composition={'SS':60.,'XS':100.,'SNH':30.,'XB_H':50.,'SALK':7.}),to='sbr.feed')
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always'); rep=p.check(); s=p.solve((0.,.2),t_eval=np.array([0.,.1,.101]))
        e=p.stream(s,'sbr.effluent'); print(lab,'top ratio',float(e.C_named('XB_H')[-1])/float(s.C_named('sbr','XB_H')[-1]),'issues',rep.unit_issues,'warn',[str(q.message)[:90] for q in w])
    for A in(1.,250.): print('closed form A',A, math.exp(-100*.05/(1000/A/4)))
def thick():
    a=aquakin.load_model('asm2d'); st=lumped_tss_state(a); from aquakin.core.phases import particulate_species as ps
    try: IdealThickener('th',a,5.)
    except Exception as e: print('defaults:',str(e)[:300])
    for f in(None,1.):
        u=IdealThickener('th',a,5.,settling_species=ps(a),tss_species=(st,),**({} if f is None else {'tss_factor':f}))
        C=jnp.asarray(a.default_concentrations()); o=u.compute_outputs(0.,jnp.zeros(0),{'inlet':Stream(Q=jnp.asarray(100.),C=C,model=a)},jnp.asarray([5.,98.]))
        print('factor',u.tss_factor,'state %',float(o['underflow'].C[a.species_index[st]])/1e4,'Q',float(o['underflow'].Q),'issues',u.assumed_units())
for f in(tkn_iface,dosing,layered,thick): T(f)
