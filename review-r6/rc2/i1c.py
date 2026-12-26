"""One 6000 m3 aerated tank + clarifier + recycle on asm3 (the user guide's line, simplified), and what checks say."""
import sys,warnings,numpy as np,aquakin
from aquakin.plant import TakacsClarifier,SetpointSplitter
from aquakin.plant._constants import with_lumped_tss,lumped_tss_settler_factors,lumped_tss_state
from aquakin.core.phases import particulate_species
for name,ras,was in (('asm3',18446.,200.),('asm3',18446.,400.),('asm3',18446.,800.)):
    m=aquakin.load_model(name); st=lumped_tss_state(m); parts=list(particulate_species(m))
    feed=with_lumped_tss(m,dict(SI=30.,SS=69.5,XI=51.2,XS=202.3,XH=28.2,SNH4=45.,SALK=7. if 'kmol' not in m.species_units['SALK'] else .007))
    for lab,kw in (('plain',{}),('state only',{'tss_factors':{s:float(s==st) for s in parts}}),('builder',{'tss_factors':lumped_tss_settler_factors(m),'tss_factors_per_model_unit':True})):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            p=aquakin.Plant('l',time_unit='d')
            p.add_unit(aquakin.CSTRUnit('tank',m,volume=6000.,input_port_names=['feed','ras'],conditions={'T':288.15},aeration=aquakin.Aeration(kla=240.,species='SO2')))
            p.add_unit(TakacsClarifier('cl',m,area=1500.,height=4.,underflow_Q=ras+was,particulate_species=parts,**kw))
            p.add_unit(SetpointSplitter('sp',m,{'ras':ras},remainder_port='was'))
            p.add_influent('feed',m.influent(feed,Q=18446.),to='tank.feed'); p.connect('tank','cl'); p.connect('cl.underflow','sp'); p.connect('sp.ras','tank.ras')
            p.effluent_endpoint='cl.overflow'; p.register_stream('effluent','cl.overflow'); p.register_stream('wastage','sp.was')
            c=p.check(); r=p.solve((0.,100.),t_eval=np.array([99.,100.])); ev=p.evaluate(r) if hasattr(p,'evaluate') else None
        ef=p.stream(r,'effluent'); print(name,'WAS',was,lab,'eff TSS',round(float(ef.C_named(st)[-1]),2),'NH4',round(float(ef.C_named('SNH4')[-1]),3),'MLSS',round(float(r.C_named('tank',st)[-1])),'check',c.ok,'units issues',p.check_units().issues,'warnings',[str(x.message)[:120] for x in w],'eval notes',getattr(ev,'notes',None),flush=True)
