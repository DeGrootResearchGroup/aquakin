from h import *
import aquakin, numpy as np
def hourly_clar():
    """Same plant on days and on hours, each value in its own clock; clarifier settings left at the defaults."""
    out={}
    for clock,k in (('d',1.0),('h',24.0)):
        d=W/f'hc_{clock}'; shutil.rmtree(d,ignore_errors=True); d.mkdir(); e=ed(); e.state.spec_path=str(d/'flowsheet.yaml'); e.set_plant_option('time_unit',clock); print(e.state.plant_errors,e.doc.options)
        def drop(kk): e.on_dropped({'kind':kk,'position':{'x':0,'y':0}}); return e.state.selected
        f=drop('influent'); ap(e,f,Q=repr(36892/k),T='293.15'); setsp(e,XB_H='2500',XI='1100',XS='50',SI='30',SALK='4')
        c=drop('clarifier'); ap(e,c,area='1500',height='4',underflow_Q=repr(18831/k),stream__overflow='effluent',stream__underflow='sludge'); e.on_connect({'source':f,'sourceHandle':'out','target':c,'targetHandle':'inlet'})
        print([(r['key'],r['placeholder'],r['suffix']) for r in rows(e) if r['key'] in('settling_params','init_feed_tss')], e._check_unit(c),chk(e)); e.save()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always'); p=aquakin.Plant.from_spec(d/'flowsheet.yaml'); s=p.solve((0.,20.*k),t_eval=np.array([20.*k])); ef=p.stream(s,'effluent'); print(clock,p.time_unit,p.units[c].settling_params,'eff XB_H',float(ef.C_named('XB_H')[-1]),'sludge',float(p.stream(s,'sludge').C_named('XB_H')[-1]),[str(x.message)[:200] for x in w])
def hourly_all():
    e=ed(); e.set_plant_option('time_unit','h')
    for k in e.catalog.kinds:
        e.on_dropped({'kind':k,'position':{'x':0,'y':0}}); u=e.state.selected
        print(k,[(r['key'],r['suffix'],r['placeholder']) for r in rows(e) if r['suffix'] and r['key']!='id'], [ (f['name'],f['suffix'],f['placeholder']) for r in rows(e) for f in r.get('fields',[]) if f['suffix']])
def kla_hour():
    out=[]
    for clock,k in (('d',1.),('h',24.)):
        d=tank('kh'+clock); e=ed(); e.state.spec_path=str(d/'f2.yaml'); e.set_plant_option('time_unit',clock); 
        def drop(kk): e.on_dropped({'kind':kk,'position':{'x':0,'y':0}}); return e.state.selected
        f=drop('influent'); ap(e,f,Q=repr(1000/k),T='293.15'); setsp(e,SS='80',XS='150',SNH='30',XB_H='30',XB_A='2',SALK='7'); t=drop('cstr'); ap(e,t,volume='3000',stream__out='effluent'); e.on_connect({'source':f,'sourceHandle':'out','target':t,'targetHandle':'in'})
        sel(e,t); r=rows(e); i=[j for j,x in enumerate(r) if x['key']=='aeration.mode'][0]; e.reshape_form(r,i,'do_setpoint'); print(ap(e,t,aeration__value='2'),[ (x['key'],x['suffix']) for x in rows(e) if x['key'].startswith('aer')]); e.save(); print(e.state.message)
        p=aquakin.Plant.from_spec(d/'f2.yaml'); s=p.solve((0.,5*k),t_eval=np.array([5*k])); out.append([float(s.C_named(t,x)[-1]) for x in ('SO','SNH','SNO')]); print({n:(getattr(u,'Kp',None),getattr(u,'Ti',None)) for n,u in p.units.items()})
    print(out)
for f in (hourly_clar,hourly_all,kla_hour): T(f)
