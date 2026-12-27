"""BOD and TSS loads on ASM1 in g, kg and mg/L models, on d and h; no clock; footprint note; compliance chart; order-dependent sum; own GWPs."""
from common4 import *; import re
src=open(S:=os.path.join(os.path.dirname(aquakin.__file__),'schema','..','models')) if False else None
a=aquakin.load_model('asm1')
FD=dict(SI=30.,SS=69.5,XI=51.2,XS=202.3,XB_H=28.,SNH=31.6,SND=6.9,XND=10.6,SALK=7.,SO=1.)
def asm(c):
    p=Plant('w',time_unit=c); p.add_unit(CSTRUnit('t',a,volume=1000.,input_port_names=['in'],conditions={'T':293.15},aeration=Aeration(kla=100./PER[c]))); p.add_influent('feed',a.influent(FD,Q=2000.),to='t.in'); p.register_stream('effluent','t.out'); return p
import json
for c in 'dh':
    p=asm(c); k=PER[c]; s=p.solve((0.,1.*k),t_eval=jnp.asarray([0.,.1*k,.6*k,1.*k])); ls=tuple(Limit('effluent',x,1.,basis='load') for x in('BOD','TSS','TN','SNH'))
    ev=p.evaluate(s,settings=EvaluationSettings(channels=('BOD','TSS','TN','SNH','B5 = 0.65*[SS] + 0.65*[XS]','D = [XI] - [SI]','Z = COD - [XI]'),limits=ls,indices=True) if TREE!='base' else EvaluationSettings(channels=('BOD','TSS','TN','SNH'),limits=ls,indices=True))
    st=p.stream(s,'effluent'); t=np.asarray(s.t)/k; q=np.asarray(st.Q)*k; tss=.75*sum(np.asarray(st.C_named(n)) for n in('XI','XS','XB_H','XB_A','XP')); print(TREE,c,'own TSS kg/d',np.trapezoid(q*tss,t)/1e3,'own SNH',np.trapezoid(q*np.asarray(st.C_named('SNH')),t)/1e3)
    print('  ',{x:(None if e['load'] is None else round(e['load'],4),e['load_unit'],e['unit']) for x,e in ev.effluent.items()}); print('  ',[(x.limit.channel,round(float(x.value),4),x.unit) for x in ev.compliance],ev.indices)
    try: 
        from aquakin.plant.charts import compliance_chart; ch=compliance_chart(p,s,ls[1]); print('   chart',type(ch).__name__,re.findall(r"kg[^',\"]*",str(getattr(ch,'__dict__',ch)))[:3])
    except Exception as e: print('   chart',type(e).__name__,str(e)[:150])
# no clock
Yn=Y.replace('"d-1"','""')
try:
    f='tmp/noclock.yaml'; open(f,'w').write((Yn%dict(u='g/m3',v='kg/m3',c='',e=''))); m=aquakin.load_model_from_file(f); p=Plant('w'); p.add_unit(CSTRUnit('t',m,volume=1000.,input_port_names=['in'],conditions={'T':293.15})); p.add_influent('feed',m.influent({'A':100.},Q=2000.),to='t.in'); p.register_stream('effluent','t.out'); s=p.solve((0.,1.),t_eval=jnp.array([0.,1.])); ev=p.evaluate(s,settings=EvaluationSettings(channels=('A',),limits=(Limit('effluent','A',1.,basis='load'),))); print(TREE,'no clock',p.time_unit,ev.effluent,[(x.value,x.unit) for x in ev.compliance],ev.notes[:3])
except Exception as e: print(TREE,'no clock',type(e).__name__,str(e)[:300])
from aquakin import carbon_footprint
for kw in ({},dict(gwp_n2o=265.,gwp_ch4=28.),dict(gwp_n2o=273.)): print(TREE,kw,carbon_footprint(100.,grid_factor=.4,**kw).note[:95])
# a sum whose terms are the same unit written two ways, in either order
f='tmp/two.yaml'; open(f,'w').write(Y.replace('units: %(v)s','units: mg/L')%dict(u='g/m3',c='',e='')); m=aquakin.load_model_from_file(f); 
if TREE!='base':
  for c in 'dh':
    p=plant(m,c); s=solve(p,c); ev=p.evaluate(s,settings=EvaluationSettings(channels=('S1 = [A] + [N]','S2 = [N] + [A]'))); print(TREE,c,ev.effluent)
