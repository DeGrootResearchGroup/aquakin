"""stream_chart / comparison_chart / compliance_chart, live and saved, on a solve with time_unit='h': values, x and unit labels against stream() by hand."""
from heat import *
import shutil
from aquakin.plant import InfluentExpression,PlantObservable,compliance_chart
p=aquakin.Plant('h',time_unit='d'); p.add_unit(unit('cstr',Ta)); F=InfluentExpression(m1,Q="1000+300*sin(2*pi*t)",composition={"SS":60.,"SNH":30.,"SALK":7.,"SND":10.,"XS":100.},T="288.15+8*sin(2*pi*t)"); p.add_influent('feed',F,to='u.feed'); p.register_stream('effluent','u')
s=p.solve((0.,48.),jnp.linspace(0,48,193),time_unit='h'); e=p.stream(s,'effluent'); C=dict(zip(m1.species,np.asarray(e.C).T)); t=np.linspace(0,48,193); qf=1000+300*np.sin(2*np.pi*t/24)
D=pathlib.Path('saved_h'); shutil.rmtree(D,ignore_errors=True); obs=[PlantObservable('effluent',('TN','TSS','BOD5 = 0.65*[SS] + 0.65*[XS]'))]; s.save(D,streams=['effluent'],observables=obs); R=aquakin.load_results(D)
hand={'Q':(qf,'m³/d'),'T':(np.asarray(e.T)-273.15,'°C'),'SNH':(C['SNH'],'g_N/m³'),'BOD5':(.65*(C['SS']+C['XS']),''),'TSS':(.75*(C['XS']+C['XB_H']+C['XB_A']+C['XP']+C['XI']),''),'TN':(None,'')}
for ch in ('Q','T','SNH','TSS','TN','BOD5 = 0.65*[SS] + 0.65*[XS]'):
    k=ch.split(' ')[0]
    for n,src in (('live',s),('saved',R)):
        c=stream_chart(src,'effluent',ch if n=='live' else k); y=np.asarray(c.series[0].y,float); h=hand[k][0]; print(k,n,c.title,'x',c.x,'end',c.series[0].x[-1],'' if h is None else ('OK' if np.allclose(y,h,rtol=1e-6) else ('***',y[:3],h[:3])))
c=stream_chart(s,'feed',['Q','T'],t=(12,24)); print(c.title,[ (q.label,q.unit,q.x[0],q.x[-1],q.y[0]) for q in c.series],qf[48],288.15-273.15)
c=stream_chart(R,'feed',['Q','T'],t=(12,24)); print(c.title,[ (q.label,q.unit,q.x[0],q.x[-1],q.y[0]) for q in c.series])
L=Limit('effluent','SNH',5.,basis='mean',period=24.); c=compliance_chart(p,s,L); w=(t>=24); I=lambda y,w: np.trapezoid(y[w],t[w]); means=[I(qf*C['SNH'],q)/I(qf,q) for q in (t<=24,w)]; print(c.description,[x.y for x in c.series[1:]],c.spans,'hand',means)
L=Limit('effluent','SNH',5.,basis='load',period=24.); c=compliance_chart(p,s,L); print(c.title,c.description,'hand kg/d',[I(qf*C['SNH'],q)/24/1000 for q in (t<=24,w)])
