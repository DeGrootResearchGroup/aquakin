from s3 import *
import jax
KNOW=415.
AIRC=dict(AIR); KMIN=80.
def constant(k=KNOW): return aquakin.Aeration(kla=k,**AIR),(),()
def dosp(sp=1.5,kmax=KNOW): return aquakin.Aeration(do_setpoint=sp,kla_min=KMIN,kla_max=kmax,**AIR),(),()
def abac(nsp=1.5,g=1.0,lo=0.5,hi=2.0,mid=1.0,kmax=KNOW):
    ex=[ExpressionController("nh4_loop",model=model,signal_name="do_gap",law="[SO] - clip(mid + g*([SNH]-sp), lo, hi)",
            constants=dict(mid=mid,g=g,sp=nsp,lo=lo,hi=hi)),
        PIController("do_loop",None,None,measured_signal="do_gap",setpoint=0.0,Kp=25.,Ti=0.002,Tt=0.001,offset=120.,out_min=KMIN,out_max=kmax,signal_name="kla_air")]
    return aquakin.Aeration(kla_signal="kla_air",**AIR),ex,[("basin.out","nh4_loop.measured")]
def kla_hist(p,s):
    if 'basin.kla' in p.parameter_names(): return np.full(len(s.t),float(p.parameter_values()[p.parameter_index('basin.kla')]))
    names=p.signals_at(0.,s.state[0],s.params); k=[n for n in names if 'gap' not in n][0]
    return np.array([float(p.signals_at(float(t),y,s.params)[k]) for t,y in zip(s.t[::4],s.state[::4])]).repeat(4)[:len(s.t)]
def oxygen(p,s,k):
    T=np.asarray(p.stream(s,"basin.out").T); so=np.asarray(s.C_named('basin','SO'))
    f=lambda T: np.array([float(aquakin.plant.oxygen_saturation(x)) for x in T])
    sat=9.09*0.95*f(T)/float(aquakin.plant.oxygen_saturation(293.15))
    otr=0.5*1.024**(T-293.15)*k*(sat-so)*V/1000
    return otr,sat
def score(name,aer,**kw):
    a,ex,w=aer; p,s,r,dt=run(a,ex,w,**kw); print('=====',name,'steady',r.converged,r.method,round(dt),'s'); rep(p,s)
    k=kla_hist(p,s); otr,sat=oxygen(p,s,k)
    e=float(aquakin.blower_energy(s.t,jnp.asarray(k)[:,None],jnp.array([V]),SYS))
    q=float(aquakin.required_airflow(float(k.mean()),V,SYS))
    ev=p.evaluate(s,settings=aquakin.EvaluationSettings(aeration_system=SYS,limits=(aquakin.Limit("effluent","SNH",6.,basis="max",period=1.),aquakin.Limit("effluent","SNH",3.,basis="mean"),aquakin.Limit("effluent","SNH",4.,basis="time_above",allowed=0.))))
    print(' kLa',k.min().round(),k.mean().round(),k.max().round(),'sat',sat.mean().round(2),'OTR lb/d',round(np.trapezoid(otr,s.t)/float(s.t[-1])/LB),'blower kWh/d',round(e),'scfm',round(q/1440*35.3147))
    print(' evaluate energy',ev.energy,'\n',[(c.limit.basis,round(float(c.value),3),c.passed) for c in ev.compliance], ev.notes)
    return p,s,k,otr,ev
if __name__=='__main__':
    p,s,k,o,ev=score('const',constant())if 0 else (None,)*5

    score('DO1.5',dosp()); score('abac1.5',abac()); score('abac2.5',abac(nsp=2.5))
