"""Persistent switches after a quiet run; truth SciPy Radau piecewise (restarted at each switch)."""
from common import *
from scipy.integrate import solve_ivp
Y='''model: {name: sq, version: "1.0", description: "x", references: []}
clip_negative_states: true
species:
  - {name: A, description: a, units: g/m3, default_concentration: 0.0}
  - {name: P, description: a, units: g/m3, default_concentration: 0.0}
  - {name: C, description: clock, units: d, default_concentration: 0.0}
conditions:
  - {name: T, description: t, units: K, default: 293.15}
reactions:
  - {name: supply, description: d, rate: "%s", parameters: {p0: {value: 1.0}, s: {value: 1.0}, t1: {value: 1.0}, w: {value: 1.0}}, stoichiometry: {A: 1}}
  - {name: uptake, description: d, rate: "V*[A]/(Ks+[A])", parameters: {V: {value: 2.0}, Ks: {value: 1.0e-6}}, stoichiometry: {A: -1, P: 1}}
  - {name: clock, description: d, rate: "one", parameters: {one: {value: 1.0}}, stoichiometry: {C: 1}}
'''
F={"ramp on":("p0 + s*max([C]-t1, 0.0)",lambda t,p0,s,t1,w:p0+s*max(t-t1,0),lambda t1,w:[t1]),
 "smooth jump":("p0 + s*([C]/t1)**40/(1+([C]/t1)**40)",lambda t,p0,s,t1,w:p0+s*(t/t1)**40/(1+(t/t1)**40),lambda t1,w:[]),
 "ramp on, off below V":("max(p0 + s*max([C]-t1, 0.0) - 2*s*max([C]-t1-w,0.0),0.0)",lambda t,p0,s,t1,w:max(p0+s*max(t-t1,0)-2*s*max(t-t1-w,0),0),lambda t1,w:[t1,t1+w])}
for n,(r,fn,br) in F.items():
    open("sq.yaml","w").write(Y%r); m=load_model_from_file("sq.yaml"); nm=[x.split(".")[-1] for x in m.parameters]
    for Ks in(1e-3,1e-8,1e-13,1e-17):
      for t1,w,s,V in((50.,20.,.5,2.),(1000.,300.,5.,20.)):
        end=t1*1.2+2*w; te=np.sort(np.concatenate([[t1*.5],np.linspace(t1*.9,end,30)])); v=dict(p0=1.,s=s,t1=t1,w=w,V=V,Ks=Ks,one=1.); p=jnp.asarray([v[x] for x in nm]); A0=.5*V
        # truth: Radau on (log-free) A, P, restarted at breaks; dA/dt with implicit method
        cuts=[0.]+[b for b in br(t1,w) if b<end]+[end]; y=np.array([A0,0.]); R=np.zeros((len(te),3)); R[:,2]=te
        for a,b in zip(cuts[:-1],cuts[1:]):
            q=te[(te>=a)&(te<=b)]; f=lambda t,y:[(u:=V*max(y[0],0)/(Ks+max(y[0],0)))*-1+fn(t,1.,s,t1,w),u]; J=lambda t,y:np.array([[-V*Ks/(Ks+max(y[0],0))**2,0],[V*Ks/(Ks+max(y[0],0))**2,0]])
            o=solve_ivp(f,(a,b),y,method="Radau",jac=J,t_eval=np.unique(np.append(q,b)),rtol=1e-10,atol=1e-14,max_step=(b-a)/50); y=o.y[:,-1]
            for i,t in enumerate(te):
                if a<=t<=b: R[i,:2]=o.y[:,np.argmin(abs(o.t-t))]
        for rt,at in((1e-4,None),(1e-6,None),(1e-8,1e-10)):
            o=[go(lambda:BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=rt,atol=at,integrator=IC(x,max_steps=20000,dtmax=w/4),diff=DifferentiationConfig(method="through_solve"))).solve(jnp.array([A0,0.,0.]),(0.,end),jnp.asarray(te),params=p).C) for x in(False,True)]
            line(f"{n} Ks={Ks:g} t1={t1:g}",rt,R,*o,np.asarray(BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=rt,atol=at)).atol))
