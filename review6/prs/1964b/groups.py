"""Plants with an ActivatedSludgeTank: compile, edit (members, the caller's group, the plant), compile again; each compared with a plant built with the edit from the start."""
import warnings,copy,sys,numpy as np,jax.numpy as jnp,aquakin,dataclasses
from aquakin.plant import *
a1=aquakin.load_model("asm1"); print(aquakin.__file__)
def mk(clock="d",aer=None,zones=None,ir=20000.,T=288.15,sp=False,n=1):
    k={"d":1.,"h":24.}[clock]; p=Plant("z",time_unit=clock)
    z=zones or [TankZone("an",1000.),TankZone("a1",900.,aerated=True),TankZone("a2",1100.,aerated=True,kla=60./k)]
    G=[ActivatedSludgeTank(f"w{i}",a1,zones=z,input_port_names=["feed","ras"] if i==0 else ["in"],aeration=aer or Aeration(kla=120./k),internal_recycle=None if ir is None else ir/k,conditions={"T":T},size_parameters=sp) for i in range(n)]
    for g in G: p.add_unit(g)
    p.add_unit(IdealClarifier("c",a1,underflow_Q=8000./k)); p.add_unit(SetpointSplitter("s",a1,{"waste":300./k},remainder_port="ras"))
    p.add_influent("feed",InfluentSeries.constant(a1,Q=10000.,SS=60.,XS=150.,XI=40.,SNH=30.,SALK=7.,XB_H=30.),to="w0.feed")
    for i in range(n-1): p.connect(f"w{i}",f"w{i+1}.in")
    p.connect(f"w{n-1}.out","c"); p.connect("c.underflow","s"); p.connect("s.ras","w0.ras"); p.register_stream("effluent","c.overflow"); p.register_stream("wastage","s.waste"); return p,G
def val(p):
    y=p.initial_state()*1.04+.02; o=p.outputs_at(.1,y); return np.concatenate([np.asarray(y),np.asarray(p.derivative(y,t=.1)),np.asarray(p.default_parameters())]+[np.append(np.asarray(s.C),s.Q) for _,s in sorted(o.items())])
def rec(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: r=f()
        except Exception as e: r=f"{type(e).__name__}: {str(e)[:220]}"
    return r,[str(x.message)[:200] for x in w]
def rel(a,b): return a if isinstance(a,str) else b if isinstance(b,str) else "shape" if a.shape!=b.shape else float(np.max(np.abs(a-b)/(np.abs(a)+1e-9*np.abs(a).max())))
CO=lambda x:(lambda **k:x)
C={ # name: (edit(p,G), fresh plant or None=expected refusal/ignored)
 "member volume":(lambda p,G:setattr(p.units["w0_a1"],"volume",1500.),lambda c:mk(c,zones=[TankZone("an",1000.),TankZone("a1",1500.,aerated=True),TankZone("a2",1100.,aerated=True,kla=60./{"d":1,"h":24}[c])])),
 "member aeration":(lambda p,G:setattr(p.units["w0_a1"],"aeration",dataclasses.replace(p.units["w0_a1"].aeration,kla=p.units["w0_a1"].aeration.kla/2)),lambda c:mk(c,aer=Aeration(kla=60./{"d":1,"h":24}[c]))),
 "all member T in place":(lambda p,G:[u.conditions.update(T=283.15) for n,u in p.units.items() if hasattr(u,"conditions") and isinstance(u.conditions,dict) and "T" in u.conditions],lambda c:mk(c,T=283.15)),
 "set_temperature 10 C":(lambda p,G:p.set_temperature(10.),lambda c:mk(c,T=283.15)),
 "recycle flow":(lambda p,G:(lambda u,k:u.output_port_flows.__setitem__(k,u.output_port_flows[k]/2))(p.units["w0_recycle"],next(iter(p.units["w0_recycle"].output_port_flows))),lambda c:mk(c,ir=10000.)),
 "caller's group conditions dict":(lambda p,G:G[0].conditions.update(T=283.15),None),
 "caller's group volume":(lambda p,G:setattr(G[0],"zones",(TankZone("an",1.),)),None),
 "caller's group aeration in place":(lambda p,G:setattr(G[0],"internal_recycle",1.),None)}
for clock in("d","h"):
    for kw in ({},dict(aer="do"),dict(sp=True),dict(n=2),dict(ir=None)):
        kw=dict(kw); 
        if kw.get("aer"): kw["aer"]=Aeration(do_setpoint=2.)
        (p,G),w=rec(lambda:mk(clock,**kw)); 
        if isinstance(p,str): print(p); continue
        c,wc=rec(p.compile); v=val(p); print("==",clock,kw.keys(),"compiled vs live",rel(v,val(c)) if not isinstance(c,str) else c,"same object again",p.compile() is c,"warn",wc,flush=True)
        q=Plant.from_spec(p.to_spec()); print("  reopened vs live",rel(v,rec(lambda:val(q))[0]),"compiled spec vs live spec",c.to_spec()==p.to_spec() if hasattr(c,"to_spec") else "-", "deepcopy",rel(v,val(copy.deepcopy(p).compile())),"deepcopy compiled",rel(v,rec(lambda:val(copy.deepcopy(c)))[0]))
    for nm,(e,fr) in C.items():
        p,G=mk(clock); c=p.compile(); v=val(c); val(p); x,_=rec(lambda:e(p,G)); d,wd=rec(p.compile); lv,_=rec(lambda:val(p)); 
        R=rec(lambda:val(fr(clock)[0]))[0] if fr else v
        print("  ",clock,nm,"|",x if isinstance(x,str) else "","live vs right",rel(R,lv),"| recompiled vs right",rel(R,val(d)) if not isinstance(d,str) else d,"| old compiled moved",rel(v,rec(lambda:val(c))[0]),"| edit matters",rel(v,R)!=0,"| spec reopened",rel(R,rec(lambda:val(Plant.from_spec(p.to_spec())))[0]),"warn",wd,flush=True)
        y,_=rec(lambda:setattr(c.units["w0_a1"],"volume",3.)); z,_=rec(lambda:c.outputs_at(0.,c.initial_state())) ; 
    print("  editing the compiled one:",z if isinstance(z,str) else "NOT REFUSED")
# solve through both
p,G=mk(); c=p.compile(); t=jnp.linspace(0,.5,4); a=np.asarray(p.solve((0.,.5),t_eval=t).state); b=np.asarray(c.solve((0.,.5),t_eval=t).state); print("solve equal",np.array_equal(a,b)); sp=p.steady_state(); sc=c.steady_state(); print("steady equal",np.array_equal(sp.state,sc.state)); s=c.solve((0.,.5),t_eval=t); print("evaluate equal",str(c.evaluate(s).as_dict())==str(p.evaluate(p.solve((0.,.5),t_eval=t)).as_dict()),"stream",[str(x)[:60] for x in (rec(lambda:s.stream("w0.out").Q)[0],)])
