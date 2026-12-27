import sys; sys.argv=sys.argv[:1]
from own import *
import pickle, warnings
@dc
class Ref(Base):
    name:str; model:object; other:object=None
    def g(self): return self.other.volume/200.
@dc
class RefPlant(Base):
    name:str; model:object; p:object=None
    def g(self): return self.p.units["a"].volume/200.
def two(u,v):  # two gain units in series
    p=Plant("p",time_unit="d"); p.add_unit(u); p.add_unit(v); p.add_unit(CSTRUnit(name="a",model=M,volume=100.,input_port_names=["in"],conditions={"T":293.15})); p.connect("g","g2"); p.connect("g2","a"); p.add_influent("f",M.influent({"A":100.},Q=10.),to="g.in"); return p
def y(p,tol=0): return [round(float(v),5) for v in p.solve((0.,1.),t_eval=te,rtol=1e-6*(1+tol)).state[-1][:2]]
def cmp(tag,p,edit,fresh):
    a,w0=tr(lambda:y(p)); c,w1=tr(p.compile); r1,_=tr(lambda:y(c)); edit(p); R,_=tr(lambda:y(fresh())); l,wl=tr(lambda:y(p)); o,_=tr(lambda:y(c,1)); n,wn=tr(p.compile); q,_=tr(lambda:y(n)) if not isinstance(n,str) else (n,0)
    print(f"{tag}: before {a} comp {r1} {'WARN1 '+str(w1) if w1 else ''} | RIGHT {R} live {l} recompiled {q} old compiled {o} {'WARN '+str(wn) if wn else ''}",("OK" if R==l==q and o==r1 else "<<<"),flush=True)
if HAS:
    # references
    def mk(V=100.):
        t=CSTRUnit(name="a",model=M,volume=V,input_port_names=["in"],conditions={"T":293.15}); u=Ref("g",M,t); p=Plant("p",time_unit="d"); p.add_unit(u); p.add_unit(t); p.connect("g","a"); p.add_influent("f",M.influent({"A":100.},Q=10.),to="g.in"); return p
    cmp("unit refers to another unit",mk(),lambda p:setattr(p.units["a"],"volume",150.),lambda:mk(150.))
    def mkp(V=100.):
        u=RefPlant("g",M); p=plant(u); u.p=p; p.units["a"].volume=V; return p
    cmp("unit refers to its plant",mkp(),lambda p:setattr(p.units["a"],"volume",150.),lambda:mkp(150.))
    d={"g":.5}; L=[.5]
    def sh(d): return two(Dct("g",M,d),Dct("g2",M,d))
    cmp("dict shared by two units",sh(d),lambda p:d.update(g=.8),lambda:sh({"g":.8}))
    # subclassed shipped units
    @dc
    class MyTank(CSTRUnit):
        extra:float=1.
        def __post_init__(self): super().__post_init__(); self.halfvol=self.volume/2; self._q=self.volume*1.
        def rhs(self,t,state,inputs,params,signals=None): return super().rhs(t,state,inputs,params,signals)-self.extra*state*0.01*self.halfvol/50.
    class MyTank2(CSTRUnit):   # subclass that is not itself a dataclass, own __init__
        def __init__(self,name,vol,kx): super().__init__(name=name,model=M,volume=vol,input_port_names=["in"],conditions={"T":293.15}); self.kx=kx
        def rhs(self,t,state,inputs,params,signals=None): return super().rhs(t,state,inputs,params,signals)-self.kx*state
    def t1(v=100.,e=1.):
        p=Plant("p",time_unit="d"); p.add_unit(MyTank("a",M,v,["in"],conditions={"T":293.15},extra=e)); p.add_influent("f",M.influent({"A":100.},Q=10.),to="a.in"); return p
    cmp("subclassed CSTR, extra edited",t1(),lambda p:setattr(p.units["a"],"extra",3.),lambda:t1(e=3.))
    cmp("subclassed CSTR, volume edited (halfvol public stale)",t1(),lambda p:setattr(p.units["a"],"volume",160.),lambda:t1(160.))
    def t2(v=100.,k=.1):
        p=Plant("p",time_unit="d"); p.add_unit(MyTank2("a",v,k)); p.add_influent("f",M.influent({"A":100.},Q=10.),to="a.in"); return p
    cmp("subclassed CSTR with own __init__, kx edited",t2(),lambda p:setattr(p.units["a"],"kx",.5),lambda:t2(k=.5)); cmp("   same, volume edited",t2(),lambda p:setattr(p.units["a"],"volume",160.),lambda:t2(v=160.))
    # copies
    p=plant(Plain("g",M)); y(p); p.compile(); q=copy.deepcopy(p); q.units["g"].k=.8; print("deepcopy: orig",y(p),"copy edited",y(q),"compiled copy",y(q.compile()),"compiled orig",y(p.compile()),"fresh .8",y(plant(Plain("g",M,.8))))
    q=copy.copy(p); r,_=tr(lambda:(q.units["g"] is p.units["g"],y(q),y(q.compile()))); print("copy.copy",r); q.units=dict(p.units); q.units["g"]=Plain("g",M,.9); r,_=tr(lambda:(y(q),y(q.compile()),"orig",y(p),y(p.compile()))); print("copy.copy, units replaced",r)
    s=p.solve((0.,1.),t_eval=te); p.units["g"].k=.8; print("solution.plant after edit: k",s.plant.units["g"].k,"g.out",float(s.stream("g.out").C[-1][0]),"through plant",float(p.stream(s,"g.out").C[-1][0]),"sol.plant solves",y(s.plant), "sol.plant.compile", tr(lambda:y(s.plant.compile()))[0])
    c=p.compile(); sc=c.solve((0.,1.),t_eval=te); p.units["g"].k=.3; print("compiled solution after edit",float(sc.stream("g.out").C[-1][0]),"read through plant:",tr(lambda:float(p.stream(sc,"g.out").C[-1][0]))[0],"| through compiled",float(c.stream(sc,"g.out").C[-1][0]))
    print("edit compiled:",tr(lambda:(setattr(c.units["g"],"k",.9),y(c)))[0])
    for nm,o in (("plant",p),("compiled",c),("solution",s)): print("pickle",nm,tr(lambda:len(pickle.dumps(o)))[0])
    m=mk(); m.units["g"].note="x"; cc=m.compile(); print("note copied",cc.units["g"].note, m.compile() is cc); m.units["g"].note="y"; print("note changed -> new",m.compile() is cc, m.compile().units["g"].note); m.units["g"]._n=5; print("private added copied",getattr(m.compile().units["g"],"_n",None)); m.units["g"]._n=6; print("private changed copied",getattr(m.compile().units["g"],"_n",None))
