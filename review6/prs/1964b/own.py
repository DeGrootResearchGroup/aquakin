"""Own units of awkward kinds on a plant: gain g then a 100 m3 tank, A=100 at 10 m3/d, k=2: steady A = g*1000/210.
For each: numbers before; then an edit; then live plant, compiled again, a plant freshly built with the edited value (RIGHT) and warnings."""
import warnings, sys, dataclasses, functools, copy, collections, threading
sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/units")
from common import tiny, np, jnp, jax, aquakin
from aquakin.plant import *
from aquakin.plant.units import StatelessUnit
print(aquakin.__file__); M=tiny(); HAS=hasattr(Plant,"compile")
class Base(StatelessUnit):
    input_ports=property(lambda s:["in"]); output_ports=property(lambda s:["out"])
    def compute_outputs(self,t,state,inputs,params,signals=None):
        i=inputs["in"]; return {"out":i.with_C(i.C*self.g())}
    def flow_outputs(self,q,params,ctx=None): return {"out":q["in"]}
dc=dataclasses.dataclass; F=dataclasses.field
def plant(u,extra=()):
    p=Plant("p",time_unit="d"); p.add_unit(u); p.add_unit(CSTRUnit(name="a",model=M,volume=100.,input_port_names=["in"],conditions={"T":293.15})); p.connect("g","a"); p.add_influent("f",M.influent({"A":100.},Q=10.),to="g.in"); return p
te=jnp.array([0.,1.]); 
def num(p,tol=0):  # gain seen = outlet of g at t=1
    s=p.solve((0.,1.),t_eval=te,rtol=1e-6*(1+tol)); return float(p.stream(s,"g.out").C[-1][0])/100., float(s.state[-1][0])
CAL=None
def num(p,tol=0,_n=num):
    a,b=_n(p,tol); return (a,b) if CAL is None else (a,(b-CAL[0])/CAL[1])
def tr(f):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: r=f()
        except Exception as e: r=f"{type(e).__name__}: {str(e)[:170]}"
    return r,[str(w.message)[:260] for w in W]
def fmt(r): return (f"{r[1]:.4f}" if abs(r[0]-r[1])<1e-4 else f"[solve {r[1]:.4f} but stream read {r[0]:.4f}]") if isinstance(r,tuple) else r
def case(tag,make,edit,fresh=None,order="solve"):
    """make() -> unit; edit(unit); fresh() -> unit built with the edited value (its own g() is RIGHT)."""
    u=make(); u=u[0] if isinstance(u,tuple) else u; p=plant(u); out=[tag+":"]; bad=[]
    r,w=tr(lambda:num(p)); out.append(f"live {fmt(r)}"); 
    if HAS:
        c,w2=tr(p.compile); rc,_=tr(lambda:num(c)) if not isinstance(c,str) else (c,0); out.append(f"comp {fmt(rc)}"); 
        if w2: out.append(f"WARN-at-first-compile {w2}")
        if isinstance(c,str): c=None
    try: edit(u)
    except Exception as e: out.append("edit "+type(e).__name__); print(" ".join(out)); return
    right=float(np.asarray((fresh() if fresh else u).g()).ravel()[0]) ; out.append(f"| EDIT RIGHT {right:.4f}")
    l,wl=tr(lambda:num(p)); out.append(f"live {fmt(l)}"+(f" warn{wl}" if wl else "")); l2,_=tr(lambda:num(p,1)); 
    if fmt(l2)!=fmt(l): out.append(f"live-other-tol {fmt(l2)}")
    if HAS:
        if c is not None:
            o,_=tr(lambda:num(c)); o2,_=tr(lambda:num(c,1)); out.append(f"old compiled {fmt(o)}/{fmt(o2)}")
        n,wn=tr(p.compile); q,_=tr(lambda:num(n)) if not isinstance(n,str) else (n,0); out.append(f"recompiled {fmt(q)}"+(f" WARN {wn}" if wn else ""))
        if isinstance(q,tuple) and abs(q[1]-right)>1e-4 and not wn: bad.append("SILENT-STALE compiled")
        if isinstance(q,tuple) and isinstance(l,tuple) and abs(q[1]-l[1])>1e-4: bad.append("live != compiled")
    if isinstance(l,tuple) and abs(l[1]-right)>1e-4 and not wl: bad.append("silent-stale live")
    print(" ".join(out),"  <<<" if bad else "",bad or "",flush=True)
#--- kinds
@dc
class Plain(Base):
    name:str; model:object; k:float=.5
    def g(self): return self.k
@dc
class PrivCache(Plain):
    def __post_init__(self): self._arr=jnp.full(5,self.k)
    def g(self): return self._arr
@dc
class PubCache(Plain):
    def __post_init__(self): self.arr=jnp.full(5,self.k)
    def g(self): return self.arr
@dc
class Lazy(Plain):
    def g(self):
        if "_lazy" not in vars(self): self._lazy=float(self.k)
        return self._lazy
@dc
class LazyArr(Plain):
    def g(self):
        if not hasattr(self,"_z"): self._z=jnp.asarray(self.k)*1.
        return self._z
@dc
class Conv(Base):
    name:str; model:object; pct:float=50.
    def __post_init__(self): self.pct=self.pct/100
    def g(self): return self.pct
@dc
class ConvPriv(Base):
    name:str; model:object; pct:object=None; k:float=.5
    def __post_init__(self): self.pct=[x/100 for x in self.pct]; self._m=self.k*1.
    def g(self): return self._m*self.pct[0]*2
@dc
class ConvPub(ConvPriv):
    def __post_init__(self): self.pct=[x/100 for x in self.pct]; self.m=self.k*1.
    def g(self): return self.m*self.pct[0]*2
@dc
class Obj(Base):
    name:str; model:object; o:object=None
    def g(self): return self.o.v if not callable(self.o) else self.o()
@dc
class Dct(Base):
    name:str; model:object; d:object=None
    def g(self): return self.d["g"]
@dc
class St(Base):
    name:str; model:object; s:object=None
    def g(self): return .5*len(self.s)
@dc
class Arr(Base):
    name:str; model:object; a:object=None
    def g(self): return jnp.asarray(self.a).ravel()[0]
@dc
class Arr2(Arr):
    def g(self): return float(np.asarray(self.a).ravel()[0].v) 
@dc
class CP(Plain):
    @functools.cached_property
    def c(self): return self.k*1.
    def g(self): return self.c
class ND(Base):
    def __init__(self,k,**o): self.name="g"; self.model=M; self.k=k; self._p=k; self.__dict__.update(o)
    def g(self): return self.k
class NDp(ND):
    def g(self): return self._p
class Slots:
    __slots__=("v",)
    def __init__(self,v): self.v=v
class Open:
    def __init__(self,v): self.v=v
class PrivO:
    def __init__(self,v): self._v=v
    v=property(lambda s:s._v)
@dc(slots=True)
class SlotDC: v:float
@dc(frozen=True)
class Frozen: v:float; inner:dict=F(default_factory=dict)
@dc
class FrozenIn(Base):
    name:str; model:object; o:object=None
    def g(self): return self.o.inner["g"]
class SlotUnit(Base):
    __slots__=("k",)
@dc(slots=True)
class SlotUnitDC(Base):
    name:str; model:object; k:float=.5
    def g(self): return self.k
S=lambda n,v:(lambda u:setattr(u,n,v))
if __name__=="__main__":
    z0,z1=num(plant(Plain("g",M,0.)))[1],num(plant(Plain("g",M,1.)))[1]; CAL=(z0,z1-z0); ONLY=sys.argv[1:]; _c=case
    def case(tag,*a,**k):
        if not ONLY or any(o in tag for o in ONLY): _c(tag,*a,**k)
    case("plain setting",lambda:Plain("g",M),S("k",.8))
    case("private array from setting",lambda:PrivCache("g",M),S("k",.8),lambda:PrivCache("g",M,.8))
    case("public array from setting",lambda:PubCache("g",M),S("k",.8),lambda:PubCache("g",M,.8))
    case("public array itself edited",lambda:PubCache("g",M),S("arr",jnp.full(5,.8)))
    case("private array itself edited",lambda:PrivCache("g",M),S("_arr",jnp.full(5,.8)))
    case("lazy private value",lambda:Lazy("g",M),S("k",.8),lambda:Lazy("g",M,.8))
    case("lazy private array",lambda:LazyArr("g",M),S("k",.8),lambda:LazyArr("g",M,.8))
    case("cached_property",lambda:CP("g",M),S("k",.8),lambda:CP("g",M,.8))
    case("converted scalar setting",lambda:Conv("g",M),S("pct",.8))
    case("converted + private from other setting",lambda:ConvPriv("g",M,[100.]),S("k",.4),lambda:ConvPriv("g",M,[100.],.4))
    case("converted + public from other setting",lambda:ConvPub("g",M,[100.]),S("k",.4),lambda:ConvPub("g",M,[100.],.4))
    case("object, public attr in place",lambda:Obj("g",M,Open(.5)),lambda u:setattr(u.o,"v",.8))
    case("object, private attr in place",lambda:Obj("g",M,PrivO(.5)),lambda u:setattr(u.o,"_v",.8))
    case("object with __slots__ in place",lambda:Obj("g",M,Slots(.5)),lambda u:setattr(u.o,"v",.8))
    case("slots dataclass in place",lambda:Obj("g",M,SlotDC(.5)),lambda u:setattr(u.o,"v",.8))
    case("frozen dataclass holding dict",lambda:FrozenIn("g",M,Frozen(0.,{"g":.5})),lambda u:u.o.inner.update(g=.8))
    case("dict in place",lambda:Dct("g",M,{"g":.5}),lambda u:u.d.update(g=.8))
    case("defaultdict in place",lambda:Dct("g",M,collections.defaultdict(float,g=.5)),lambda u:u.d.update(g=.8))
    case("UserDict in place",lambda:Dct("g",M,collections.UserDict(g=.5)),lambda u:u.d.update(g=.8))
    case("mappingproxy over dict",lambda:(lambda d:(lambda u:(setattr(u,'_d',d),u)[1])(Dct("g",M,__import__('types').MappingProxyType(d))))({"g":.5}),lambda u:u._d.update(g=.8))
    case("set in place",lambda:St("g",M,{1}),lambda u:u.s.add(2))
    case("deque in place",lambda:St("g",M,collections.deque([1])),lambda u:u.s.append(2))
    case("list in place",lambda:St("g",M,[1]),lambda u:u.s.append(2))
    case("numpy in place",lambda:Arr("g",M,np.full(5,.5)),lambda u:u.a.__setitem__(slice(None),.8))
    case("numpy 0-d in place",lambda:Arr("g",M,np.array(.5)),lambda u:u.a.__setitem__((),.8))
    def ro():
        b=np.full(5,.5); v=b.view(); v.flags.writeable=False; u=Arr("g",M,v); u._base=b; return u
    case("read-only view, base edited",ro,lambda u:u._base.__setitem__(slice(None),.8))
    case("numpy object array",lambda:Arr2("g",M,np.array([Open(.5)],dtype=object)),lambda u:setattr(u.a[0],"v",.8))
    case("jax array replaced",lambda:Arr("g",M,jnp.full(5,.5)),lambda u:setattr(u,"a",u.a.at[0].set(.8)))
    G=[.5]; case("lambda closing over a list",lambda:Obj("g",M,(lambda L:(lambda:L[0]))(G)),lambda u:G.__setitem__(0,.8))
    case("lambda replaced",lambda:Obj("g",M,lambda:.5),S("o",lambda:.8))
    case("partial, args list edited",lambda:Obj("g",M,functools.partial(lambda L:L[0],[.5])),lambda u:u.o.args[0].__setitem__(0,.8))
    case("bound method, owner edited",lambda:Obj("g",M,(lambda o:type("Q",(),{"f":lambda s:s.v,"__init__":lambda s:setattr(s,"v",.5)})().f)(0)),lambda u:setattr(u.o.__self__,"v",.8))
    case("not a dataclass, public",lambda:ND(.5),S("k",.8)); case("not a dataclass, private",lambda:NDp(.5),S("_p",.8)); case("not a dataclass, private from public",lambda:NDp(.5),S("k",.8),lambda:NDp(.8))
    case("slots dataclass unit",lambda:SlotUnitDC("g",M),S("k",.8))
    f=open("/dev/null"); case("open file attr (dataclass)",lambda:(lambda u:(setattr(u,"log",f),u)[1])(Plain("g",M)),S("k",.8)); case("open file field",lambda:Obj("g",M,f) and Dct("g",M,{"g":.5,"f":f}),lambda u:u.d.update(g=.8)); case("open file (not a dataclass)",lambda:ND(.5,log=f),S("k",.8))
    case("lock attr (not a dataclass)",lambda:ND(.5,lock=threading.Lock()),S("k",.8)); case("lock attr (dataclass)",lambda:(lambda u:(setattr(u,"lock",threading.Lock()),u)[1])(Plain("g",M)),S("k",.8))
