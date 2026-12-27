exec(open("2103/n/h.py").read())
SOL=("SI","SS","XI","XS","XB_H","XB_A","XP"); KU={**A.species_units,**dict.fromkeys(SOL,"kgCOD/m3")}
def kg(name="asm1"): return dataclasses.replace(A,name=name,species_units=KU)
def nk(d,f=1.): return {k:(v/1000 if k in SOL else v) for k,v in d.items()}
def hand(d,ixb=.086,ixp=.06): return sum(d.get(k,0) for k in SOL)-0*1, (d["XB_H"]+d["XB_A"])*ixb+(d["XP"]+d["XI"])*ixp+d["SNH"]+d["SND"]+d["XND"]
S2=dict(S,SS=400.,XB_H=100.,SNH=60.)
def rep(tag,build,R):   # R: {feed:(COD,N)} per m3 * Q
    for b in (True,False):
        def f():
            p=build(); s=p.solve((0,1.),t_eval=jnp.linspace(0,1,201),balance=b); mb=p.mass_balance(s); c,n=(sum(x[i] for x in R) for i in (0,1))
            return f"balance={b!s:5} COD in {float(mb['COD'].inflow):.3f} RIGHT {c:.3f} | N in {float(mb['N'].inflow):.3f} RIGHT {n:.3f} | imbalance COD {float(mb['COD'].relative_imbalance):+.1e} N {float(mb['N'].relative_imbalance):+.1e} closed {mb.closed()}"
        tr(tag,f)
def tank(m=A,feeds=(),dose=False,store=False,tnk=None,loss=None):
    p=Plant("t",time_unit="d"); names=[f"i{k}" for k in range(len(feeds))]
    p.add_unit(CSTRUnit("tank",m,100.,names,conditions={"T":293.15}))
    if store: p.add_unit(StorageTank("st",m,200.,output_flow=150.)); 
    last="tank"
    if dose: p.add_unit(DosingUnit("dose",Reagent.from_species(m,SS=dose),flow=2.)); p.connect(last,"dose"); last="dose"
    if store: p.connect(last,"st"); last="st"
    if loss is not None: p.add_unit(CSTRUnit("two",m,50.,["in"],conditions={"T":293.15})); p.connect(last,"two.in",translator=loss)
    for n,(fm,d,Q) in zip(names,feeds): p.add_influent("f"+n,fm.influent(d,Q=Q,T=293.15),to="tank."+n)
    return p
q=lambda d,Q,*a:tuple(Q*x for x in hand(d,*a))
rep("g feed",lambda:tank(feeds=[(A,S,170.)]),[q(S,170)])
rep("kg feed same name",lambda:tank(feeds=[(kg(),nk(S),170.)]),[q(S,170)])
rep("g + kg same name",lambda:tank(feeds=[(A,S,170.),(kg(),nk(S2),90.)]),[q(S,170),q(S2,90)])
rep("kg first + g",lambda:tank(feeds=[(kg(),nk(S2),90.),(A,S,170.)]),[q(S,170),q(S2,90)])
rep("two kg objects, one renamed",lambda:tank(feeds=[(kg(),nk(S2),90.),(kg("kk"),nk(S),170.)]),[q(S,170),q(S2,90)])
K=kg(); rep("kg tank, g feed, same name",lambda:tank(m=K,feeds=[(A,S,170.)]),[q(S,170)])
rep("kg feed + dose + storage",lambda:tank(feeds=[(kg(),nk(S),170.)],dose=4e5,store=True),[q(S,170)])
rep("kg tank + dose(kg) + storage + g feed",lambda:tank(m=K,feeds=[(A,S,170.)],dose=400.,store=True),[q(S,170)])
E1=cp("asm1",values={"i_XB":.06})
def swap(c,feeds,**k):
    p=tank(feeds=feeds,**k)
    for u in p.units.values():
        if getattr(u,"model",None) is A: u.model=c
    return p
Mi=cp("asm1","mine",values={"i_XB":.06}); rep("tank changed to a copy .06, kg feed of the old name",lambda:swap(Mi,[(A,S,170.),(kg(),nk(S2),90.)]),[q(S,170,.06),q(S2,90)])
rep("same, copy of the same name",lambda:swap(E1,[(A,S,170.),(kg(),nk(S2),90.)]),[q(S,170,.06),q(S2,90,.06)])
class Lose:
    source_model=target_model=A
    def translate(self,C,digester_pH=None): return .9*C
rep("REAL LOSS 10 % between two tanks",lambda:tank(feeds=[(A,S,170.)],loss=Lose()),[q(S,170)])
rep("REAL LOSS, kg feed same name",lambda:tank(feeds=[(kg(),nk(S),170.)],loss=Lose()),[q(S,170)])
print("peak MB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
