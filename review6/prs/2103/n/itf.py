exec(open("2103/n/h.py").read())
def nadm(c,d,N):  # g N/m3 of an ADM1 feed by hand: kmol N, amino acids, protein, biomass, composites, inerts
    g=lambda s: float(c[d.species_index[s]]); bac=sum(g(s) for s in ("X_su","X_aa","X_fa","X_c4","X_pro","X_ac","X_h2"))
    return 14000*(g("S_IN")+ (g("S_aa")+g("X_pr"))*N["N_aa"]+bac*N["N_bac"]+g("X_c")*N["N_xc"]+(g("S_I")+g("X_I"))*N["N_I"])
dN={k:float(D.default_parameters()[D.param_index[k]]) for k in ("N_aa","N_bac","N_xc","N_I")}; print("adm1 N",dN,[s for s in D.species])
def nasm(ixb,ixp,si=0.): return (S["XB_H"]+S["XB_A"])*ixb+(S["XP"]+S["XI"])*ixp+S["SI"]*si+S["SNH"]+S["SND"]+S["XND"]
ai=float(A.default_parameters()[A.param_index["i_XP"]]); print("i_XP",ai,"N_I g/g",dN["N_I"]*14)
def show(tag,p,ixb,ixp=ai,d=D,N=dN,**k):
    def f():
        g=rec(p,**k)[("digester","feed")]; x=nadm(g,d,N); R=nasm(ixb,ixp)+(S["SI"]*N["N_I"]*14)*0; return f"N into digester {x:.4f}  ASM N by hand (no SI) {R:.4f}  diff {x-R:+.3f}"
    tr(tag,f)
def asg(p,a=None,d=None,on=("sludge","back")):
    for n in on: 
        if a is not None: p.units[n].model=a
    if d is not None: p.units["digester"].model=d
    return p
show("shipped",line(),.086)
E1=cp("asm1",values={"i_XB":.06}); M=cp("asm1","mine",values={"i_XB":.06}); Rv=cp("asm1",values={"i_XB":.06},reverse=True); U=cp("asm1",values={"i_XB":60.},units={"i_XB":"g_N/kg_COD"}); dr=drop(A,["i_XP"]); d1=drop(A,["i_XP"])
for n,c,x in (("edited",E1,.06),("renamed",M,.06),("reversed",Rv,.06),("other unit",U,.06),("i_XP removed",d1,.086)):
    show(n+" on both",asg(line(),c),x)
    show(n+" on both, compiled",asg(line(),c),x,compiled=True)
    show(n+" on sludge only",asg(line(),c,on=("sludge",)),x)
    show(n+" on back only",asg(line(),c,on=("back",)),.086)
    p=line(direct=True); p.units["back"].model=c; show(n+": feed straight into the digester, back changed",p,.086)
    p=line(direct=True); 
    show(n+": feed's OWN model c, interface of asm1, back asm1",line(direct=True,fm=c),x)
M2=cp("asm1","mine2",values={"i_XB":.07}); p=line(); p.units["sludge"].model=M; p.units["back"].model=M2; show("two different copies, sludge .06 back .07",p,.06)
a=rec(p)[("back","in")]; b=rec(line(a=M,a2=M2,ta=M2))[("back","in")]; print("   back's feed equals plant built with M2 at the interface",np.abs(a-b).max())
dd=cp("adm1","dig2",values={"N_aa":.0085},reverse=True); show("digester copy N_aa .0085",asg(line(),d=dd),.086,d=dd,N={**dN,"N_aa":.0085})
p=asg(line(),M); p.check(); q=p.default_parameters().at[p.parameter_index("mine.i_XB")].set(.075); show("renamed, params i_XB=.075",p,.075,params=q); show(" compiled",p,.075,params=q,compiled=True)
p=line(); p.check(); q=p.default_parameters().at[p.parameter_index("asm1.i_XB")].set(.075); show("shipped, params i_XB=.075",p,.075,params=q)
# models with other species units or order assigned
for n,c in (("species reversed",cp("asm1","mine",species="reverse")),("kg",None)):
    if c is not None: tr(n,lambda: show(n+" on both",asg(line(),c),.086))
def grad():
    p=asg(line(),M); p.check(); P=p.default_parameters(); i=p.parameter_index("mine.i_XB"); w=jnp.arange(1.,1+D.n_species)
    for key in (("digester","feed"),("back","in")):
        f=lambda v: jnp.sum(rec(p,P.at[i].set(v))[key]**2); g=float(jax.grad(f)(.06)); h=1e-5; print("grad",key,g,"FD",float((f(.06+h)-f(.06-h))/2/h))
tr("grad",grad); print("peak MB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
