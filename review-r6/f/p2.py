exec(open("p1.py").read().split("@block")[0])
from scipy.optimize import fsolve
def derived(m,C,conds,p=None):
    p=m.default_parameters() if p is None else p
    return m.derived_condition_fn(jnp.asarray(C,float),p,{k:jnp.array([v]) for k,v in conds.items()},0)
R=8.314462618
def myK(base,dH,T): return base*np.exp(dH/R*(1/298.15-1/T))
from aquakin.core.ion_pairs import ION_PAIRS
def indep(tot,pH,T,Ioff):
    # tot Mg,NH,PO4,Ca,IC mol/L
    A=None
    from aquakin.core.ph_solver import debye_huckel_A
    A=float(debye_huckel_A(T))
    kc1=myK(10**-6.35,7646,T);kc2=myK(10**-10.33,14900,T);kp=[myK(10**-2.16,-8000,T),myK(10**-7.21,4200,T),myK(10**-12.32,14700,T)];kn=myK(10**-9.25,51965,T);kw=myK(1e-14,55900,T)
    h=10**-pH
    def g(z2,I): s=np.sqrt(I); return 10**(-A*z2*(s/(1+s)-0.3*I))
    names=list(ION_PAIRS)
    Mg,NH,P,Ca,IC=tot
    def sp(x):
        # unknown ln: free Ca, Mg conc ; H2CO3* , H3PO4 activity(neutral, g=1), I
        ca,mg,hc,hp,I=np.exp(x)
        aca=ca*g(4,I);amg=mg*g(4,I)
        act={"carbonate":hc*kc1*kc2/h**2,"bicarbonate":hc*kc1/h,"dihydrogen_phosphate":hp*kp[0]/h,"hydrogen_phosphate":hp*kp[0]*kp[1]/h**2,"phosphate":hp*np.prod(kp)/h**3,"hydroxide":kw/h}
        c={}
        for n in names:
            q=ION_PAIRS[n]
            K=10**q.log_K*np.exp(q.dH/R*(1/298.15-1/T))
            c[n]=K*(aca if q.cation=="Ca" else amg)*act[q.ligand_fraction]/g(q.charge**2,I)
        hco3=act["bicarbonate"]/g(1,I);co3=act["carbonate"]/g(4,I)
        h2p=act["dihydrogen_phosphate"]/g(1,I);hpo=act["hydrogen_phosphate"]/g(4,I);po=act["phosphate"]/g(9,I)
        return aca,amg,act,c,hco3,co3,h2p,hpo,po
    def F(x):
        ca,mg,hc,hp,I=np.exp(x)
        aca,amg,act,c,hco3,co3,h2p,hpo,po=sp(x)
        S=lambda f:sum(v for n,v in c.items() if f(ION_PAIRS[n]))
        nh4=NH*h/(h+kn)  # as documented thermodynamic fractions for I
        fco3=kc1*kc2/(h*h+kc1*h+kc1*kc2); fpo=np.prod(kp)/(h**3+kp[0]*h*h+kp[0]*kp[1]*h+np.prod(kp))
        uc=hc+hco3+co3; up=hp+h2p+hpo+po
        Inew=Ioff+.5*(4*mg+nh4+9*up*fpo+4*ca+4*uc*fco3)+.5*sum(v*ION_PAIRS[n].charge**2 for n,v in c.items())
        return [np.log((ca+S(lambda q:q.cation=="Ca"))/Ca),np.log((mg+S(lambda q:q.cation=="Mg"))/Mg),np.log((uc+S(lambda q:q.ligand=="carbonate"))/IC),np.log((up+S(lambda q:q.ligand=="phosphate"))/P),np.log(I/Inew)]
    x=fsolve(F,np.log([Ca*.5,Mg*.5,IC*.05,P*1e-5*.01,Ioff+.02]),xtol=1e-13)
    r=np.abs(F(x)).max()
    aca,amg,act,c,*_=sp(x); I=np.exp(x[4])
    knc=kn/g(1,I)**0  # NH4: h conc = h/g1 ; Kc = Kn*g(NH4)/(g1*g0)=Kn
    hc=h/g(1,I); Kc=kn*g(1,I)/(g(1,I)*1)
    anh=g(1,I)*NH*hc/(hc+Kc)
    return r,np.log10(amg*anh*act["phosphate"])+13.26,np.log10(aca*act["carbonate"])+8.48,I
@block
def pairs():
    m=aquakin.load_model("precipitation_struvite_calcite")
    C=np.array(m.default_concentrations())
    for tot,pH,T in [((5.2,70,3.1,2.7,72),7.8,308.15),((5.2,70,3.1,2.7,72),9.5,293.15),((.1,1,.01,30,5),8.3,298.15),((40,200,60,1,150),8.0,310.)]:
        C[:5]=tot; d=derived(m,C,dict(T=T,pH=pH))
        r,s1,s2,I=indep(np.array(tot)/1000,pH,T,.1)
        print(tot,pH,"engine",float(d["SI_struvite"]),float(d["SI_calcite"]),"mine",s1,s2,"I",I,"res",r)
    C[:5]=(5.2,70,3.1,2.7,72)
    f=lambda c,pH:derived(m,c,dict(T=308.15,pH=pH))["SI_calcite"]
    J=jax.grad(f)(jnp.asarray(C),7.8); J2=jax.jacfwd(f)(jnp.asarray(C),7.8)
    fd=[(f(jnp.asarray(C).at[i].add(1e-4),7.8)-f(jnp.asarray(C).at[i].add(-1e-4),7.8))/2e-4 for i in range(5)]
    print("grad",J[:5],J2[:5],"fd",np.array(fd)); print("dpH",jax.grad(f,1)(jnp.asarray(C),7.8),(f(jnp.asarray(C),7.8001)-f(jnp.asarray(C),7.7999))/2e-4)
    for z in range(5):
        c=C.copy(); c[z]=0; d=derived(m,c,dict(T=308.15,pH=7.8)); print("zero",m.species[z],{k:float(v) for k,v in d.items() if k!="pH"})
    c=C.copy(); c[:5]=0; print("all0",{k:float(v) for k,v in derived(m,c,dict(T=308.15,pH=7.8)).items()})
    bad=0
    rng=np.random.default_rng(0)
    fj=jax.jit(jax.vmap(lambda c,pH,T:m.derived_condition_fn(c,m.default_parameters(),{"T":T[None],"pH":pH[None]},0)["SI_calcite"]))
    N=20000; cs=np.tile(C,(N,1)); cs[:,:5]=10**rng.uniform(-6,3,(N,5)); pHs=rng.uniform(3,13,N); Ts=rng.uniform(273,330,N)
    v=np.array(fj(cs,pHs,Ts)); b=~np.isfinite(v); print("nonfinite random",b.sum(),N); 
    for lo,hi,p0,p1 in ((-2,2,6,11),(-1,1.5,6,10),(-3,1,6,9.5)):
        cs[:,:5]=10**rng.uniform(lo,hi,(N,5)); cs[:,1]=10**rng.uniform(0,2.3,N); cs[:,4]=10**rng.uniform(0,2.5,N); q=rng.uniform(p0,p1,N); vv=np.array(fj(cs,q,Ts)); bb=~np.isfinite(vv); print("range",lo,hi,p0,p1,"nonfinite",bb.sum(),"/",N, cs[bb][:4,:5],q[bb][:4])
    if 0: i=np.where(b)[0][:5]; print(cs[i,:5],pHs[i],Ts[i])
@block
def bounded_units():
    base="""
    model: {{name: x, description: d}}
    species:
      - {{name: Ca, units: "{uca}", default_concentration: {ca}}}
      - {{name: IC, units: "{uic}", default_concentration: {ic}}}
      - {{name: X, units: "{ux}", default_concentration: {x}, phase: particulate}}
    conditions:
      - {{name: T, units: K, default: 298.15}}
      - {{name: pH, units: "-", default: 8.5}}
    precipitation:
      temperature_units: kelvin
      activity_model: davies
      ionic_strength_offset: 0.05
      minerals:
        - name: cal
          pKsp: 8.48
          {mode}
          solid: X
          {smm}
          ions:
            - {{species: Ca, molar_mass: {mca}, count: 1, charge: 2}}
            - {{species: IC, molar_mass: {mic}, count: 1, charge: 2, fraction: carbonate}}
    {rx}
    """
    kin="rate_constant: {value: 10.0, units: 1/d}"; eq="mode: equilibrium"
    rx='reactions:\n      - {name: r, rate: "kk*({Xeq_cal} - [X])", parameters: {kk: {value: 1.0, units: 1/d}}, stoichiometry: {X: 1, Ca: -1}}'
    for mode in ("kin","eq"):
        cfg=[dict(uca="mol/m3",uic="mol/m3",ux="mol/m3",ca=3.,ic=5.,x=.5,mca=1000,mic=1000,smm=""),
             dict(uca="g/m3",uic="g_C/m3",ux="g/m3",ca=3*40.078,ic=5*12.011,x=.5*100.087,mca=40078,mic=12011,smm="solid_molar_mass: 100087"),
             dict(uca="kmol/m3",uic="kmol/m3",ux="mol/m3",ca=.003,ic=.005,x=.5,mca=1,mic=1,smm="")]
        for c in cfg:
            m=load(base.format(mode=kin if mode=="kin" else eq,rx=rx if mode=="eq" else "",**c))
            C=m.default_concentrations(); cond={"T":jnp.array([298.15]),"pH":jnp.array([8.5])}
            if mode=="kin":
                scale=np.array([c["mca"]/1000,c["mic"]/1000,100.087 if "g/m3"==c["ux"] else 1.])
                print("kin mol/m3/d",np.array(m.dCdt(C,m.default_parameters(),cond,0))/scale, "warn")
            else:
                out=np.array(m.precipitation_equilibrium(C,aquakin.OperatingConditions(T=298.15,pH=8.5)))
                scale=np.array([c["mca"]/1000,c["mic"]/1000,100.087 if "g/m3"==c["ux"] else 1.])
                print("eq",out/scale)
