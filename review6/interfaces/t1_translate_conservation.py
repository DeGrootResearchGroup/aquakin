import numpy as np, aquakin, jax, jax.numpy as jnp
from aquakin.plant import ASM1toADM1, ADM1toASM1
a=aquakin.load_model("asm1"); d=aquakin.load_model("adm1")
F=ASM1toADM1(a,d);B=ADM1toASM1(d,a)
pa=dict(zip(a.param_index,np.asarray(a.default_parameters()))); pd=dict(zip(d.param_index,np.asarray(d.default_parameters())))
print({k:pa[k] for k in("i_XB","i_XP")},{k:pd[k]*14 for k in("N_aa","N_xc","N_bac","N_I")}, [k for k in pa if k.startswith("i_")or k.startswith("f")],[k for k in pd if k.startswith("N")])
def asmN(c,p=pa):
    g=lambda s:c[a.species_index[s]]
    return g("SNO")+g("SNH")+g("SND")+g("XND")+p["i_XB"]*(g("XB_H")+g("XB_A"))+p["i_XP"]*(g("XP")+g("XI"))
def asmCOD(c):
    g=lambda s:c[a.species_index[s]]
    return sum(g(s) for s in "SI SS XI XS XB_H XB_A XP".split())-g("SO")-40/14*g("SNO")
def admN(c,p=pd):
    g=lambda s:c[d.species_index[s]]
    return 14000*(g("S_IN")+p["N_aa"]*(g("S_aa")+g("X_pr"))+p["N_xc"]*g("X_c")+p["N_I"]*(g("S_I")+g("X_I"))+p["N_bac"]*sum(g(s) for s in"X_su X_aa X_fa X_c4 X_pro X_ac X_h2".split()))
def admCOD(c):
    return 1000*sum(c[i] for i,s in enumerate(d.species) if not s.startswith("S_gas") and s not in("S_IC","S_IN","S_cat","S_an"))
base=dict(SI=30,SS=5,XI=8000,XS=4000,XB_H=15000,XB_A=800,XP=6000,SO=0,SNO=0,SNH=30,SND=2,XND=200,SALK=6)
cases={"base":{}, "noN":dict(SNH=0,SND=0,XND=0),"noBio":dict(XB_H=0,XB_A=0),"NO3":dict(SNO=20,SO=2),"NO3big":dict(SNO=500,SS=0,XS=100,XB_H=2000),"noBio_noN":dict(XB_H=0,XB_A=0,XND=0,SND=0,SNH=0),"highXND":dict(XND=5000),"highSND":dict(SND=500),"SI_big":dict(SI=5000)}
for n,o in cases.items():
    c=np.zeros(13)
    for k,v in{**base,**o}.items(): c[a.species_index[k]]=v
    y=np.asarray(F.translate(jnp.asarray(c),7.2)); z=np.asarray(B.translate(jnp.asarray(y),7.2))
    N0=asmN(c)-c[a.species_index["SNO"]]
    print(f"{n:10s} N {N0:.4f} {admN(y):.4f} {asmN(z):.4f} COD {asmCOD(c):.3f} {admCOD(y):.3f} {asmCOD(z):.3f} min {y.min():.3g} {z.min():.3g} SALK {c[-1]} {z[-1]:.3f} NH {z[a.species_index['SNH']]:.2f}")
    print({s:round(float(v),6) for s,v in zip(d.species,y) if v and s in("S_IC","S_cat","S_an","S_IN")})
    f=lambda x:F.translate(x,7.2)
    J=np.asarray(jax.jacfwd(f)(jnp.asarray(c)));Jf=np.zeros_like(J)
    for i in range(13):
        h=1e-4*max(1,c[i]);e=np.zeros(13);e[i]=h
        Jf[:,i]=(np.asarray(f(jnp.asarray(c+e)))-np.asarray(f(jnp.asarray(c-e))))/2/h
    bad=np.argwhere(abs(J-Jf)>1e-6*abs(J).max()); print("  jac mismatch",[(d.species[i],a.species[j],J[i,j],Jf[i,j]) for i,j in bad][:4])
# default-like ADM effluent
c=np.asarray(d.default_concentrations());z=np.asarray(B.translate(jnp.asarray(c),7.2))
print("adm default",admN(c),asmN(z),admCOD(c),asmCOD(z), 1000*(c[d.species_index["S_h2"]]+c[d.species_index["S_ch4"]]))
