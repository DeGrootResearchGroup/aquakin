import warnings,json,sys,tempfile,os
def Y(rx,conds=None,spp=(("A","g/m3"),("X","g/m3"),("P","g/m3")),top=""):
    s="model: {name: u, version: '1.0', description: 'x', references: []}\n"+top+"species:\n"
    for n,u in spp: s+=f"  - {{name: '{n}', description: a, units: '{u}', default_concentration: 1.0}}\n"
    conds={"T":("K",293.15),**(conds or {})}
    s+="conditions:\n"+"".join(f"  - {{name: {n}, description: c, units: '{u}', default: {v}}}\n" for n,(u,v) in conds.items())
    s+="reactions:\n"
    for i,(rate,ps) in enumerate(rx):
        s+=f"  - name: r{i}\n    description: d\n    rate: \"{rate}\"\n    parameters:\n"+("".join(f"      {n}: {{value: {v}, units: '{u}'}}\n" if u is not None else f"      {n}: {{value: {v}}}\n" for n,(v,u) in ps.items()) or "      {}\n")+"    stoichiometry: {A: -1, P: 1}\n"
    return s
K=lambda u:{"k":(2.0,u)}
M=lambda u,ks="g/m3":{"mu":(2.0,u),"Ks":(1.0,ks)}
C={}
for u,t in (("1/d","d"),("d-1","d"),("d^-1","d"),("day^-1","d"),("per day","d"),("/d","d"),("1/day","d"),("1/h","h"),("h-1","h"),("hr^-1","h"),("1/min","min"),("min-1","min"),("1/s","s"),("s-1","s"),("sec-1","s"),("Hz","s"),("1/week","?"),("1/yr","?")): C["decay "+u]=(Y([("k*[A]",K(u))]),t)
mon="mu*[A]/(Ks+[A])*[X]"
for ks in("g/m3","mg/L","g COD/m3","mgCOD/l","ppm","mg O2-eq/L","unknown","-","",None,"g/m^3 as N","percent","mg/L as CaCO3"): C[f"one Monod, Ks in {ks!r}"]=(Y([(mon,M("1/d",ks))]),"d")
for fu in("-","","none","unitless","n/a","%","fraction","dimensionless","1","g VSS/gCOD","gCOD/gCOD","ppm","mol/mol","pH units","weird"): C[f"k*eta, eta in {fu!r}"]=(Y([("k*eta*[A]",{**K("1/d"),"eta":(1.0,fu)})]),"d")
C["2 rx, one eta weird"]=(Y([("k*eta*[A]",{**K("1/d"),"eta":(1.0,"weird")}),("k*[A]",K("1/d"))]),"d")
L={"I":("umol/m2/s",100.)}
C["light half-sat"]=(Y([("mu*{I}/(KI+{I})*[A]",{"mu":(2.,"1/d"),"KI":(100.,"umol/m2/s")})],L),"d")
C["light Steele"]=(Y([("mu*{I}/Io*exp(1-{I}/Io)*[A]",{"mu":(2.,"1/d"),"Io":(100.,"umol/m2/s")})],L),"d")
C["light no-unit condition"]=(Y([("mu*{I}/(KI+{I})*[A]",{"mu":(2.,"1/d"),"KI":(100.,"umol/m2/s")})],{"I":("",100.)}),"d")
C["light condition only (sloppy) k*I"]=(Y([("k*{I}*[A]",{"k":(.02,"1/d")})],{"I":("umol/m2/s",100.)}),"d (sloppy)")
C["light condition only + decay"]=(Y([("k*{I}*[A]",{"k":(.02,"1/d")}),("k*[A]",K("1/d"))],{"I":("umol/m2/s",100.)}),"d (sloppy)")
C["W/m2 light"]=(Y([("mu*{I}/(KI+{I})*[A]",{"mu":(2.,"1/d"),"KI":(100.,"W/m2")})],{"I":("W/m2",100.)}),"d")
C["W/m2 sloppy k*I"]=(Y([("k*{I}*[A]",{"k":(.02,"1/d")})],{"I":("W/m2",100.)}),"d (sloppy)")
C["photolysis m2/umol*I + decay 1/d"]=(Y([("a*{I}*[A]",{"a":(1e-6,"m2/umol")}),("k*[A]",K("1/d"))],L),"mixed")
C["photolysis m2/umol*I alone"]=(Y([("a*{I}*[A]",{"a":(1e-6,"m2/umol")})],L),"s")
C["kLa condition 1/h, k 1/d"]=(Y([("{kLa}*([A]-Sat)",{"Sat":(0.,"g/m3")}),("k*[A]",K("1/d"))],{"kLa":("1/h",1.)}),"mixed")
C["kLa param 1/d"]=(Y([("kLa*([A]-Sat)",{"kLa":(2.,"1/d"),"Sat":(0.,"g/m3")})]),"d")
C["Henry kLa*(KH*p - A)"]=(Y([("kLa*([A]-KH*pg)",{"kLa":(2.,"1/h"),"KH":(0.,"mol/L/atm"),"pg":(1.,"atm")})],spp=(("A","mol/L"),("P","mol/L"))),"h")
C["arrhenius"]=(Y([("arrhenius(A0, Ea)*[A]",{"A0":(2.,"1/h"),"Ea":(0.,"J/mol")})]),"h")
C["theta^(T-20)"]=(Y([("k*theta**({T}-293.15)*[A]",{**K("1/h"),"theta":(1.07,"-")})]),"h")
C["mixed 1/d and 1/h"]=(Y([("k*[A]",K("1/d")),("k*[A]",K("1/h"))]),"mixed")
C["product two per-time /k"]=(Y([("k1*k2/k3*[A]",{"k1":(2.,"1/d"),"k2":(1.,"1/d"),"k3":(1.,"1/d")})]),"d")
C["product k1(1/h)*tau(h)*k(1/d)"]=(Y([("k1*tau*k*[A]",{"k1":(1.,"1/h"),"tau":(1.,"h"),"k":(2.,"1/d")})]),"d")
C["k 1/d with half-sat rate 1/h"]=(Y([("k*q/(Kq+q)*[A]",{"k":(4.,"1/d"),"q":(1.,"1/h"),"Kq":(1.,"1/h")})]),"d")
C["k with HRT in d"]=(Y([("[A]/tau",{"tau":(.5,"d")})]),"d")
C["k with tau in h"]=(Y([("[A]/tau",{"tau":(.5,"h")})]),"h")
C["ln2/thalf d"]=(Y([("log(2.0)/th*[A]",{"th":(.3465735902799726,"d")})]),"d")
C["min(k1,k2)"]=(Y([("min(k1,k2)*[A]",{"k1":(2.,"1/d"),"k2":(3.,"1/d")})]),"d")
C["max with unitless"]=(Y([("max(k1*[A],0.0)",{"k1":(2.,"1/d")})]),"d")
C["where"]=(Y([("where([A]>0.0,k1,k2)*[A]",{"k1":(2.,"1/d"),"k2":(3.,"1/d")})]),"d")
C["power [A]^n"]=(Y([("k*[A]**n",{**K("1/d"),"n":(1.0,"-")})]),"d")
C["sqrt(k1*k2)"]=(Y([("sqrt(k1*k2)*[A]",{"k1":(2.,"1/d"),"k2":(2.,"1/d")})]),"d")
C["diffusive area D/(L*L)"]=(Y([("D/(L*L)*[A]",{"D":(2.,"m2/d"),"L":(1.,"m")})]),"d")
C["mass transfer kf*av"]=(Y([("kf*av*[A]",{"kf":(1.,"m/h"),"av":(2.,"1/m")})]),"h")
C["velocity m/s in Sherwood ratio"]=(Y([("k*v/vr*[A]",{**K("1/d"),"v":(1.,"m/s"),"vr":(1.,"m/s")})]),"d")
C["velocity m/s sloppy factor"]=(Y([("k*(1+a*v)*[A]",{**K("1/d"),"v":(1.,"m/s"),"a":(0.,"-")})]),"d")
C["no units"]=(Y([("k*[A]",K(None))]),None)
C["units on K only"]=(Y([(mon,{"mu":(2.,None),"Ks":(1.,"g/m3")})]),None)
C["one unreadable, one 1/d"]=(Y([("k*[A]",K("per fortnight")),("k*[A]",K("1/d"))]),"d?")
C["one missing, one 1/d"]=(Y([("k*[A]",K(None)),("k*[A]",K("1/d"))]),"d")
C["species unit unreadable"]=(Y([("k*[A]",K("1/d"))],spp=(("A","weird"),("P","weird"))),"d")
C["species unit missing"]=(Y([("k*[A]",K("1/d"))],spp=(("A",""),("P",""))),"d")
C["k in g/gCOD/d"]=(Y([("q*[X]",{"q":(2.,"gCOD/gVSS/d")})]),"d")
C["k in g/(g.h)"]=(Y([("q*[X]",{"q":(2.,"g/(g.h)")})]),"h")
C["M-1 s-1"]=(Y([("k*[A]*[X]",{"k":(2.,"M-1 s-1")})],spp=(("A","mol/L"),("X","mol/L"),("P","mol/L"))),"s")
C["Q/V conditions"]=(Y([("{Qg}/V*[A]",{"V":(1.,"m3")}),("k*[A]",K("1/d"))],{"Qg":("m3/h",1.)}),"mixed")
C["exp(-k*age)"]=(Y([("k*exp(-kd*age)*[A]",{**K("1/d"),"kd":(0.,"1/h"),"age":(1.,"h")})]),"d")
C["shear G 1/s sloppy"]=(Y([("k*({G}/G0)**0.5*[A]",{**K("1/d"),"G0":(50.,"1/s")})],{"G":("1/s",50.)}),"d")
C["shear G no norm k*G**0.5"]=(Y([("k*{G}*[A]",{"k":(.02,"1/d")})],{"G":("1/s",100.)}),"d (sloppy)")
C["shear param sloppy k*G"]=(Y([("k*G*[A]",{"k":(.02,"1/d"),"G":(100.,"1/s")})]),"d (sloppy)")
C["flocculation ka [s0] G 1/s"]=(Y([("ka*{G}*[A]",{"ka":(1e-5,"-")})],{"G":("1/s",50.)}),"s")
C["power W dissip k*(1+{eps}/e0)"]=(Y([("k*{eps}/e0*[A]",{**K("1/d"),"e0":(1.,"W/m3")})],{"eps":("W/m3",1.)}),"d")
