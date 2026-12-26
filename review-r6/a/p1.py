from lib import *
B="""
model: {{name: t{meta}}}
species:
  - {{name: A, units: g/m3, default_concentration: {ca}}}
  - {{name: B, units: g/m3}}
{extra}
parameters:
  k: {{value: {k}, units: {u}}}
{pextra}
reactions:
  - name: r
    rate: "{rate}"
    stoichiometry: {st}
"""
def b(meta="",ca="2.0",extra="",k="0.1",u="1/d",pextra="",rate="k*[A]",st="{A: -1, B: 1}"):
    return B.format(meta=meta,ca=ca,extra=extra,k=k,u=u,pextra=pextra,rate=rate,st=st)
show("base",b(),lambda m:(dc(m),m.time_unit))
for k in ["1e-1","0,1","1/10","10%",".1","1_0","yes","true","null","~","'0.1'","010","0x10","1e-1 ","+.1","0.1 1/d","[0.1]","1d-1","0.1f"]: show("k="+k,b(k=k))
for k in ["1e-1","null","-1","'2'","2 g","0o10"]: show("ca="+k,b(ca=k))
for u in ["1/d","d-1","1/day","1/days","per day","1/hr","1/hour","1/h","/d","d^-1","1/sec","1/min","1/m","s-1","min-1","D-1","1/(d)","day-1","1/month","1/a","1/week","1/yr","d⁻¹","null","1/d (20 C)"]:
    show("u="+u,b(u=f"\"{u}\"" if u!="null" else u),lambda m:(m.time_unit,m.check_units()))
for r in ["k*A","k*[A]^2","k*[A]**2","-k*[A]","k*[ A ]","k*[A]*-1","k*-[A]**2","2**3**2*[A]","k*[A]/2*3","k*[A]/2/4","-2**2*[A]","k [A]","2[A]","k*[A]**-1","k×[A]","k*[a]","k.x*[A]","K*[A]","k*[A]//2","max([A],1,3)","min([A],1,3)","log10([A])","ln([A])","abs([A])","pow([A],2)","Monod([A],k)","monod(k,[A])","1e3*[A]","1E+1*[A]","1.e1*[A]","1e*[A]","if [A]>1","k*{A}","k*(A)","e*[A]","pi*[A]","tanh([A])","k*[A] # c","k * [A]\\n + 1"]:
    show("rate="+r,b(rate=r))
for st in ["{A: -1, B: 0}","{A: 0, B: 0}","{A: '-1', B: '1'}","{A: -1, B: null}","{A: -1, B: }","{A: -1, B: 1, B: 2}","{A: -1, B: 1/3}","{A: -1, B: k}","{A: -1, B: -k**2}","{A: -1, B: '1 + '}","{A: -1, B: auto}","{A: -1, B: Auto}","{A: -1, B: true}","{A: -1, B: 1e-3}","{A: -1, b: 1}","{A: -1, B: '1,5'}","{A: -1, B: 1:2}","{A: -1, B: min(1,2)}","{A: -1, B: .5}","{A: -1, B: '½'}","{A: -1, B: − 1}","[A, B]"]:
    show("st="+st,b(st=st))
