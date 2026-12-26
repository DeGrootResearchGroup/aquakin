import aquakin
from aquakin.core.parser import parse_rate_expression as p
from aquakin.utils.latex import to_latex
for e in ("monod_ratio([XPP]+[XPHA],[XPAO]+[XH],K)","monod_ratio([XPP]/[XH],[XPAO]*2,K)","-(1/14+a)*b","a-(b-c)","a/(b*c)/d","(a+b)^2","(a/b)^2","(-a)^2","-a^2","a^b^c","(a*b)^c","a*-b","a-(-b)","2*(-(a+b))","exp(a)^2","sqrt(a)^2","monod([S],K)^2","arrhenius(A+B,Ea)","pH_inhibit(a-b,c)","a-b+c","a-(b+c)","1234567.8*a","1e-12*a","(1-Y_H)/(2.86*Y_H)","a*(b/c)","log(a)^2","max(a,b)^2","(a^b)^c","pH_switch(pKa+1)","b_H_O2*a"):
    try: print(f"{e:45}",to_latex(p(e)))
    except Exception as x: print(e,'EXC',x)
from aquakin.core.petersen import petersen_matrix
m=aquakin.load_model('asm1').petersen_matrix(); print(m.to_markdown().splitlines()[2][:200]); print(m.to_latex(values=True).splitlines()[3][:200])
print('-----')
for e in ("(a+b)**2","(a/b)**2","(-a)**2","-a**2","a**b**c","(a*b)**c","exp(a)**2","monod([S],K)**2","(a**b)**c","2**(a-b)","log(a)**2","monod([S]+[X],K)","1-monod([S],K)"):
    try: print(f"{e:45}",to_latex(p(e)))
    except Exception as x: print(e,'EXC',x)
import re,sympy
for mn,rn in (("asm2d_tud",None),):
    m=aquakin.load_model(mn); L=m.petersen_matrix()
    for r,rate,lt in zip(L.reactions,L.rates,L.rate_latex):
        if 'XH}] + [\\mathrm{XPAO}]' in lt: print(mn,r,'| written:',rate,'|',lt[:330]); break
    print(sum('XH}] + [\\mathrm{XPAO}]' in lt for lt in L.rate_latex),'of',len(L.reactions),'reactions')
