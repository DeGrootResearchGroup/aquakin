from lib import *
from aquakin.core.parser import parse_rate_expression as pr
from aquakin.utils.latex import to_latex
for e in ["-(a-b)","a-(b-c)","a/(b*c)","a/b/c","a/(b/c)","(a**b)**c","a**b**c","-a**2","(-a)**2","(a+b)*c","a*(-b)","a-(-b)","2*3","2**3","a*-b","(a*b)**2","(a/b)**2","monod([A],K)**2","exp(a)**2","sqrt(a)**2","a**(b+c)","10**({pH}-14)","min(a,b,c)","a+-b","(-a)*b","-(a*b)","-(a+b)","[NH4+]*[SO4-2]","1e-5*a","1.5e8*a","(a-b)-(c+d)","safe_div(a,b)**2","log(a)**2","arrhenius(a,b)","pH_inhibit(6,7)","a*(b/c)","(a+b)/c*d","a/(-b)", "2*10**3","3*2","a*2","2*(3*a)","1e-5**2","(1/2)**a"]:
    print(f"{e:28s} {to_latex(pr(e))}")
