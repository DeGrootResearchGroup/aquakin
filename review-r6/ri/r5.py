# double subscripts in emitted table per shipped model; and how the plain (unparenthesised) edge cases print; two-word check of growth/decay for X_h2
import aquakin,re
from aquakin.core.parser import parse_rate_expression as p
from aquakin.utils.latex import to_latex
for e in ("pH_switch(pKa+1)","pH_inhibit(a-b,c)","arrhenius(A+B,Ea)","inhibition_ratio([X],[Y]+[Z],K)","monod_ratio([X]+[Z],[Y],K)","monod_ratio([X],[Y]*h,K)","pH_switch(0-x)"):
    try: print(e,'->',to_latex(p(e)))
    except Exception as x: print(e,'EXC',x)
for mn in ('asm1','asm2d','asm3','adm1','asm2d_tud','ozone_bromate'):
    P=aquakin.load_model(mn).petersen_matrix(); bad=set()
    for l in P.rate_latex:
        s=re.sub(r'\\mathrm\{[^}]*(\{[^}]*\})*[^}]*\}|\\mathit\{[^}]*\}','',l); bad|=set(re.findall(r'\b[A-Za-z]\w*_\w+_\w+',s))
    print(mn,'double subscripts',len(bad),sorted(bad)[:5])
print(aquakin.load_model('asm2d_tud').petersen_matrix().to_latex()[:300])
