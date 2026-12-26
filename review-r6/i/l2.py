"""LaTeX of a shipped rate against the rate it is printed for."""
import aquakin
from aquakin.core.parser import parse_rate_expression as p
from aquakin.utils.latex import to_latex
L=aquakin.load_model("asm2d_tud").petersen_matrix()
bad=[(r,t) for r,t in zip(L.reactions,L.rate_latex) if r'[\mathrm{XS}]/[\mathrm{XH}] + [\mathrm{XPAO}]' in t]
print(len(bad),'reactions:',[r for r,_ in bad]); print(bad[0][1])
XS,XH,XPAO,KX=50.,1000.,500.,0.1
print('model   (XS/(XH+XPAO))/(KX+XS/(XH+XPAO)) =',round((XS/(XH+XPAO))/(KX+XS/(XH+XPAO)),4))
print('printed (XS/XH+XPAO)/(KX+XS/XH+XPAO)    =',round((XS/XH+XPAO)/(KX+XS/XH+XPAO),4))
for e,right in (("pH_switch(pKa+1)","pH - (pKa+1)"),("pH_inhibit(a-b,c)","c-(a-b)"),("arrhenius(A+B,Ea)","(A+B)exp"),("inhibition_ratio([X],[Y]+[Z],K)","X/(Y+Z)")):
    try: print(e,'->',to_latex(p(e)),'| right:',right)
    except Exception as x: print(e,x)
