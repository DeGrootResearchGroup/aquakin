"""Rate kx only moves X into S (nothing else happens to them). Output c(X+S) + M, M made from X (0.2 X): the entry (M, X) is missed. d/dkx is M's part alone, while kappa of X and S is ~ c. RIGHT: dense, the same for every c."""
import re; open('trace2.yaml','w').write(re.sub(r'stoichiometry: \{X: -1\}','stoichiometry: {X: -1, S: 1}',open('trace.yaml').read()).replace('ks: {value: 1.0','ks: {value: 0.0'))
import aquakin; _l=aquakin.load_model_from_file; aquakin.load_model_from_file=lambda f:_l(str(f).replace('trace.yaml','trace2.yaml'))
src=open('drip.py').read(); src=src[:src.index("for k in(1e-5")]; exec(src)
for c in(1.,1e4,1e6,1e7,1e8): run_(f'out {c:g}(X+S)+M',lambda t,s,d:d.at[M].add(.2*s[X]),lambda s,c=c:c*(s[X]+s[Sx])+s[M],'trace.kx')
