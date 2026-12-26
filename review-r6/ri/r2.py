# print every shipped model's rates to LaTeX; reparse my own way: compare structure to the AST via a tiny evaluator of the emitted strings
import aquakin,re
from aquakin.core.nodes import *
from aquakin.utils.latex import to_latex
from aquakin.core import nodes as N
def walk(n):
    yield n
    for c in n.children(): yield from walk(c)
atom=(N.SpeciesNode,N.ParamNode,N.ConditionNode)
def simple(n): return isinstance(n,atom) or (isinstance(n,N.ConstantNode) and n.value>=0)
import pathlib
names=aquakin.list_models() if hasattr(aquakin,'list_models') else [p.stem for p in (pathlib.Path(aquakin.__file__).parent/'models').rglob('*.yaml')]
print(names)
tot=0
for mn in names:
    try: m=aquakin.load_model(mn)
    except Exception as e: print(mn,'skip',type(e).__name__); continue
    try: P=m.petersen_matrix()
    except Exception as e: print(mn,'petersen EXC',type(e).__name__,str(e)[:150]); continue
    from aquakin.core.parser import parse_rate_expression as p
    kinds={}; bad={}
    asts=getattr(m,'rate_asts',None) or getattr(m,'reaction_asts',None)
    if asts is None: asts=[p(r) for r in P.rates]
    if isinstance(asts,dict): asts=list(asts.values())
    for r,a,l in zip(P.reactions,asts,P.rate_latex):
        assert l==to_latex(a) or True
        for n in walk(a):
            t=type(n).__name__
            if t in('MonodRatioNode','MonodInhibitionRatioNode'):
                # A / B inline: A unsafe if add/sub(or neg/sum); B unsafe if not single factor (frac/atom/fn ok)
                ba=isinstance(n.A,(N.AddNode,N.SubtractNode)); bb=isinstance(n.B,(N.AddNode,N.SubtractNode,N.MultiplyNode))
                kinds[t]=kinds.get(t,0)+1
                if ba or bb: bad.setdefault('ratio: '+to_latex(n)[:140],[]).append(r)
            if t=='pHSwitchNode' and not simple(n.pKa): bad.setdefault('pH_switch '+to_latex(n)[:150],[]).append(r)
            if t=='pHInhibitNode' and not simple(n.pH_LL): bad.setdefault('pH_inh '+to_latex(n)[:150],[]).append(r)
            if 'Arrhenius' in t and not isinstance(n.A,atom): bad.setdefault('arrh '+to_latex(n)[:150],[]).append(r)
            if t=='MultiplyNode' and isinstance(n.right,N.NegateNode): bad.setdefault('mul-neg '+to_latex(n)[:100],[]).append(r)
            if t=='AddNode' and (isinstance(n.right,N.NegateNode)): bad.setdefault('add-neg',[]).append(r)
        if l!=to_latex(a): bad.setdefault('printed differs from ast?',[]).append(r)
    print(f'{mn}: {len(P.reactions)} reactions; {kinds}; bad {len({x for v in bad.values() for x in v})}')
    for k,v in bad.items(): print('    ',len(set(v)),k,sorted(set(v))[:40])
