import warnings; warnings.simplefilter('ignore')
import aquakin,numpy as np
from aquakin.plant.model_sets import matrix_at,petersen_document
m=aquakin.load_model('asm1'); names=[p for p in m.parameters] if hasattr(m,'parameters') else None
def cell(d,r,s): 
    i=[x['name'] for x in d['species']].index(s); return [q for q in d['reactions'] if q['name']==r][0]
a=matrix_at('asm1',None,None,{}); b=matrix_at('asm1',None,None,{'Y_H':.5}); print(petersen_document(m)==a)
v=lambda d:np.array([[float(c['value']) if c['value'] else 0. for c in r['cells']] for r in d['reactions']]) if 'cells' in d['reactions'][0] else d['reactions'][0]
x=v(b); y=np.asarray(m.stoich_matrix_at(m.parameter_values({'Y_H':.5}))) if hasattr(m,'stoich_matrix_at') else None; print(type(x), None if y is None else np.abs(x-y).max(), (v(a)!=v(b)).sum() if not isinstance(x,dict) else x.keys())
for bad in ({'nope':1.},{'Y_H':'abc'}):
    try: matrix_at('asm1',None,None,bad); print('accepted',bad)
    except Exception as e: print(type(e).__name__,str(e)[:120])
