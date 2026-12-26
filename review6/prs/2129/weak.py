import numpy as np,aquakin,warnings; warnings.simplefilter('ignore')
from fractions import Fraction as Fr
from aquakin.integrate.experiment_design import design_criterion as dc
print(aquakin.__file__)
# subset [a,b]; nuisance c almost parallel to a, d unseen or not; exact retained fraction eps
for un in (0,1):
  for eps in (1e-6,1e-8,1e-9,3e-10,1.5e-10,0.7e-10,1e-11,1e-12):
    row=[]
    for sc in (1,1e-9,1e6):
        J=np.array([[1.,0,1,0],[0,1.,0,0],[0,0,0,0.],[np.sqrt(eps),0,0,0],[0,0,0,0 if un else 1.]])*np.array([sc,1,1e3,1])
        X=[[Fr(float(x)) for x in r] for r in J]; F=[[float(sum(r[i]*r[j] for r in X)) for j in range(4)] for i in range(4)]
        e=lambda i,j:sum(r[i]*r[j] for r in X)
        info=e(0,0)-e(0,2)**2/e(2,2); right=float(np.log(float(info)))+0.0
        try: g=float(dc(np.array(F),criterion='D',names=list('abcd'),subset=['a','b']))
        except Exception as ex: g=type(ex).__name__+str(ex)[:80]
        row.append((g if isinstance(g,str) else round(g,5),round(right,5)))
    print('d unseen' if un else 'd seen',eps,row)
