"""1. RIGHT pattern, huge cancelling terms: X and S exchange at rate k (up to 1e10/d), M reads X. Round-off mismatch of the reverse check. 2. The same with the entry (M, X) missed: is it seen, and is d(M)/d(kx) right? RIGHT: dense. MODE rev / fwd."""
import sys,vjp; from aquakin.integrate import pattern_miss as _P; import os; _P.PATTERN_MISMATCH=float(os.environ.get('PM','1e-9')); MODE=sys.argv.pop(1)
from small import *
if MODE=='rev': vjp.patch()
if MODE=='head': pass
if MODE=='sysw': vjp.patch(sysw=1e-5)
if MODE=='ad': vjp.patch(ad=True)
if MODE=='rev2': vjp.patch(kap=True)
if MODE=='rec': vjp.patch(record=True)
KEEP[0]=True
ex=lambda k:(lambda t,s,d:d.at[X].add(-k*(s[X]-s[Sx])).at[Sx].add(k*(s[X]-s[Sx])).at[M].add(.2*s[X]))
for k in(1.,1e8,1e9,1e10,1e11):
    vjp.REC.clear(); DROP[:]=[] if MODE=='rec' else [(M,X)]
    try: go(f'{MODE} exchange {k:g}',lambda:mk(ex(k)),rt=1e-7)
    except Exception as e: print(TREE,k,type(e).__name__,str(e)[:160],flush=True)
    if MODE=='rec': print(TREE,'   right pattern, exchange',k,'largest mismatch',max(vjp.REC,default=None),flush=True)
