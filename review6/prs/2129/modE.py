import itertools; src=open('alg.py').read().split("N='abcd'")[0]; exec(src)
from aquakin import design_from_candidates
r=np.random.default_rng(7); N=['a','b','c','d']; sub=['a','b']
for trial in range(8):
    J=r.integers(-3,4,(9,4)); J[:,3]=J[:,2] if trial%2 else 0
    if trial>=4: J[::2,2]=0
    F=np.array([np.outer(j,j) for j in J]).astype(float); al={s:crit(exact(J[list(s)],[1]*4,[0,1]),'modified_E') for s in itertools.combinations(range(9),4)}
    o=design_from_candidates(F,budget=4,names=N,criterion='modified_E',subset=sub); s=tuple(np.flatnonzero(o.counts)); lt={k:crit(exact(J[list(k)],[1]*4,[0,1]),'modified_E') for n in (1,2,3) for k in itertools.combinations(range(9),n)}
    print(trial,'GOT',[int(x) for x in s],o.value,'exact score of it',al.get(s,lt.get(s)),'best of 4',min(al.values()),'best of up to 4',min([*al.values(),*lt.values()]))
