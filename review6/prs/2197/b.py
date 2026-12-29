exec(open("2197/a.py").read().split('if __name__')[0])
r=np.random.default_rng(3); n={}
for k in range(14):
  t=r.dirichlet([.7]*3)[:2]; s=r.dirichlet([1]*3)[:2]; s=np.round(np.clip(s,.02,.9),2); s=s/max(1.,s.sum()/.98)
  for me in ("lbfgsb","gauss_newton"):
    ok=fit(f"{k} truth {t.round(3)} start {s.round(3)}",{"s.a":float(t[0]),"s.b":float(t[1])},start=tuple(map(float,s)),method=me,quiet=True); n.setdefault(me,[]).append(ok)
print({k:(sum(map(bool,v)),len(v)) for k,v in n.items()})
