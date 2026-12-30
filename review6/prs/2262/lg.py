# a sweep that stays washed out for several points before it returns
exec(open("2262/ch.py").read().split('if __name__')[0]); n0=p.steady_state(params=base,y0=y0).state
def go(tag,seq):
  y=n0; o=[]
  for q in seq+[base]:
    prev=y; r=p.steady_state(params=q,y0=y); y=r.state; u=p.named_state(y)["tank5"]; o.append(f"{float(u['XB_A']):.1e}{'' if r.converged else ' (not conv)'}")
  e,st,tt=bdf(prev,base); d=D(y,e); print(f"{tag:30s} {'right' if d<3e-2 else 'WRONG'} conv {bool(r.converged)} {r.method} | XB_A along the chain",o,"in time",f"{float(p.named_state(e)['tank5']['XB_A']):.3g}",flush=True)
mu=lambda a:S(".muA",lambda v:v*a); kl=lambda a:S(".kla",lambda v:v*a); uf=lambda w:S("underflow_Q",lambda v:v+w); T_=lambda d:S(".T",lambda v:v+d)
for k in (1,2,3,4,6): go(f"muA x0.4, {k} times",[mu(.4)]*k)
go("muA .5 .4 .3 .4 .5",[mu(a) for a in(.5,.4,.3,.4,.5)]); go("kla .1 .08 .06 .08 .1",[kl(a) for a in(.1,.08,.06,.08,.1)]); go("underflow 1500..4000..1500",[uf(w) for w in(1500.,2500.,4000.,2500.,1500.)]); go("T -10 -12 -14 -12 -10",[T_(d) for d in(-10,-12,-14,-12,-10)])
