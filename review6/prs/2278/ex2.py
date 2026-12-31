# each organism set to zero in every unit: is its rate exactly zero there?
exec(open("2262/l.py").read().split("f=np.asarray(p.derivative")[0])
import itertools; rng=np.random.default_rng(0)
idn=[(int(v),u,s.split(".")[-1]) for u,d in p.named_state(jnp.arange(y0.size,dtype=float)).items() for s,v in d.items()]
G=jax.jit(lambda z:p.derivative(z,params=p._coerce_params(base)))
fl=np.asarray(p.compile()._steady_scale_floor(y0,None)); print(which,"n",y0.size,"named",len(idn),"floor",fl.min(),fl.max())
org=sorted({s for _,_,s in idn if s.split(".")[-1].upper().startswith("X")})
for s in org:
  ix=[i for i,_,t in idn if t==s]; bad=0.;nz=0
  for k in range(4):
    y=np.asarray(y0)*(1 if k==0 else rng.uniform(.3,2,y0.size)); y[ix]=0; f=np.asarray(G(jnp.asarray(y)))[ix]; nz=max(nz,int((f!=0).sum())); bad=max(bad,np.abs(f).max())
  print(f"  {s:10s} units {len(ix):3d} nonzero {nz:3d} largest {bad:.1e}")
