exec(open("2062/d.py").read().split("def ks(d,s)")[0].split("def ed()")[0]); src=open("2062/d.py").read(); exec(src[src.index("sb=lambda"):src.index("def sbr()")])
p=one(sb(),m,Q=500.)
for T in (1.,5.):
    for step in (1/96,1/24,1/12):
        n=int(round(T/step))+1; g=EvaluationSettings(grid_factor=.4,window=(T-1,T)); s=p.solve((0,T),t_eval=jnp.linspace(0,T,n),rtol=1e-7); ev=evaluate_plant(p,s,settings=g); f=p.solve((0,T),t_eval=jnp.linspace(0,T,int(T*6400)+1),rtol=1e-7); e2=evaluate_plant(p,f,settings=g)
        print("day",T,"saved every",round(step*24*60),"min: direct",ev.carbon.direct_n2o,"RIGHT",e2.carbon.direct_n2o,"total",ev.carbon.total_co2e,"RIGHT",e2.carbon.total_co2e,[x for x in ev.notes if "save" in x or "carbon" in x or "coarse" in x],flush=True)
