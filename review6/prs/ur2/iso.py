src=open("mixed.py").read().split("R=None; out={}")[0]; exec(src)
def st(*a):
    P=plant(*a); s=P.solve((0.,3.),t_eval=jnp.array([0.,3.]),rtol=1e-9); return {n:np.asarray(P.stream(s,f"{n}.out").C)[-1]/np.asarray(cv(P.stream(s,f"{n}.out").model)) for n in("a1","a2")},P
R,_=st(g,g,g,g)
for lab,a in {"all mgCOD":(MC,MC,MC,MC),"tank1 mgCOD":(MC,g,g,g),"tank2 mgCOD":(g,MC,g,g),"feed mgCOD":(g,g,g,MC),"tank1 mgCOD, settler mg":(MC,g,MG,g),"tank1 mg":(MG,g,g,g),"settler mgCOD":(g,g,MC,g)}.items():
    x,P=st(*a); print(lab,{n:{g.species[i]:(round(float(R[n][i]),4),round(float(x[n][i]),4)) for i in range(g.n_species) if abs(R[n][i]-x[n][i])>1e-5*(abs(R[n][i])+1e-6)} for n in x})
print({s:(g.species_units[s],MC.species_units[s],MG.species_units[s]) for s in g.species})
x,P=st(MC,g,MG,g)
for c in P.connections: print(c.from_unit,c.to_unit,type(getattr(c,"translator",None)).__name__, getattr(getattr(c,"translator",None),"factors",None))
