from gp import *
for n,b in ALL.items():
    p=b(); print(n,p.parameter_names()); s=p.solve((0.,2.),jnp.linspace(0,2,9)); e=p.stream(s,'effluent'); print(np.asarray(e.Q),np.asarray(e.C).T); print(p.state_names())
