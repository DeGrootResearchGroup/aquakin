exec(open("1966/pre.py").read())
for d in("oldtpl","newproj"):
    p=Plant.from_spec(f"1966/{d}/flowsheet.yaml"); r=p.steady_state(); s=PlantSolution(t=jnp.zeros(1),state=r.state[None],plant=p,params=p.default_parameters()); st=s.stream("effluent"); m=st.model; q=p.default_parameters(); print(d,[(n,float(q[p.parameter_index("asm1."+n)]),float(m.default_parameters()[m.param_index[n]])) for n in("i_XB","i_XP","f_P")],{c:round(float(np.asarray(st.C_named(c))[-1]),5) if 1 else 0 for c in("SNH","SND","XND","XB_H","XB_A","XP","XI")}); 
    ev=p.evaluate(s); print({k:round(v["mean"],5) for k,v in ev.effluent.items()})
