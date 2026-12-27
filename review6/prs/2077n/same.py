exec(open("2077n/m.py").read())
h=lambda x:hashlib.sha256(np.asarray(x).tobytes()).hexdigest()[:16]
import yaml
for s in ("ideal","benchmark"):
    for m in (None,aquakin.load_model("asm1")):
        p=build_bsm1_closed_loop(m,sensors=s); a=p.units["tank1"].model; feed(p,a); r=p.steady_state(); y=r.state
        d=p.solve((0,.5),t_eval=jnp.linspace(0,.5,6),y0=y*1.05); print(s,m and m.name,"steady",h(y),"Qa",float(p.signals_at(0.,y)["bsm1_Qa"]),"dyn",h(d.state),"spec",h(np.frombuffer(yaml.safe_dump(p.to_spec().model_dump() if hasattr(p.to_spec(),"model_dump") else str(p.to_spec()),default_flow_style=False).encode(),np.uint8)),"params",h(p.default_parameters()),flush=True)
