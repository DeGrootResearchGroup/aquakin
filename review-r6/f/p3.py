exec(open("p1.py").read().split("@block")[0])
warnings.simplefilter("ignore",ResourceWarning)
def cond(m,**o):
    c={k:jnp.array([float(v)]) for k,v in m.default_conditions().items()} if isinstance(m.default_conditions(),dict) else {k:jnp.asarray(v) for k,v in m.default_conditions().fields.items()}
    c.update({k:jnp.array([float(v)]) for k,v in o.items()}); return c
@block
def eq_units():
    src=open("p2.py").read(); i=src.index("def bounded_units"); body=src[i:]; exec(body,globals()); globals()["bounded_units"]()
SIMPLE="""
model: {{name: x, description: d}}
species:
  - {{name: A, units: g/m3, default_concentration: 10}}
  - {{name: B, units: g/m3, default_concentration: 0}}
conditions: [{{name: T, units: {u}, default: {d}}}]
parameters:
  Ea: {{value: 50000, units: J/mol}}
  k: {{value: 2.0e9, units: 1/d}}
  k2: {{value: 0.3, units: 1/d, temperature: {{theta: 1.07, ref_T: {r}}}}}
expressions: {{f: "arrhenius(k, Ea)"}}
reactions:
  - {{name: r1, rate: "f*[A]", stoichiometry: {{A: -1, B: 1}}}}
  - {{name: r2, rate: "k2*[A] + arrhenius(2*k, Ea)*[A]", stoichiometry: {{A: -1, B: 1}}}}
"""
@block
def celsius():
    a=load(SIMPLE.format(u="K",d=293.15,r=293.15)); b=load(SIMPLE.format(u="degC",d=20.,r=20.))
    for T in (5.,20.,35.):
        ra=a.rates(a.default_concentrations(),a.default_parameters(),{"T":jnp.array([T+273.15])},0); rb=b.rates(b.default_concentrations(),b.default_parameters(),{"T":jnp.array([T])},0); print(T,ra,rb,ra-rb)
    print(b.to_latex())
    print([c(b.default_concentrations(),b.default_parameters(),{"T":jnp.array([35.])},0) for c in b.rate_callables] if hasattr(b,"rate_callables") else "")
@block
def petersen():
    for n in aquakin.available_models() if hasattr(aquakin,"available_models") else __import__("aquakin.schema.loader",fromlist=["x"]).shipped_model_names():
        m=aquakin.load_model(n); P=m.petersen_matrix(); assert np.array_equal(P.coefficients,np.asarray(m.compute_stoich(m.default_parameters())))
        # written evaluated by python eval
        env={p:float(v) for p,v in zip(m.parameters,m.default_parameters())}
        bad=[]
        for i,r in enumerate(P.reactions):
            loc={k[len(r)+1:]:v for k,v in env.items() if k.startswith(r+".")}
            for j,t in enumerate(P.written[i]):
                if t and t!="auto":
                    v=eval(t,{"__builtins__":{}},{**{k:v for k,v in env.items() if "." not in k},**loc})
                    if abs(v-P.coefficients[i,j])>1e-9*max(1,abs(v)): bad.append((r,P.species[j],t,v,P.coefficients[i,j]))
        P.to_latex(); P.to_latex(True); P.to_markdown(); P.to_markdown(True)
        cons=[]
        try: cons=m.check_conservation()
        except Exception as e: cons=repr(e)[:80]
        print(n,P.coefficients.shape,bad,cons,len(m.check_units()))
@block
def sets():
    for n in __import__("aquakin.schema.loader",fromlist=["x"]).shipped_model_names():
        for s in aquakin.parameter_sets(n):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always"); m=aquakin.load_model(n,parameter_set=s.name)
            b=aquakin.load_model(n); P=m.default_parameters()
            bad=[(k,v.value,float(P[m.param_index[k]])) for k,v in s.values.items() if float(P[m.param_index[k]])!=v.value]
            tc={i:(np.exp(l),r) for i,l,r,_ in m.temperature_corrections}; tb={i:(np.exp(l),r) for i,l,r,_ in b.temperature_corrections}
            nt=[(k,v.temperature,v.theta) for k,v in s.values.items() if v.temperature not in (None,20.) and m.param_index[k] not in tc and v.temperature!=20.]
            print(n,s.name,len(s.values),"bad",bad,"uncorrected-nonref",nt[:6],len(nt),[str(x.message)[:90] for x in w], "bounds",[ (k,v.value,m.parameter_bounds.get(k)) for k,v in s.values.items() if (bd:=m.parameter_bounds.get(k)) and not bd[0]<=v.value<=bd[1]] if hasattr(m,"parameter_bounds") else "")
@block
def oldnew_rates():
    import re
    for f in sorted((D/"old/models").glob("*.yaml")):
        t=f.read_text(); 
        q=D/"oldfix"; q.mkdir(exist_ok=True)
        # give T a unit
        t2=re.sub(r"(- \{?name: T,?)(.*default: )(\d+\.?\d*)",lambda k:k[0] if "units" in k[2] else f"{k[1]} units: {'K' if float(k[3])>200 else 'degC'},{k[2].lstrip(',')}{k[3]}",t)
        if t2==t and "name: T" in t: t2=re.sub(r"(\n(\s*)- name: T\n)",r"\1\2  units: K\n",t)
        (q/f.name).write_text(t2)
        try: o=aquakin.load_model_from_file(q/f.name)
        except Exception as e: print(f.stem,"ERR",str(e)[:300]); continue
        n=aquakin.load_model(f.stem)
        if o.species!=n.species: print(f.stem,"species differ",len(o.species),len(n.species)); continue
        C=n.default_concentrations(); r1=o.dCdt(C,o.default_parameters(),cond(o),0); r2=n.dCdt(C,n.default_parameters(),cond(n),0)
        d={s:(float(a),float(b)) for s,a,b in zip(n.species,r1,r2) if abs(a-b)>1e-3*max(abs(a),abs(b),1e-12)}
        so,sn=np.asarray(o.compute_stoich(o.default_parameters())),np.asarray(n.compute_stoich(n.default_parameters()))
        sd=[(n.reaction_names[i],n.species[j],so[i,j],sn[i,j]) for i,j in zip(*np.where(np.abs(so-sn)>1e-9))] if so.shape==sn.shape else "shape"
        pv=[(p,float(o.default_parameters()[o.param_index[p]]),float(n.default_parameters()[n.param_index[p]])) for p in n.parameters if p in o.param_index and float(o.default_parameters()[o.param_index[p]])!=float(n.default_parameters()[n.param_index[p]])]
        try:
            co,cn=o.composition(),n.composition(); cd={s:(co[s],cn[s]) for s in cn if any(abs(co[s].get(k,0)-cn[s].get(k,0))>1e-6 for k in {*co[s],*cn[s]})}
        except Exception as e: cd=repr(e)[:100]
        print(f.stem,"dC",list(d.items())[:5],len(d),"| stoich",sd[:4] if sd!="shape" else sd,len(sd),"| par",pv[:8],"| comp",list(cd.items())[:3] if isinstance(cd,dict) else cd)
