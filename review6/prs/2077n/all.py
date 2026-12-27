exec(open("2077n/m.py").read())
which=sys.argv[1].split(",")
for n in which:
    def f():
        m=aquakin.load_model(n); ob=[s for s,k in nitrogen_forms(m).items() if k=="oxidized"]; o=ox(m)
        ob=ob
        kw=[{}]+([{"nitrate_species":"SNO"}] if n=="asmn_n2o" and "knbase" in aquakin.__file__ else [])
        p=build(m); held=p.units["nitrate_control"].measured_species
        try: r=p.steady_state(); y=r.state; how="PTC"
        except Exception as e: r=p.run_to_steady_state(); y=r.state; how="run "+str(getattr(r,"converged",None))
        C=p.named_state(y)["tank2"]; E={s:float(v) for s,v in zip(m.species,p.outputs_at(0.,y)[("clarifier","overflow")].C)} if ("clarifier","overflow") in p.outputs_at(0.,y) else {}
        if not E: print(list(p.outputs_at(0.,y))[:30])
        return f"holds {held} | oxidized {ob} tank 2 {[round(float(C[s]),4) for s in ob]} sum {sum(float(C[s]) for s in ob):.5f} | Qa {float(p.signals_at(0.,y)['bsm1_Qa']):.0f} | effluent NH {E.get('SNH',E.get('SNH4')) :.4f} N2O {E.get('SN2O')} NOx {sum(E[s] for s in ob):.3f} | {how}"
    tr(n,f); jax.clear_caches()
