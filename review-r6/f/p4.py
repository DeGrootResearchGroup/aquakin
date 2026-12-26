exec(open("p1.py").read().split("@block")[0])
warnings.simplefilter("ignore",ResourceWarning)
BASE="""
model: {name: base, description: d}
species:
  - {name: A, units: g/m3, default_concentration: 10}
  - {name: B, units: g/m3, default_concentration: 1}
  - {name: E, units: g/m3, default_concentration: 1}
parameters:
  k: {value: 1.0, units: 1/d}
  kb: {value: 0.5, units: 1/d}
reactions:
  - {name: r1, rate: "k*[A]", stoichiometry: {A: -1, B: 1, E: 0.5}}
  - {name: r2, rate: "kb*[B]", stoichiometry: {B: -1, E: 1}}
"""
(D/"tmp").mkdir(exist_ok=True); (D/"tmp"/"base.yaml").write_text(BASE)
def der(t,nm="d1"):
    p=D/"tmp"/f"{nm}.yaml"; p.write_text(textwrap.dedent(t)); return aquakin.load_model_from_file(p)
def show(m): print(m.species,m.reaction_names,np.asarray(m.compute_stoich(m.default_parameters())).tolist())
def tryd(label,t,nm="d1"):
    try: print(label,end=": "); m=der(t,nm); show(m); return m
    except Exception as e: print("REFUSED",type(e).__name__,str(e).replace("\n"," ")[:260])
@block
def inh():
    H="model: {name: v, extends: base.yaml}\n"
    tryd("remove species",H+"remove: {species: [E]}")
    tryd("remove+redeclare",H+"remove: {species: [E]}\nspecies: [{name: E, units: g/m3, default_concentration: 5}]")
    tryd("remove+use in own",H+"remove: {species: [E]}\nreactions: [{name: r1, stoichiometry: {E: 2}}]")
    tryd("remove rxn+redefine",H+"remove: {reactions: [r2]}\nreactions: [{name: r2, rate: 'kb*[A]', stoichiometry: {A: -2}}]")
    tryd("override rate only",H+"reactions: [{name: r2, rate: '2*kb*[B]'}]")
    tryd("null coeff",H+"reactions: [{name: r2, stoichiometry: {E: null}}]")
    tryd("null absent",H+"reactions: [{name: r2, stoichiometry: {A: null}}]")
    tryd("null in new rxn",H+"reactions: [{name: r9, rate: 'k*[A]', stoichiometry: {A: null, B: 1}}]")
    tryd("lvl1",H.replace("name: v","name: d1")+"remove: {species: [E]}","d1")
    tryd("lvl2 readd",  "model: {name: v2, extends: d1.yaml}\nspecies: [{name: E, units: g/m3, default_concentration: 5}]","d2")
    tryd("remove param",H+"remove: {parameters: [kb], reactions: [r2]}")
    tryd("remove twice",H+"remove: {species: [E, E]}")
    tryd("remove str",H+"remove: {species: E}")
    tryd("remove unknown block",H+"remove: {speciess: [E]}")
@block
def limiter():
    t="""
    model: {name: asm2v, extends: asm2d}
    positivity_limiter: {exclude: [XTSS, SALK]}
    """
    tryd("excl SALK",t)
    m=aquakin.load_model("asm2d_chemp"); print(m.positivity_threshold,m.positivity_thresholds,[m.species[i] for i in m.positivity_excluded])
    from aquakin.core.positivity import limiter_thresholds; print(dict(zip(m.species,np.broadcast_to(limiter_thresholds(m),(m.n_species,)))))
@block
def auto():
    T="""
    model: {{name: a, description: d}}
    conserved_for: [COD, N]
    species:
      - {{name: SO, units: {uo}, default_concentration: 2, composition: {{COD: -1.0}}}}
      - {{name: SS, units: {us}, default_concentration: 10, composition: {{COD: 1.0, N: 0.03}}}}
      - {{name: X, units: {ux}, default_concentration: 1, phase: particulate, composition: {{COD: 1.0, N: 0.086}}}}
      - {{name: NH, units: {un}, default_concentration: 10, composition: {{N: {cn}}}}}
    parameters:
      Y: {{value: 0.6, units: "{uy}"}}
      mu: {{value: 1.0, units: 1/d}}
    reactions:
      - {{name: g, rate: "mu*[X]", stoichiometry: {{X: 1, SS: "-1/Y*{f}", SO: auto, NH: auto}}}}
    """
    base=np.array([-(1/.6-1),-1/.6,1.,0.03/.6-0.086])
    for uo,us,ux,un,cn,f,s in (("g_O2/m3","g_COD/m3","g_COD/m3","g_N/m3",1.0,1,[1,1,1,1]),("g_O2/m3","g_COD/m3","kg_COD/m3","g_N/m3",1.0,1000,[1000,1,1,1000]),("g_O2/m3","g_COD/m3","kg_COD/m3","mol_N/m3",14.0,1000,[1000,1,1,1000/14]),("mg/L","mg/L","mg/L","kmol/m3",14.0,1,[1,1,1,1/14000])):
        m=load(T.format(uo=uo,us=us,ux=ux,un=un,cn=cn,f=f,uy="-")); st=np.asarray(m.compute_stoich(m.default_parameters()))[0]
        ex=base*np.array(s,float); ex[1]=-1/.6*f
        print(uo,ux,un,st,"expect",ex, m.check_conservation())
@block
def conds():
    m=aquakin.load_model("uv_h2o2"); r=aquakin.BatchReactor(m,aquakin.OperatingConditions(**{c:1.0 for c in m.conditions_required}))
    for bad in ({"T":20.0},{"T":293.15,"ph":7.}):
        try: aquakin.BatchReactor(aquakin.load_model("asm1"),aquakin.OperatingConditions(**bad)); print("ACCEPTED",bad)
        except Exception as e: print(type(e).__name__,str(e)[:160])
@block
def warnstore():
    from aquakin.core.populations import store_limit_excesses
    from aquakin.core.methanogens import not_growing_producers, methane_producers, has_methane_gas_phase
    m=aquakin.load_model("asm2d_tud"); C=np.array(m.default_concentrations()); C[m.species_index["XPP"]]=.5*C[m.species_index["XPAO"]]
    print([e.describe() for e in store_limit_excesses(m,C,m.default_parameters())])
    a=aquakin.load_model("adm1"); print([p.name for p in methane_producers(a)],has_methane_gas_phase(a)); 
    cd={k:jnp.array([v]) for k,v in {"T":308.15}.items() if k in a.conditions_required}
    C=np.array(a.default_concentrations()); print(not_growing_producers(a,C,a.default_parameters(),cd)); C[a.species_index["S_IC"]]=.002; C[a.species_index["S_ac"]]=5; print(not_growing_producers(a,C,a.default_parameters(),cd))
