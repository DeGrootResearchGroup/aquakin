import aquakin, numpy as np, jax.numpy as jnp
d=np.genfromtxt("our_acetate.csv",delimiter=",",names=True)
t=d["time_min"]; our=d["OUR_mg_per_L_h"]
m=aquakin.load_model_from_file("asm1_flask.yaml")
r=aquakin.BatchReactor(m,m.default_conditions())
iR=m.reaction_names.index("aerobic_growth_heterotrophs"); iSO=m.species_index["SO"]
ca=m.default_conditions().fields
def our_fn(C,p):       # mg O2/L/h, growth of heterotrophs only
    return -m.compute_stoich(p)[iR,iSO]*m.rates(C,p,ca,0)[iR]/24.
def C0(S=60.,X=310.): return m.concentrations({"SS":S,"XB_H":X,"SO":7.,"SNH":20.,"SALK":7.},base="zero")
def P(**k): return m.parameter_values({"muA":0.1,**k})   # XB_A=0 anyway
