from lib import *
S="""
model: {name: rev}
species: [{name: A, units: mol/L, default_concentration: 2}, {name: B, units: mol/L, default_concentration: 1}]
parameters: {k: {value: 0.5, units: 1/s}, k-1: {value: 0.1, units: 1/s}}
reactions: [{name: r, rate: "k*[A] - k-1*[B]", stoichiometry: {A: -1, B: 1}}]
"""
show("k-1",S,lambda m:(dc(m),"right dB/dt",0.5*2-0.1*1,m.check_units()))
show("k_1",S.replace("k-1","k_1"),lambda m:(dc(m),m.check_units()))
two=open("p3.py").read().split('two="""')[1].split('"""')[0]
def si(m):
    a=m._augment_conditions(m.default_concentrations(),m.default_parameters(),m.default_conditions().fields,0)
    return {k:round(float(a[k][0]),4) for k in a if k!="T"}
show("file: speciation none, precip none",two%("",""),si)
show("load activity_model=davies",two%("",""),si,activity_model="davies")
show("file: both davies (same I field)",two%("activity_model: davies\n  ionic_strength_field: I","activity_model: davies\n  ionic_strength_field: I"),si)
show("file: both davies, no shared I",two%("activity_model: davies","activity_model: davies"),si)
