"""All ordered pairs of shipped models: listed names, and names with a differing description that are not listed."""
import os,aquakin,itertools,re
from aquakin.plant.kept_species import kept_species_changes
R=os.path.dirname(aquakin.__file__); N=sorted(x[:-5] for x in os.listdir(R+"/models") if x.endswith(".yaml")); M={n:aquakin.load_model(n) for n in N}
listed={};miss={}
for a,b in itertools.permutations(N,2):
    f={x["name"]:x for x in kept_species_changes(M[a],M[b])}
    for s in M[a].species:
        if s in M[b].species_index:
            A=(M[a].species_descriptions.get(s,""),M[a].species_units.get(s,"")); B=(M[b].species_descriptions.get(s,""),M[b].species_units.get(s,""))
            d=listed if s in f else miss
            if a<b or s in f:
                if A!=B or s in f: d.setdefault((s,)+tuple(sorted([A,B])),[]).append((a,b))
    g={x["name"] for x in kept_species_changes(M[b],M[a])}
    if g!=set(f): print("ASYMMETRIC",a,b,g^set(f))
print("LISTED");[print(" ",k[0],"|",k[1],"|",k[2],"|",len(v),v[0]) for k,v in listed.items()]
print("NOT LISTED, description or unit text differs");[print(" ",k[0],"|",k[1],"|",k[2],"|",len(v),v[0]) for k,v in sorted(miss.items())]
