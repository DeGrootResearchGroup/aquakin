exec(open("1966/pre.py").read()); k=dict(use_takacs=False); te=jnp.array([0.,.02]); so=lambda p,**a:p.solve((0.,.02),te,**a)
p=b1(plain,None,**k); W("before",lambda:so(p),0); p.influents["feed"]=plain.influent(FEED,Q=18446.,T=288.15) if hasattr(p.influents,"__setitem__") else None; W("influent replaced in place",lambda:so(p),1); W("  steady",lambda:p.steady_state(),1); W("  compiled",lambda:so(p.compile()),1)
p.remove_influent("feed"); p.add_influent("feed",plain.influent(FEED,Q=18446.)); W("influent T removed again",lambda:so(p),0)
p=b1(plain,None,**k); W("base run",lambda:so(p),0)
try: p.add_influent("storm",plain.influent(FEED,Q=100.,T=283.15),to="tank3.x")
except Exception as e: print("add storm:",str(e)[:200])
d=pathlib.Path(tempfile.mkdtemp()); sp=p.to_spec(d/"f.yaml"); import yaml,csv
y=yaml.safe_load(open(d/"f.yaml")); print({a:b for a,b in y["units"]["feed"].items() if b is not None})
y["units"]["feed"]["T"]=288.15; yaml.safe_dump(y,open(d/"g.yaml","w")); W("T written in the file",lambda:so(Plant.from_spec(d/"g.yaml")),1)
s=plain.influent(FEED,Q=18446.); names=plain.species; rows=[["t","Q","T",*FEED]]+[[t,18446.,15.+t,*FEED.values()] for t in (0.,.5,1.)]; csv.writer(open(d/"in.csv","w")).writerows(rows)
def tab(h="T [degC]"):
    rows[0][2]=h; csv.writer(open(d/"in.csv","w")).writerows(rows); q=build_bsm1(plain,**k); q.add_influent("feed",InfluentSeries.from_csv(d/"in.csv",plain)); return so(q)
W("table with T",tab,1)
p=b1(plain,None,**k); so(p); p.units["tank4"].conditions={"T":283.15}; W("unit's conditions replaced after a solve",lambda:so(p),1); W("  compiled",lambda:so(p.compile()),1)
p=b1(plain,None,**k); W("base",lambda:so(p),0)
bm=bs()
def swap(n,m):
    for x in p.units.values():
        if hasattr(x,"model"): x.model=m
W("model swapped: units' model set to bsm set, tanks at 20",lambda:(swap(p,bm),so(p))[1],1)
p=b1(plain,288.15,**k); W("plain at 15 swapped to bsm set",lambda:(swap(p,bm),so(p))[1],0)
p=b1(plain,None,**k); w=float(so(p).state[-1].sum()); u=CSTRUnit("extra",plain,100.,["in"],conditions={"T":288.15}); print("ok")
q=p.default_parameters()
from aquakin.plant.bsm.bsm2 import BSM2_ASM1_PARAMETERS as S19
p=b1(plain,288.15,**k); x=p.default_parameters()
for n in("muH","muA","bH","ka"): x=x.at[p.parameter_index("asm1."+n)].set(plain.default_parameters()[plain.param_index[n]])
W("the four named constants set to textbook",lambda:so(p,params=x),0)
p2=p.copy() if hasattr(p,"copy") else copy.copy(p); W("copy",lambda:so(p2),1)
