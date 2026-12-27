import json,collections,sys
for tag in sys.argv[1:]:
    for t in ("dsbase","ds"):
        d=collections.defaultdict(list)
        for l in open(f"{tag}_{t}.jsonl"): r=json.loads(l); d[r["lab"]].append((r["value"],r["success"]))
        for k,v in d.items():
            low=k.split()[0] in("A","modified_E"); b=min(v)[0] if low else max(v)[0]; g=[abs(b-x)/(1 if k.startswith("D ") else abs(b)) for x,_ in v]; print(t,k,"best",round(b,5),"starts",len(v),"short by >0.2 %:",sum(x>2e-3 for x in g),"worst",f"{max(g):.1e}","not success",sum(not s for _,s in v))
