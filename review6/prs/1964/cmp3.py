import pickle,os
src=open("cmp.py").read(); exec("import numpy as np\n"+src[src.index("def d("):src.index("for (k,m) in B")])
N=pickle.load(open("new_bsm.pkl","rb")); B=pickle.load(open("base_bsm.pkl","rb")) if os.path.exists("base_bsm.pkl") else {}
for k in N:
    n=list(d(N[k[0],"live"],N[k],k[0])) if k[1]=="comp" else (list(d(B[k],N[k],k[0])) if k in B else ["no base"])
    print(k,"identical" if not n else n[:5])
for w in("bsm1","bsm2"): print(w,"edit moved",len(list(d(N[w,"live"],N[w+"ed","live"],""))),"entries; strings",{a:b[:100] for a,b in N[w,"comp"].items() if isinstance(b,str)})
