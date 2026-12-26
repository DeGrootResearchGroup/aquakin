import glob,pickle,sys
src=open("cmp.py").read(); src=src[:src.index("for (k,m) in B")].replace('A,B=pickle.load(open(sys.argv[1],"rb")),pickle.load(open(sys.argv[2],"rb"))',''); exec(src)
def load(pat):
    R={}
    for f in sorted(glob.glob(pat)):
        try: R.update(pickle.load(open(f,"rb")))
        except Exception as e: print(f,e)
    return R
N=load("new_h_*.pkl"); B=load("base_h_*.pkl")
for (k,m) in sorted(N):
    if m=="comp": n=list(d(N[k,"live"],N[k,m],k)); print(k,"comp vs live","identical" if not n else n[:4])
    elif (k,m) in B: n=list(d(B[k,m],N[k,m],k)); print(k,"new vs base","identical" if not n else n[:4])
print({k[0]:{a:b[:90] for a,b in v.items() if isinstance(b,str) and a in("solve","steady","grad","bal","eval","compile")} for k,v in N.items() if k[1]=="live"})
