import json,sys
a=json.load(open(sys.argv[1]));b=json.load(open(sys.argv[2]))
for k in a:
    x,y=a[k],b.get(k)
    if isinstance(x,str) or isinstance(y,str): print(k,'\n   old',x if isinstance(x,str) else 'ok','\n   new',y if isinstance(y,str) else 'ok');continue
    print(k)
    for p in x:
        d=sorted(((abs(x[p][s]-y[p].get(s,0))/max(abs(x[p][s]),abs(y[p].get(s,0)),1e-3),s) for s in x[p]),reverse=True)
        print('   ',p,'same' if d[0][0]<1e-5 else [(s,float('%.5g'%x[p][s]),float('%.5g'%y[p].get(s,0))) for r,s in d[:5] if r>1e-5])
