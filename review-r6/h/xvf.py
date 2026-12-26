import json,sys
a=json.load(open(sys.argv[1]));b=json.load(open(sys.argv[2]))
for k in a:
    x,y=a[k],b[k];print('##',k,len(x),len(y))
    for p in list(x)+[q for q in y if q not in x]:
        u,v=x.get(p),y.get(p)
        if u==v or 'notes' in p: continue
        if isinstance(u,float) and isinstance(v,float):
            if abs(u-v)<=2e-4*max(abs(u),abs(v)): continue
            print('  ',p,'%.5g'%u,'%.5g'%v)
        else: print('  ',p,str(u)[:100],'|',str(v)[:200])
