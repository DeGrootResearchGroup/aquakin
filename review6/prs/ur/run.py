from units import *
D=shipped_model_data(name); m0=compiled(D); M=compiled(mg(D)); MC=compiled(mg(D,'COD')); H=compiled(clk(D,'h')); HM=compiled(clk(mg(D),'h'))
S={'ref':(m0,m0,m0,m0,'d'),'mg':(M,M,M,M,'d'),'mgCOD':(MC,MC,MC,MC,'d'),'rates/h, day plant':(H,H,H,H,'d'),'hour plant':(m0,m0,m0,m0,'h'),'mg, hour plant':(HM,HM,HM,HM,'h')}
P=feedvals; o={}
for n,(a,b,c,f,u) in S.items():
    try: o[n]=figures(plant(a,b,c,f,u),u)
    except Exception as e: o[n]=None; print(n,type(e).__name__,str(e)[:300])
r=o['ref']; print({k:(round(v,4) if isinstance(v,float) else v) for k,v in r.items()} if r else None); json.dump(o,open(f'out_{sys.argv[2]}_{name}.json','w'))
print('UNITS ref',r['units'] if r else None); print('UNITS mg hour',(o['mg, hour plant'] or {}).get('units'))
for n,x in o.items():
    if x is None or n=='ref': continue
    b=[(k,r.get(k),x.get(k)) for k in sorted(set(r)|set(x)) if k!='units' and not (isinstance(r.get(k),float) and isinstance(x.get(k),float) and abs(r[k]-x[k])<=1e-5*max(abs(r[k]),1e-6)) and r.get(k)!=x.get(k)]
    print('##',n,len(b),'differ of',len(r)); [print('    ',k,str(p)[:110],'|',str(q)[:110]) for k,p,q in b[:14]]
