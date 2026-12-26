import json,sys
a,b=(json.load(open(x)) for x in sys.argv[1:3])
print('keys only a',set(a)-set(b),'only b',set(b)-set(a))
for k in a:
    if k in b and a[k]!=b[k]:
        for f in set(a[k])|set(b[k]):
            if a[k].get(f)!=b[k].get(f): print(k,f,'\n   A',str(a[k].get(f))[:700],'\n   B',str(b[k].get(f))[:700])
print('errs',{k:v['err'][:150] for k,v in a.items() if 'err' in v})
print('warned',{k:len(v['warn']) for k,v in b.items() if v.get('warn')})
print('nod',{k:v['d'] for k,v in b.items() if isinstance(v.get('d'),str)}, 'conservation',[(k,v.get('check_conservation')) for k,v in b.items() if v.get('check_conservation') not in('[]','{}')][:6])
