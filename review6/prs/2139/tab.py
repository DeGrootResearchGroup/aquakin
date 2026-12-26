import json,os
D={}
for v in ('main5','2139'):
    if os.path.exists(f'D_{v}'):
        for l in open(f'D_{v}'):
            if l.startswith('{'): j=json.loads(l); D.setdefault((j['case'],j['crit'][:3],j['start']),{})[v]=j
f=lambda j:'-' if j is None else j.get('err','')[:60] or f"{j['value']:.5g} {'ok' if j['ok'] else 'FAIL:'+j['msg'][:14]} nit{j['nit']} {j['s']}s {j['bad'] or ''}"
for k,v in D.items():
    a,b=v.get('main5'),v.get('2139'); w=''
    if a and b and 'value' in a and 'value' in b and b['value']<a['value']*(1-1e-3): w='<<< WORSE'
    g=(b or a).get('grid'); print(f'{k[0][:26]:26} {k[1]} {k[2]:6}| grid {g and round(g,4)} | main {f(a)} | PR {f(b)} {w}')
