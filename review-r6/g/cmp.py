import json
def load(t): return {(r:=json.loads(l))['model']:r for l in open(f'table_{t}.jsonl')}
h,o=load('head'),load('v060')
with open('TABLE.md','w') as f:
    for m,r in h.items():
        f.write(f'\n## {m}\n')
        for k,v in r.items():
            if k=='model': continue
            ov=o.get(m,{}).get(k,'-'); f.write(f'- {k}: {v}'+('' if ov==v else f'   [0.6.0: {ov}]')+'\n')
