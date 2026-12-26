import json,glob,os
def flat(o,p=''):
    if isinstance(o,dict):
        for k,v in o.items(): yield from flat(v,p+'/'+str(k))
    elif isinstance(o,list):
        for i,v in enumerate(o): yield from flat(v,p+f'[{i}]')
    else: yield p,o
import collections
for f in sorted(glob.glob('old/tests/golden/*.json')):
    n='/home/user/aquakin/tests/golden/'+os.path.basename(f)
    a=dict(flat(json.load(open(f))));b=dict(flat(json.load(open(n)))) if os.path.exists(n) else {}
    grp=collections.defaultdict(list)
    for k in a:
        if k not in b: grp[k.split('/')[1]].append((9,k,a[k],None));continue
        if isinstance(a[k],(int,float)) and a[k]!=b[k]:
            r=abs(a[k]-b[k])/max(abs(a[k]),abs(b[k]))
            if r>1e-5: grp[k.split('/')[1]].append((r,k,a[k],b[k]))
    print('##',f,len(a),len(b))
    for g,v in grp.items():
        v.sort(key=lambda x:-x[0]); print(g,len(v)); 
        for x in v[:4]: print('   ',x)
