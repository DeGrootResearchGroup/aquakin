from h import *
w=InProcessWorker(); names=[m['name'] for m in w.request('models')]; P={}
for n in names:
    i=w.request('model',name=n,path=None); P[n]=([s['name'] for s in i['species']],[s['name'] for s in i['species'] if s.get('phase')=='particulate'])
D=['XS','XI','XB_H','XB_A','XP','XND']
for n,(sp,pa) in P.items():
    if all(x in sp for x in D) and set(pa)-set(D): print('ASM1 default list on',n,'misses',set(pa)-set(D))
for a,(sa,pa) in P.items():
    for b,(sb,pb) in P.items():
        if a!=b and pa and all(x in sb for x in pa) and set(pb)-set(pa): print(a,'->',b,'misses',set(pb)-set(pa))
