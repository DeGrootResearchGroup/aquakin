import json; from cases import SP1
a=json.load(open('ab1.json'))
MP={**{f'tank{i}':f'tank{i}' for i in range(1,6)},'clarifier.overflow':'eff','underflow_split.ras':'ras'}
for v in ('def','bsm'):
    q=json.load(open(f'qb1_{v}.json')); w=[]
    for ka,kq in MP.items():
        for s,sq in SP1.items():
            y=q[kq][sq]/(12 if s=='SALK' else 1); x=a[ka][s]; w.append((abs(x-y)/max(abs(y),1e-6),ka,s,x,y))
    w.sort(reverse=True); print(v,'n>1e-3:',sum(z[0]>1e-3 for z in w),'of',len(w)); [print('  %.2e %-20s %-5s aq %.8g qs %.8g'%z) for z in w[:9]]
    print('  layers TSS qs',[round(t,3) for t in q['TSS']], 'imass',q['i_mass']['X_BH'],'Q',q['eff']['Q'],q['ras']['Q'])
print(a['clarifier.overflow']['TSS'],a['clarifier.underflow']['TSS'])
