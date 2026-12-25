import json; R=json.load(open('feed.json'))['ref']; R['pH']=7.2631
D={n:json.load(open(f'{n}.json')) for n in ('aqdig_base','aqdig_noco3','aqdig_pka','aqdig_noco3+pka','dig_base','dig_pvap+carbon','dig_pvap+carbon+mole')}
print('%-10s %11s'%('state','published'),*['%14s'%n[-14:] for n in D],'  (relative to noco3+pka; col 2 = published)')
for k in [*R,'q_gas']:
    b=D['aqdig_noco3+pka'][k]; r=lambda x: (x/b-1) if abs(b)>1e-9 else x-b
    print('%-10s %11.2e'%(k,r(R[k]) if k in R else 0),*['%14.2e'%r(d[k]) for d in D.values()])
