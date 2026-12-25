import json,sys; from cases import SP1,LIQ
a=json.load(open(f'ab2_{sys.argv[1]}.json')); q=json.load(open(f'qb2_{sys.argv[2]}.json')); N=int(sys.argv[3])
qs={k.split(':')[1]:v for k,v in q.items() if k.startswith('s:')}
MP={'primary.effluent':'C1_eff','primary.underflow':'C1_underflow','reject_mix.out':'reject','settler.overflow':'effluent','underflow_split.waste':'WAS','thickener.underflow':'thickened_sludge','sludge_mix.out':'ws12','tank5_split.internal_recycle':'RWW','dewatering.underflow':'digested_sludge'}
T=dict(zip(('tank1','tank2','tank3','tank4','tank5'),('A1','A2','O1','O2','O3')))
tot=[]
def show(n,x,y,al):
    w=[]
    for s,sq in SP1.items():
        b=y[sq]/(12 if s=='SALK' else 1); w.append((x[s]/b-1 if abs(b)>1e-6 else x[s]-b,s,x[s],b))
    if 'Q' in x and 'Q' in y: w.append((x['Q']/y['Q']-1,'Q',x['Q'],y['Q']))
    w.sort(key=lambda z:-abs(z[0])); tot.extend((abs(z[0]),n,*z[1:]) for z in w); print('%-28s'%n,*['%s %+.2e'%(z[1],z[0]) for z in w[:N]])
for k,v in T.items(): show(k,a[k],{**q[v],'Q':0} if 0 else {k2:x for k2,x in q[v].items() if k2!='Q'},1)
for k,v in MP.items(): show(k,a[k],qs[v],1)
CW,NW=12.011,14.0067; d=q['AD1']; w=[]
for s in LIQ:
    b=d[s]/(CW if s=='S_IC' else NW if s=='S_IN' else 1); x=a['digester'][s]; w.append((x/b-1 if abs(b)>1e-9 else x-b,s,x,b))
for g,f in (('h2',16),('ch4',64),('co2',1)): 
    b=d[{'h2':'S_h2_gas','ch4':'S_ch4_gas','co2':'S_IC_gas'}[g]]*f; x=a['digester']['S_gas_'+g]; w.append((x/b-1,'S_gas_'+g,x,b))
w.sort(key=lambda z:-abs(z[0])); print('digester',*['%s %+.2e'%(z[1],z[0]) for z in w[:N+6]])
tot=[t for t in tot]+[(abs(z[0]),'digester',*z[1:]) for z in w]; print('beyond 1e-2:',sum(t[0]>1e-2 for t in tot),' beyond 1e-3:',sum(t[0]>1e-3 for t in tot),'of',len(tot),' q_gas qs',q['q_gas'])
