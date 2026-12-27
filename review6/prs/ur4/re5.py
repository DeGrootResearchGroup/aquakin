import aquakin
for t in('base_h','base_d'):
    L=aquakin.load_results('st5/'+t); a=L.read('streams',stats=True); print(t,sorted(a),'note' ,a.get('note')); 
    try: print('  rows from t=0:',str(L.read('streams',t=[0,1e9],stats=True).get('streams'))[:260])
    except Exception as e: print('  ',type(e).__name__,str(e)[:200])
