import pickle,sys
for p in ('o6','oh'):
    for n,k,e,s,o,w in pickle.load(open(f'{p}/{sys.argv[1]}.pkl','rb')):
        if n.startswith(sys.argv[2]):
            print(p,n,e,w[:6])
            for q in s:
                if any(a in q for a in sys.argv[3:]): print('  ',q,str(s[q])[:1500])
