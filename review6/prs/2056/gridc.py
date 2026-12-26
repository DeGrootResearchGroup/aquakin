import sys; sys.argv=['x']; exec(open('prof.py').read().split("if __name__")[0])
for g in (np.linspace(7,14,15),np.linspace(9.5,12,26)):
    dl,ci=direct('A',g,{},None,SG,['k1','k2','A'],1.92,{'A':(1e-3,1e4)}); print(np.round(g,2),np.round(dl,3),ci)
    G['A']=g; case('grid %d'%len(g),'A',['k1','k2','A'])
