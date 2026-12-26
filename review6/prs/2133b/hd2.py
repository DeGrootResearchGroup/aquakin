src=open('hd.py').read().split("print('fresh d'")[0]; exec(src)
def gp3(u,Q,k): p=Plant('w',time_unit=u); p.add_unit(T2(Aeration(kla=k))); i=a.influent(F,Q=Q); p.add_influent('feed',i,to='basin.in'); return p
print(aquakin.CompiledModel.influent.__doc__[:1500])
print('d',no2(gp3('d',2000.,100.),1.),'h Q/24',no2(gp3('h',2000./24,100./24),24.),'h Q',no2(gp3('h',2000.,100./24),24.),'h Q kla100',no2(gp3('h',2000./24,100.),24.))
p,q=gp3('d',2000.,100.),gp3('h',2000./24,100./24); y=p.initial_state(); print(np.abs(np.asarray(p.derivative(y,t=0.))/24-np.asarray(q.derivative(y,t=0.))).max(),q.influents['feed'].Q, p.time_unit,q.time_unit)
