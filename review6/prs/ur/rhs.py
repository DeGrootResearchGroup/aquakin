from units import *
D=shipped_model_data(name); m0=compiled(D); MC=compiled(mg(D,'COD')); c=conv(MC); C=m0.default_concentrations(); f=lambda m,C:np.asarray(m.dCdt(C,m.default_parameters(),m.default_conditions().fields if hasattr(m.default_conditions(),'fields') else {},0))
print('units',{s:(m0.species_units[s],MC.species_units[s],float(c[i])) for i,s in enumerate(m0.species)})
a=f(m0,C); b=f(MC,C*c); print('dCdt equal after scaling:',{s:(round(float(a[i]),4),round(float(b[i]/c[i]),4)) for i,s in enumerate(m0.species)})
T={'T':293.15}
for m,k in ((m0,1.),(MC,c)):
    r=aquakin.BatchReactor(m,m.default_conditions()); s=r.solve(C*k,(0.,1.),jnp.array([1.])); print('batch',np.round(np.asarray(s.C)[-1]/np.asarray(k),4))
p=plant(MC,MC,MC,MC,'d'); print({k:v for k,v in vars(p.units['a2'].aeration).items() if k in('kla','do_sat','species')})
p0=plant(m0,m0,m0,m0,'d'); y=p.initial_state(); y0=p0.initial_state(); print('start ratio',np.asarray(y/y0)[:13]); print('feed ratio',np.asarray(p.influents['feed'].series.C[0]/jnp.maximum(p0.influents['feed'].series.C[0],1e-30))[:13] if hasattr(p.influents['feed'],'series') else '')
