"""asm2d / asm2d_chemp / asm3_biop plants with IFAS, MBR and iron: P (and Fe) balance and TSS by hand.
RIGHT: P in = P out + accumulation, P content from the model's own composition per species times saved states and streams."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *
def Pc(m): return np.array([float(m.canonical_content(s,'P')) if hasattr(m,'canonical_content') else 0 for s in m.species])
AE=aquakin.Aeration(kla=200.,species='SO2'); C={'T':293.15}
for mn in ('asm2d_chemp','asm2d','asm3_biop'):
  m=mod(mn); x=m.species_index; fe={k:v for k,v in {**FEED2,'SS':60.,'XSS':200.,'SNH':25.,'SI':30.}.items() if k in m.species}; sd={k:v for k,v in {**SEED2,'XA':80.,'SNH':2.,'XSS':3000.,'SNO':5.,'XSTO':20.}.items() if k in m.species}
  C0=m.concentrations(sd); C={'T':293.15,**({'pH':7.2} if mn=='asm2d_chemp' else {})}; ox=[s for s in('SO2','SO') if s in m.species][0]; AE=aquakin.Aeration(kla=200.,species=ox)
  for kind in ('mbr','ifas','ifas_grow'):
    p=aquakin.Plant('p',time_unit='d')
    if kind=='mbr': u=MBRUnit('u',m,500.,aeration=AE,waste_flow=30.,conditions=C,initial_concentrations=C0,particulate_species=[s for s in m.species if s[0]=='X'])
    else: u=IFASUnit('u',m,500.,['in'],specific_surface_area=500.,fill_fraction=.4,biofilm_thickness=3e-4,n_layers=3,conditions=C,aeration=AE,**(dict(dynamic_thickness=True,biofilm_density=1e4,detachment_rate=200.) if 'grow' in kind else {}))
    dose=None
    if mn=='asm2d_chemp' or mn=='asm2d':
        fe_s=[s for s in m.species if s in('SFE','SFe','S_Fe','XMeOH','SFe3')]
        try:
            r=Reagent.from_species(m,**{fe_s[0]:100000.}); p.add_unit(DosingUnit('fe',r,flow=.3)); dose=fe_s[0]
        except Exception as e: print('noDose',fe_s,repr(e)[:200])
    p.add_unit(u); p.add_influent('f',InfluentExpression(m,Q='1000+300*sin(2*pi*t)',composition=fe),to='fe' if dose else 'u')
    if dose: p.connect('fe','u')
    y=p.initial_state(overrides=None if kind=='mbr' else {}) if kind=='mbr' else p.initial_state()
    try: s=p.solve((0.,2.),jnp.linspace(0,2,801),y0=y)
    except Exception as e: print(mn,kind,'SOLVE',repr(e)[:300]); continue
    out=p.list_ports('u'); t=np.asarray(s.t); 
    mb=p.mass_balance(s); print('##',mn,kind,'dose',dose); print(mb.summary())
    from aquakin import canonical_content; q=canonical_content(m,'P'); w=np.array([float(q.get(n,0)) if isinstance(q,dict) else float(q[i]) for i,n in enumerate(m.species)]); fin=1000+300*np.sin(2*np.pi*t); Cin=np.array([fe.get(n,0.) for n in m.species]); r_in=np.trapezoid(fin,t)*(Cin@w)+(.3*2*float(np.asarray(p.units['fe'].reagent.composition)@w) if dose else 0); r_out=sum(np.trapezoid(np.asarray(p.stream(s,o).Q)*(np.asarray(p.stream(s,o).C)@w),t) for o in out)
    st=np.asarray(s.unit_state('u')); acc=500*((st[-1,:len(w)]-st[0,:len(w)])@w) if kind=='mbr' else None; print('   BY HAND P in',r_in,'out',r_out,'acc',acc,'imb',None if acc is None else r_in-r_out-acc)
    for o in out:
        e=p.stream(s,o); eC=np.asarray(e.C); print(o,'XTSS',eC[-1,x['XTSS' if 'XTSS' in x else 'XSS']],'ev',{k:(v['mean'],v['unit']) for k,v in p.evaluate(s,settings=aquakin.EvaluationSettings(roles={'effluent':'u.'+o.split('.')[-1]},channels=('TSS','TP'))).effluent.items()} )
        try: print(o,'TSS',np.asarray(e.measured('TSS'))[-1] if hasattr(e,'measured') else None)
        except Exception as ex: print(o,repr(ex)[:100])
