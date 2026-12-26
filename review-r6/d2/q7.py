import aquakin,jax,jax.numpy as jnp,numpy as np,warnings
import aquakin.plant as ap
def T(l,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: r=f()
        except Exception as e: r=type(e).__name__+': '+str(e)[:260]
    print(f'[{l}]',str(r)[:500]); 
    for x in w: print('    W',str(x.message)[:250])
T('osat K',lambda:float(ap.oxygen_saturation(293.15))); T('osat C',lambda:float(ap.oxygen_saturation(20.)))
T('heat C',lambda:aquakin.heating_energy(jnp.zeros(1),jnp.array([178.]),jnp.array([15.]))); T('heat K feed',lambda:aquakin.heating_energy(jnp.zeros(1),jnp.array([178.]),jnp.array([288.15])))
t=jnp.linspace(0,1,3); fl={k:jnp.full(3,1000.) for k in('internal','ras','wastage')}
T('pump default',lambda:aquakin.pumping_energy_bsm2(t,fl)); T('pump one override',lambda:aquakin.pumping_energy_bsm2(t,fl,{'ras':.01})); T('pump typo',lambda:aquakin.pumping_energy_bsm2(t,{'RAS':fl['ras']}))
T('size under',lambda:aquakin.size_activated_sludge(SRT=10,Q=1000,HRT=.5,wastage_from='underflow',ras_ratio=1.))
T('set_temp K',lambda:aquakin.plant.bsm.build_bsm1().set_temperature(288.))
m=aquakin.load_model('asm2d'); T('a2o T=20',lambda:ap.a2o_influent(m,T=20.).T)
a=aquakin.load_model('asm1')
T('concentrations bad base',lambda:a.concentrations({'SS':1.},base='default'))
T('conc nested',lambda:a.concentrations({'ss':1.}))
T('ct',lambda:float(aquakin.ct_log_removal(aquakin.ct_value(1.,aquakin.t10_from_baffling(100.,18446.,.5)),45.)))
# OptimizerConfig typos
f=aquakin.load_model_from_file('/home/user/aquakin/tests/fixtures/simple_model.yaml'); r=aquakin.BatchReactor(f,f.default_conditions())
to=jnp.linspace(0.,20.,11); obs=np.exp(-.1*np.asarray(to))[:,None]; C0=f.concentrations({'A':1.,'B':0.})
def cal(**k): 
    x=aquakin.calibrate(r,C0,obs,to,['A_to_B.k'],observed_species=['A'],loss='nll',sigma=.01,**k); return x.params_named('A_to_B.k') if hasattr(x,'params_named') else [v for v in dir(x) if v[0]!='_']
T('cal',cal); T('starts typo',lambda:cal(optimizer=aquakin.OptimizerConfig(starts=[{'A_to_B.kk':.5}])))
T('transforms typo',lambda:cal(transforms={'A_to_B.kk':'positive_log'})); T('priors typo',lambda:cal(priors=aquakin.PriorConfig(values={'A_to_B.kk':(0.1,.01)})))
T('bounds default None',lambda:aquakin.PriorConfig())
T('uvt',lambda:float(aquakin.uv_dose(10.,5.,uvt=50.)))
T('t10 rtd',lambda:float(aquakin.t10_from_rtd(jnp.linspace(0,10,2001),jnp.exp(-jnp.linspace(0,10,2001)))))
T('size vs fractions',lambda:aquakin.size_activated_sludge(SRT=10,Q=1000,HRT=.5,n_tanks=3,volume_fractions=[.5,.5]))
T('carbon foot methane', lambda: aquakin.carbon_footprint(100.,ch4_fugitive_fraction=1.5,methane_production=10).ch4_fugitive)
T('carbon pct', lambda: aquakin.carbon_footprint(100.,ch4_fugitive_fraction=2,methane_production=10).ch4_fugitive)
T('aersys pct',lambda:aquakin.AerationSystem(depth=4.5,sote=27))
T('aersys blower eff 60',lambda:aquakin.design_summary(240.,1333.,aquakin.AerationSystem(depth=4.5,blower_efficiency=60)).power)
T('mbr rej 99.9',lambda:ap.MBRUnit('m',a,volume=1.,rejection=99.9))
T('ideal cap 99.8',lambda:ap.IdealClarifier('m',a,underflow_Q=1.,capture_efficiency=99.8))
T('fill 40',lambda:ap.IFASUnit('m',a,volume=1.,specific_surface_area=500.,fill_fraction=40.,biofilm_thickness=1e-3,conditions={'T':293.15}))
T('thick frac',lambda:ap.IdealThickener('m',a,target_tss_percent=0.07).__class__)
T('thick removal .98',lambda:ap.IdealThickener('m',a,target_tss_percent=7,tss_removal_percent=.98))
T('primary fPS .7%',lambda:ap.PrimaryClarifier('m',a,volume=900.,f_PS=0.7))
T('storage frac',lambda:ap.StorageTank('m',a,volume=100.,initial_fraction=50.))
T('uv eff',lambda:ap.UVUnit('u',a,volume=1.,intensity=10.,d10=0.,baffling_factor=70.))
T('cl baff',lambda:ap.ChlorineContactUnit('u',a,volume=1.,dose=10.,ct_per_log=1.,baffling_factor=70.))
T('Aer alpha',lambda:aquakin.Aeration(kla=100.,alpha=60.)); T('Aer refT C',lambda:aquakin.Aeration(kla=100.,ref_T=20.,temperature_correction=True)); T('Aer sbr refT',lambda:ap.SBRAeration(ref_T=20.,temperature_correction=True)); T('Aer beta',lambda:aquakin.Aeration(kla=100.,beta=95.))
