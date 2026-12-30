"""asm1 tank (no nitrifiers fed or seeded) -> ASM1toADM1 -> ADM1 digester. d(digester state at 5 d)/d(XB_A seed) by AD against one-sided differences."""
import warnings; warnings.simplefilter('ignore'); from tank import *
A,D=aquakin.load_model('asm1'),aquakin.load_model('adm1'); p=Plant('p',time_unit='d'); p.add_unit(CSTRUnit('t',A,volume=400.,input_port_names=['in'],conditions=dict(A._condition_defaults)))
p.add_unit(ADM1DigesterUnit('d',D,volume=3400.)); p.connect('t','d',translator=ASM1toADM1(A,D)); c=dict(XB_A=0.,XP=700.,SO=0.,SNO=0.,SS=60.,XI=1500.,XS=8000.,XB_H=9000.,SNH=30.,SND=5.,XND=400.,SI=30.,SALK=7.); p.add_influent('f',InfluentSeries.constant(A,Q=170.,**c),to='t.in')
y=jnp.asarray(p.initial_state()); o=p._state_layout['t'][0]; q=p._state_layout['d'][0]; i=o+A.species_index['XB_A']; y=y.at[i].set(0.); v=p.default_parameters(); sp=['X_pr','X_I','X_c','S_IN','S_IC','X_aa','X_ac']; ix=jnp.array([q+D.species_index[s] for s in sp]); DC=DifferentiationConfig
F=lambda s,r=1e-8,**k:p.solve((0.,5.),jnp.array([5.]),params=v,y0=y.at[i].set(s),rtol=r,**k).state[-1,ix]
f0=np.asarray(F(0.,1e-10)); g=lambda x:np.array2string(np.asarray(x),precision=4,max_line_width=200)
print(TREE,sp,'state',g(f0)); 
for h in(1.,.1): print(TREE,'RIGHT',h,g((np.asarray(F(h,1e-10))-f0)/h),flush=True)
print(TREE,'forward',g(jax.jacfwd(lambda s:F(s,diff=DC(mode='forward',method='through_solve')))(0.)),flush=True)
print(TREE,'stable ',g(jax.jacrev(F)(0.)),flush=True)
