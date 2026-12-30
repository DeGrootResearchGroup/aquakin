"""asm1 tank of #2076/#2070, no nitrifiers fed or seeded. (1) seed gradient at 8 d by every route against one-sided differences; (2) XB_A at 3000 d stays 0? many settings; steady state."""
import warnings; warnings.simplefilter('ignore'); import sys,time,numpy as np,jax,jax.numpy as jnp,aquakin; from aquakin import *; from aquakin.plant import *; TREE=aquakin.__file__.split('/')[-3]
def tank(name='asm1',org='XB_A',**kw):
    m=aquakin.load_model(name); p=Plant('p',time_unit='d'); p.add_unit(CSTRUnit('t',m,volume=4000.,input_port_names=['in'],conditions=dict(m._condition_defaults),aeration=Aeration(kla=240.),**kw)); c=dict(XB_A=0.,XP=0.,SO=0.,SNO=0.,SS=70.,XI=50.,XS=200.,XB_H=28.,SNH=31.,SND=7.,XND=10.,SI=30.,SALK=7.); p.add_influent('f',InfluentSeries.constant(m,Q=1000.,**c),to='t.in'); return m,p
if __name__=='__main__':
    try: m,p=tank()
    except Exception as e: print(type(e).__name__,e); raise
    y=jnp.asarray(p.initial_state()); o=p._state_layout['t'][0]; A,N=o+m.species_index['XB_A'],o+m.species_index['SNH']; y=y.at[A].set(0.); v=p.default_parameters(); ix=jnp.array([A,N]); DC=DifferentiationConfig
    F=lambda s,r=1e-7,T=8.,**k:p.solve((0.,T),jnp.array([T]),params=v,y0=y.at[A].set(s),rtol=r,**k).state[-1,ix]
    if 'g' in sys.argv:
        f0=np.asarray(F(0.,1e-10)); print(TREE,'at 8 d',f0,'RIGHT',[((np.asarray(F(h,1e-10))-f0)/h).tolist() for h in(1e-3,1e-4)],flush=True)
        for od in(3,5):
            for l,d,J in(('stable',DC(),jax.jacrev),('through',DC(method='through_solve'),jax.jacrev),('forward',DC(mode='forward',method='through_solve'),jax.jacfwd)):
                try: print(TREE,od,l,np.asarray(J(lambda s:F(s,diff=d,integrator=IntegratorConfig(order=od)))(0.)),flush=True)
                except Exception as e: print(TREE,od,l,type(e).__name__,str(e)[:120],flush=True)
    if 'g' in sys.argv:
        for c in('staggered','simultaneous'):
            try: q=p.solve_sensitivity(v,[],wrt_initial=['t.XB_A'],t_span=(0.,8.),y0=y,settings=PlantSensitivitySettings(rtol=1e-7,corrector=c)); print(TREE,'sens',c,np.asarray(q[2])[-1][ix].ravel(),flush=True)
            except Exception as e: print(TREE,'sens',c,type(e).__name__,str(e)[:200])
    if 'l' in sys.argv:
        for T in(300.,3000.):
            for r in(1e-4,1e-6,1e-8):
                for k in[dict(integrator=IntegratorConfig(order=5))]:
                    try: t=time.time(); print(TREE,T,r,k,np.asarray(F(0.,r,T,**k)),f'{time.time()-t:.1f}s',flush=True)
                    except Exception as e: print(TREE,T,r,k,type(e).__name__,str(e)[:120],flush=True)
        try: s=p.run_to_steady_state(params=v,y0=y); print(TREE,'steady',np.asarray(getattr(s,'state',s))[...,ix],flush=True)
        except Exception as e: print(TREE,'steady',type(e).__name__,str(e)[:200])
