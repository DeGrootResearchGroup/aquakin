from onset import *
S=PlantSensitivitySettings
for c in('staggered','simultaneous'):
    for n in('st.output_flow','f.q0','st.volume'):
        try: print(TREE,'sens',c,n,np.round(np.asarray(p.solve_sensitivity(q,[n],t_span=(0,T),settings=S(rtol=1e-7,corrector=c))[2])[-1][ix,0],5),flush=True)
        except Exception as e: print(TREE,'sens',c,n,type(e).__name__,str(e)[:200])
