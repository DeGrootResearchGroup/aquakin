"""Two activated-sludge tanks of different models (asm1, then asm3) in one sludge loop, joined by translators: sludge age, MLSS, F:M.
RIGHT: each tank's and each stream's solids read with its own model (the library's own model_tss_grams per model; asm1: 0.75 g TSS/g COD by hand), balanced over the run."""
import sys,os,io,contextlib; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stdout(io.StringIO()): 
    from twomodel import *
from aquakin.plant._constants import model_tss_grams as g
A=p.sludge_age(s, effluent_port='clar.overflow', waste_port='ss.was')
s1=np.asarray(g(jnp.asarray(c1),a)); assert np.allclose(s1,tss1); s2=np.asarray(g(jnp.asarray(c2),b)); w_=np.asarray(w.Q)*np.asarray(g(w.C,b)); e_=np.asarray(e.Q)*np.asarray(g(e.C,b)); I=ta(s1*400+s2*600)
feedBOD=.65*(69.5+202.32+.92*28.17); print('GOT   evaluate SRT %.2f d MLSS %.0f production %.1f | sludge_age SRT %.2f mlss %.0f wasted %.1f effluent %.2f'%(ev.sludge['SRT'],ev.sludge['MLSS'],ev.sludge['production'],A.SRT,A.mlss,A.solids_wasted,A.solids_effluent))
print('RIGHT SRT %.2f d MLSS %.0f production %.1f effluent %.2f kg/d; FM_COD %.4f GOT %.4f'%(I/(ta(w_)+ta(e_)),I/1000,ta(w_)/1e3,ta(e_)/1e3,381.19/(I/1000),ev.sludge['FM_COD']))
