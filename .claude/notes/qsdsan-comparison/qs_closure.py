"""QSDsan's matrices closed with QSDsan's own component contents."""
import os,warnings; warnings.filterwarnings('ignore'); import numpy as np, exposan
from qsdsan import process_models as pc
f=os.path.dirname(exposan.__file__)+'/bsm1/data/_asm1.tsv'
for n,mk,mo,qq in (('asm1',pc.create_asm1_cmps,lambda:pc.ASM1(path=f),('i_COD','i_N','i_charge')),('asm2d',pc.create_asm2d_cmps,pc.ASM2d,('i_COD','i_N','i_P','i_charge')),('adm1',pc.create_adm1_cmps,pc.ADM1,('i_COD','i_C','i_N'))):
    c=mk(); m=mo(); S=m.stoichio_eval().astype(float)[:19 if n=='adm1' else None]
    for q in qq: r=S@getattr(c,q); i=abs(r).argmax(); print(n,q,'%.1e'%abs(r[i]),m.IDs[i])
