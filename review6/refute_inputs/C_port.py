import sys; sys.path.insert(0,'dl')
import re,math,numpy as np
src=open('dl/bsm2_python/bsm2/adm1_bsm2.py').read(); m=re.search(r"\ndef asm2adm\(.*?\n    return y_out1\n",src,re.S).group(0)
init=open('dl/bsm2_python/bsm2/init/adm1init_bsm2.py').read()
print([l for l in init.splitlines() if re.search(r'S_CAT|S_AN|INTERFACEPAR',l)][:10]); g={"np":np,"math":math}; exec(init,g); exec(m.replace('@jit(nopython=True, cache=True)',''),g)
for salk in (7.15,30.):
    y=np.zeros(22); y[:13]=[28.07,48.95,10361.7,20375.,10210.,553.3,3204.6,.25,1.69,28.9,4.68,906.,salk]; y[14]=178.5; y[15]=15; y[21]=7.27
    o=g['asm2adm'](y,308.15,g['INTERFACEPAR']); print('bsm2-python SALK',salk,'S_IC %.5f S_IN %.5f S_cat %.5f S_an %.5f'%(o[9],o[10],o[24],o[25]))
