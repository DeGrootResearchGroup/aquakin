"""ASM1->ADM1->ASM1 interfaces by hand, for ordinary and unusual sludges: COD, N and charge.
RIGHT: COD in - 40/14*... electron-acceptor demand = COD out; N in (without NO3) = N out; the ADM1 stream written is
electrically neutral at the pH it was evaluated at (S_cat + NH4+ + H+ = HCO3- + OH- + S_an, VFA = 0)."""
from tiny import *
from aquakin.plant import ASM1toADM1, ADM1toASM1
warnings.simplefilter('ignore')
a=aquakin.load_model('asm1'); b=aquakin.load_model('adm1'); f=ASM1toADM1(a,b); g=ADM1toASM1(b,a); pa=dict(zip(a.parameters,np.asarray(a.default_parameters()))); pb=dict(zip(b.parameters,np.asarray(b.default_parameters())))
iXB,iXP=pa['i_XB'],pa['i_XP']; N={'S_aa':pb['N_aa'],'X_pr':pb['N_aa'],'X_c':pb['N_xc'],'S_I':pb['N_I'],'X_I':pb['N_I'],**{k:pb['N_bac'] for k in('X_su','X_aa','X_fa','X_c4','X_pro','X_ac','X_h2')}}
CA=['SI','SS','XI','XS','XB_H','XB_A','XP']; CB=[s for s in b.species if s not in('S_IC','S_IN','S_cat','S_an') and not s.startswith('S_gas')]
def codA(c): return sum(c[k] for k in CA)
def NA(c): return c['SNH']+c['SND']+c['XND']+iXB*(c['XB_H']+c['XB_A'])+iXP*(c['XI']+c['XP'])
def codB(c): return 1000*sum(c[k] for k in CB)
def NB(c): return 14000*(c['S_IN']+sum(c[k]*v for k,v in N.items()))
rng=np.random.default_rng(1)
bsm={'SI':28.07,'SS':48.95,'XI':10361.7,'XS':20375.,'XB_H':10210.,'XB_A':553.3,'XP':3204.6,'SO':.25,'SNO':1.69,'SNH':28.9,'SND':4.68,'XND':906.,'SALK':7.15}
cases={'bsm2-like':bsm,'nitrate':{**bsm,'SNO':25.,'SO':2.},'little N':{**bsm,'SNH':.1,'SND':.01,'XND':5.},'no biomass':{**bsm,'XB_H':0.,'XB_A':0.},'raw sewage':dict(SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,XB_A=0.,XP=0.,SO=0.,SNO=0.,SNH=31.56,SND=6.95,XND=10.59,SALK=7.),'effluent':dict(SI=30.,SS=1.,XI=4.,XS=.2,XB_H=9.,XB_A=.6,XP=2.,SO=2.,SNO=10.,SNH=1.,SND=.7,XND=.01,SALK=4.1),'high N':{**bsm,'XND':4000.}}
for i in range(300): cases[f'r{i}']={k:v*10**rng.uniform(-1.5,.7) for k,v in bsm.items()}
wc=wn=wch=0
for nm,c in cases.items():
  for pH in (6.5,7.27,8.):
    x=jnp.asarray([c[s] for s in a.species]); y=np.asarray(f.translate(x,digester_pH=pH)); d=dict(zip(b.species,y))
    dem=c['SO']+40/14*c['SNO']; avail=c['SS']+c['XS']+c['XB_H']+c['XB_A']
    ec=codB(d)-(codA(c)-min(dem,avail)); en=NB(d)-NA(c)
    H=10**-pH; aIN=10**(f._pK_a_IN-pH)/(1+10**(f._pK_a_IN-pH)); aC=1/(1+10**(f._pK_a_co2-pH)); OH=10**(pH-f._pK_w)
    res=d['S_cat']-d['S_an']+d['S_IN']*aIN+H-d['S_IC']*aC-OH
    X=(c['SALK']-c['SNH']/14+c['SNO']/14)/1000
    if not nm.startswith('r') and pH==7.27: print(f"{nm:11s} COD err {ec:9.2e} N err {en:9.2e}  min {y.min():8.1e} S_IC {d['S_IC']:.5f} S_cat {d['S_cat']:.5f} S_an {d['S_an']:.5f} | neutrality residual GOT {res:.5f} RIGHT 0 ; net alkalinity in {X:.5f} kmol/m3")
    wc=max(wc,abs(ec)/codA(c)); wn=max(wn,abs(en)/NA(c))
    # back
    st={s:abs(v) for s,v in d.items()}; st.update(S_va=.012,S_bu=.013,S_pro=.017,S_ac=.09,S_h2=2e-7,S_ch4=.05,X_c=.1,X_su=.4*rng.random(),X_aa=.8*rng.random(),X_ac=.4)
    z=dict(zip(a.species,np.asarray(g.translate(jnp.asarray([st[s] for s in b.species]),digester_pH=pH)))); e2=codA(z)-(codB(st)-1000*(st['S_h2']+st['S_ch4'])); n2=NA(z)-NB(st)
    wch=max(wch,abs(e2)/codA(z),abs(n2)/NA(z))
print('worst rel COD, N (to ADM1); worst (to ASM1)',wc,wn,wch)
