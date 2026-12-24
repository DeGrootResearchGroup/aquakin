import sys; which=sys.argv.pop(1); src=open('run.py').read().split("ks=[]")[0]; exec(src)
P=[(.22,2.,2.28,5),(1.79,2.,2.98,56),(2.03,3.5,5.85,141),(3.33,3.5,5.45,120)]
base=m.parameter_values
def go(lbl,ov,scav=0.,CT=2.5e-3):
    m2=lambda d:base({**d,**ov}); object.__setattr__(m,'parameter_values',m2) 
    pil=[float(exposure_run(o,b,[ct],scav,CT)[0][0]) for b,o,ct,_ in P]
    x,y=np.array(v.FIGURE_10_SQUARES).T; s=exposure_run(2.,1.,x,scav,CT)[0]/y
    x,y=np.array(v.FIGURE_10).T; c=exposure_run(2.,1.,x,6e4+(2.1e4 if CT==0 else 0),CT if CT==0 else 0.)[0]/y if CT==0 else exposure_run(2.,1.,x,8.125e4,0.)[0]/y
    print(tag,lbl,'pilot',np.round(pil,1),'squares %.2f-%.2f med %.2f'%(s.min(),s.max(),np.median(s)),'circles %.2f-%.2f med %.2f'%(c.min(),c.max(),np.median(c)),flush=True)
if which=='kdec': go('k_dec 37.5 (1.5e-4 s-1 x 50% yield)',{'O3_decay_OH.k_dec':37.5})
if which=='noCO3': go('carbonate a pure OH sink',{},2.125e4,0.)
if which=='no23': go('no BrO+BrO2-',{'BrO_BrO2m.k23':1e-3})
if which=='noH': go('no H+/Br- adduct routes',{'ad_H.k11':1e-3,'ad_Br.k12b':1e-3})
if which=='no23noself': go('no BrO+BrO2-, no Br2 self, no Br2+BrO2-',{'BrO_BrO2m.k23':1e-3,'Br2_self.k2s':1e-3,'Br2_BrO2m.k24':1e-3})
