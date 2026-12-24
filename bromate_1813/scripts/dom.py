import sys; tag0=sys.argv[1]; mode=sys.argv[2]
t=open(f'../yaml/{tag0}.yaml').read().rstrip().replace('\n# Evaluate the rates','  - name: DOC\n    units: "mg/L"\n    description: "dissolved organic carbon"\n    default: 0.0\n\n# Evaluate the rates',1)
t+='''

  - name: CO3_DOM
    description: "variant"
    rate: "kd * {DOC} * [CO3rad]"
    parameters:
      kd:
        value: 40.0
        units: "L/mg/s"
        bounds: [0.4, 4000.0]
    stoichiometry:
      CO3rad: -1
'''
tag=f'{tag0}_dom'; f=f'../yaml/{tag}_{mode}.yaml'; open(f,'w').write(t+'\n')
src=open('run.py').read().split("ks=[]")[0].replace("f'../yaml/{tag}.yaml'","f")
src=src.replace("kw=dict(pH=pH,OH_scavenging=scav); ","kw=dict(pH=pH,OH_scavenging=scav,DOC=DOC); ").replace("m.parameter_values({'pKa_HOBr':9.0})","m.parameter_values({'pKa_HOBr':9.0,'O3_decay_OH.k_dec':KD})")
sys.argv=['x',tag]; DOC=0.;KD=175/3; exec(src)
P=[(.22,2.,2.28),(1.79,2.,2.98),(2.03,3.5,5.85),(3.33,3.5,5.45)]
if mode=='pilot':
    for KD in (175/3,37.5):
        for DOC in (0.,1.,2.5,4.):
            for lab,sc,sk in (('CO3only',0.,0.),('both',2.5e4*DOC,0.),('both+Br',2.5e4*DOC,2e3/2.4*DOC)):
                if DOC==0 and lab!='both': continue
                if lab=='both+Br' and (not has or KD<50): continue
                print(tag0,f'kdec {KD:.1f} DOC {DOC} {lab:8s}',np.round([float(exposure_run(o,b,[c],sc,2.5e-3,sk)[0][0]) for b,o,c in P],1),flush=True)
elif mode=='kras':
    R=[('0.22',.22,2.,2.31,.90,5),('2.09/2',2.09,2.,2.98,1.82,56),('2.09/3.5',2.09,3.5,5.85,4.08,141),('3.72/3.5',3.72,3.5,5.57,3.64,120),('blind',.22,3.5,4.05,1.58,27)]
    for KD in (175/3,37.5):
        for lab,DOC,sc in (('no DOM',0.,0.),('CO3 only',2.8,0.),('CO3+OH',2.8,2.5e4*2.8)):
            X=np.array([exposure_run(o,b,[lo,hi],sc,2.07e-3)[0] for _,b,o,hi,lo,_ in R]); hi=X[:,1]; ms=np.array([r[-1] for r in R])
            q=np.log(hi/ms); q[0]=0 if 3.3<=hi[0]<=6.7 else np.log(hi[0]/(3.3 if hi[0]<3.3 else 6.7))
            hits=int(2.3<=hi[0]<=8.7)+int((abs(hi[1:4]/ms[1:4]-1)<=.3).sum())
            print(tag0,f'kdec {KD:.1f} {lab:8s} HIGH',np.round(hi,1),'LOW',np.round(X[:,0],1),f'rms {np.sqrt((q[:4]**2).mean()):.2f} hits {hits}/4 pair {np.sqrt(hi[2]*hi[3])/np.sqrt(141*120):.2f} blind {hi[4]/27:.2f}',flush=True)
elif mode=='lake':
    L={'Zurich DOC1.7':(1.7,2.5e-3,[(3.25,50),(5.6,109),(7.45,111),(9.0,159),(10.35,148),(11.5,155),(13.0,213),(14.8,227),(15.8,208)]),
       'Zurich 1:1 .85':(.85,2.5e-3,[(1.9,46),(3.7,77),(5.3,110),(6.65,146),(7.85,169),(12.6,216),(15.55,254)]),
       'Greif. DOC3.5':(3.5,3.8e-3,[(2.35,50),(2.95,56),(3.4,62),(3.8,67),(4.95,79),(5.5,85)]),
       'Greif. 1:1 1.75':(1.75,3.8e-3,[(1.55,30),(2.6,35),(3.5,43),(4.25,47),(4.9,59),(7.15,83),(8.3,94),(8.95,100),(9.6,112)])}
    for KD in (175/3,37.5):
        for nm,(D,CT,pts) in L.items():
            x,y=np.array(pts).T
            for lab,DOC,sc in (('no DOM',0.,0.),('DOM both',D,2.5e4*D)):
                r=exposure_run(2.,1.,x,sc,CT)[0]/y; print(tag0,f'kdec {KD:.1f} {nm:15s} {lab:8s} {r.min():.2f}-{r.max():.2f} med {np.median(r):.2f}',flush=True)
else:
    for KD in (175/3,37.5):
        for nm,data,sc,CT in (('circles',v.FIGURE_10,v.FIGURE_10_SCAVENGING,0.),('squares',v.FIGURE_10_SQUARES,0.,2.5e-3)):
            x,y=np.array(data).T; r=exposure_run(2.,1.,x,sc,CT)[0]/y; print(tag0,f'kdec {KD:.1f} lab {nm} {r.min():.2f}-{r.max():.2f} med {np.median(r):.2f}',flush=True)
