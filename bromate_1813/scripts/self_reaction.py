# b01/a + CO3rad + CO3rad -> nothing. Written as r = kx*[CO3]^2, stoich -1, so loss of CO3rad = kx*[CO3]^2:
# "k" convention (loss 2k c^2) -> kx = 2k ; "2k" convention -> kx = tabulated value.
import sys; tag0,kx=sys.argv[1],float(sys.argv[2])
t=open(f'../yaml/{tag0}.yaml').read().rstrip()
if kx: t+=f'''

  - name: CO3_self
    description: "variant"
    rate: "kx * [CO3rad] * [CO3rad]"
    parameters:
      kx:
        value: {kx}
        units: "M-1 s-1"
        bounds: [1.0, 1.0e12]
    stoichiometry:
      CO3rad: -1
'''
tag=f'{tag0}_s{kx:g}'; open(f'../yaml/{tag}.yaml','w').write(t+'\n')
sys.argv=['x',tag]; exec(open('run.py').read().split("ks=[]")[0])
def flow(o3,br,ctp,scav,CT):
    p=m.parameter_values({'pKa_HOBr':9.0}); t=np.concatenate([[0.],np.geomspace(1e-2,10800.,1500)])
    C=np.asarray(solve(start(O3=o3/48e3,Br=br/79904.,C_T=CT),8.,scav,t,p,rtol=1e-8).C).reshape(len(t),-1)
    o=C[:,ix['O3']]*48e3; cum=lambda y:np.concatenate([[0],np.cumsum(.5*(y[1:]+y[:-1])*np.diff(t))]); ct=cum(o)/60
    c=C[:,ix['CO3rad']]; a=1/(1+10**(9.0-8.0))
    s=cum(kx*c*c); b1=cum(4.3e7*c*C[:,ix['HOBr']]*a); b2=cum(1.1e8*c*C[:,ix['BrO2-']])
    A=lambda y:np.interp(ctp,ct,y); 
    te=np.interp(ctp,ct,t); w=(t>0)&(t<=te); sh=(kx*c*c)/(kx*c*c+4.3e7*c*C[:,ix['HOBr']]*a+1.1e8*c*C[:,ix['BrO2-']]+1e-40)
    last=t[w&(sh>.01)].max() if (w&(sh>.01)).any() else 0
    return A(C[:,ix['BrO3-']]*127.9e6),A(s),A(b1),A(b2),c[w].max(),t[w][c[w].argmax()],last,te,sh[w].max()
for nm,a in {'pilot .22':(2.,.22,2.28,0.,2.5e-3),'pilot 1.79':(2.,1.79,2.98,0.,2.5e-3),'pilot 2.03':(3.5,2.03,5.85,0.,2.5e-3),'pilot 3.33':(3.5,3.33,5.45,0.,2.5e-3),'squares 1st':(2.,1.,3.64,0.,2.5e-3),'squares last':(2.,1.,18.09,0.,2.5e-3),'circles_CT 1st':(2.,1.,3.7,6e4,2.5e-3),'circles_CT last':(2.,1.,18.5,6e4,2.5e-3)}.items():
    r=flow(*a); tot=sum(r[1:4]) 
    print(f'{tag0:4s} kx={kx:.3g} {nm:15s} BrO3 {r[0]:8.4f} self {100*r[1]/tot:.3f}% OBr {100*r[2]/tot:.1f}% BrO2 {100*r[3]/tot:.2f}% CO3max {r[4]:.1e}M at {r[5]:.2g}s; self>1% until {r[6]:.2g}s of {r[7]:.0f}s, peak {100*r[8]:.0f}%',flush=True)
