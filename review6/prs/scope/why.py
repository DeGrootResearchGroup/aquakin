import cure,scope as _s
from scope import *
def why(n,mk,rts):
    out=[]
    for on in(False,True):
        cure.ON[0]=on; f,a=mk(); base=np.asarray(a(1e-6))
        if not on: ref=go(lambda:f(1e-10,base*1e-4,False)); ref=ref if ref[0] is not None else go(lambda:f(1e-9,base*1e-3,True))
        for rt,at in rts:
            cure.W[:]=[0.,0]; y=go(lambda:f(rt,at,False)); A=np.asarray(a(rt)) if at is None else at
            e="FAIL "+y[1][:18] if y[0] is None or ref[0] is None else f"max err {err(y[0],ref[0],rt,A).max():.3g} tol"
            print(f"{n:50}{rt:.0e} {str(at):6} {'residual also tested' if on else 'default             '} {e} {y[1] if y[0] is not None else ''}"+("" if on else f"  accepted stages off by >10 tol over the step: {cure.W[1]}, worst {cure.W[0]:.3g}"),flush=True)
def mp():
    m=load_model("precipitation_metal_phosphate"); te=np.linspace(2,20,37)
    for a0 in(1e-3,1e-4,1e-5): why(f"metal_phosphate PO4 rises pH6 atol {a0:g}",lambda:tank(m,{"S_Fe3":"2.0","S_PO4":"1.0+0.5*max(t-5,0)"},20.,te,50.,cond={"pH":6.}),((1e-4,a0),))
def show():
    m=load_model("precipitation_metal_phosphate"); te=np.linspace(2,20,7); f,a=tank(m,{"S_Fe3":"2.0","S_PO4":"1.0+0.5*max(t-5,0)"},20.,te,50.,cond={"pH":6.}); print(list(m.species))
    for rt,at in((1e-10,1e-13),(1e-4,1e-3),(1e-6,1e-3),(1e-4,None)): print(rt,at); print(np.array2string(f(rt,at,False),precision=3))
def metalwhy():
    m=load_model("precipitation_metal_phosphate_bounded"); te=np.linspace(2,20,37)
    for lab,ex,pH in(("PO4 rises past Fe",{"S_Fe3":"2.0","S_PO4":"1.0+0.5*max(t-5,0)"},7.5),("PO4 rises past Fe",{"S_Fe3":"2.0","S_PO4":"1.0+0.5*max(t-5,0)"},6.),("Fe rises past PO4",{"S_PO4":"2.0","S_Fe3":"1.0+0.5*max(t-5,0)"},7.5)):
        why(lab+f" pH{pH}",lambda:tank(m,ex,20.,te,50.,cond={"pH":pH}),((1e-4,None),(1e-6,None),(1e-4,1e-3)))
if __name__=="__main__":
    for a in sys.argv[1:]: globals()[a]()
