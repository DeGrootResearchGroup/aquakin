"""An untransformed parameter whose best value is (nearly) zero: the finite-difference Hessian's step is 1e-3 of that value."""
from common import *
m=load(CHAIN); C0=np.array([1.,0.]); t=np.array([.5,1,2,4,6,8.])
for tol in ((1e-6,None),(1e-9,1e-12)):
  r=reactor(m,*tol)
  for target in (1e-1,1e-3,1e-5,1e-7,1e-9):
    # noise-free data at k2=target
    Y=chain(.5,target,.6,1.,0.,t); out=[]
    for meth in ("fd","gauss_newton"):
        f,w=quiet(aquakin.calibrate,r,C0,Y,t,["k2","f"],loss="nll",sigma=.02,transforms={"k2":"none","f":"none"},laplace=aquakin.LaplaceConfig(method=meth),optimizer=aquakin.OptimizerConfig(method="gauss_newton",tol=1e-10,use_model_bounds=False))
        out.append((f.params_named["k2"],f.params_named_std["k2"],f.params_named_std["f"],w))
    print(tol,target,*out)
