import vjp,sys; w=sys.argv.pop(1); vjp.patch(sysw=1e-5) if sys.argv.pop(1)=='sysw' else vjp.patch(ad=True)
if w=='trace':
    from trace_ import *
    for sc in(1.,1e-9,1e-12):
        p,f,q,c,w=grad(sc,IntegratorConfig(colored_jacobian=True)); _,_,_,d,_=grad(sc,IntegratorConfig(colored_jacobian=False)); print(TREE,'reverse check: M ~',sc,'largest error',f'{np.max(abs(c-d))/np.max(abs(d)):.1e}','warnings',len(w),flush=True)
else: src=open('near0.py').read(); exec(src.replace("(('|y|+1',_old),('|y|',new))","(('reverse check',_old),)"))
