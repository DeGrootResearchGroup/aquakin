import sys,warnings; warnings.simplefilter("ignore")
sys.argv=["x"]; exec(open("edit.py").read().split("for kind in sys.argv")[0]); print(aquakin.__file__)
def show(l,f):
    try: print(l,f(),flush=True)
    except Exception as e: print(l,type(e).__name__,str(e)[:260],flush=True)
def scan():
    r=mk("disp"); o=[]
    for v in(.25,.5,1.): r.velocity=v; o.append(round(float(sol("disp",r)[-1].ravel()[0]),6))
    return o
show("velocity assigned",scan); show("velocity built   ",lambda:[round(float(sol("disp",mk("disp",velocity=v))[-1].ravel()[0]),6) for v in(.25,.5,1.)])
M=np.array([True,False]); 
def fm():
    r=mk("bio"); r.fixed_mask=jnp.asarray(M); return sol("bio",r)[-1].ravel()[:4]
show("fixed_mask assigned before the first solve",fm); show("default mask",lambda:sol("bio",mk("bio"))[-1].ravel()[:4]); show("fixed_mask built",lambda:sol("bio",mk("bio",fixed_mask=M))[-1].ravel()[:4])
