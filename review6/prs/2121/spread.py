import sys,warnings; warnings.simplefilter("ignore")
sys.argv=["x"]; exec(open("/tmp/claude-0/s/258095737608/scratchpad/r6/prs/2121/edit.py").read().split("for kind in sys.argv")[0])
m0=load_model_from_file(FX); o=lambda k,r:round(float(sol(k,r)[-1].ravel()[0]),6)
for k in ("disp","pfr"):
    if k=="pfr": o=lambda k,r:round(float(sol(k,r)[-1,0]),6)
    m=model(); a=mk(k,model=m,length=1.); print(k,"built with 1:",o(k,a))
    try: a.length=2.; print("  edited to 2:",o(k,a))
    except Exception as e: print("  ",type(e).__name__,str(e)[:90])
    print("  NEW reactor, length 2, same model:",o(k,mk(k,model=m,length=2.)),"| RIGHT, its own model:",o(k,mk(k,length=2.)))
