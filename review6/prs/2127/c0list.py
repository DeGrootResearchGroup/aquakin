src=open('ints.py').read().split("E={")[0]; exec(src)
for C in ([50,4],[50.,4.],np.array([50,4])):
    try: z=L.profile_likelihood(r,C,Y,T,fr,profile_param='k',grid=np.linspace(.3,.7,5),sigma=1,optimizer=O); print(type(C).__name__,C,z.ci)
    except Exception as e: print(type(C).__name__,C,type(e).__name__,str(e)[:150])
