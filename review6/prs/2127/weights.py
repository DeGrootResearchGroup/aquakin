src=open('ints.py').read().split("E={")[0]; exec(src)
t2=T[:2]; Ya,Yb=Yf+.5,f(.45,.7,20.,1.)[:2]-1.
for loss,kw in (('mse',{}),('wmse',{'sigma':2.}),('nll',{'sigma':2.})):
    z=L.calibrate(r,[np.array(C0),np.array([20,1])],[Ya,Yb],[T,t2],fr,loss=loss,optimizer=O,**kw); k,q=map(float,z.params); e1,e2=(f(k,q,50.,4.)-Ya),(f(k,q,20.,1.)[:2]-Yb)
    s=kw.get('sigma',1.); print(loss,'GOT',float(z.loss),'sum of batch means',np.mean((e1/s)**2)+np.mean((e2/s)**2),'half sum',.5*(np.sum((e1/s)**2)+np.sum((e2/s)**2)))
