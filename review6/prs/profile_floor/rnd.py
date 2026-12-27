"""Thousands of random profiles in closed form, fed to the three trees' interval function. Error = worst error of a bound over its true width, and in cells."""
from core import *; import sys
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 0); NN=int(sys.argv[2]) if len(sys.argv)>2 else 20000
def shape():
    k=rng.choice(['parab','skew','wallR','wallL','wall2','flat','two','log','cubic','abs']); s=rng.choice([-1,1])
    w=10**rng.uniform(.3,2.5)
    if k=='parab': f=lambda u:1.92*u**2
    if k=='skew': c=rng.uniform(-.9,.9); f=lambda u:1.92*u**2*np.exp(-c*np.tanh(u/2))
    if k in('wallR','wallL'):  # exp(wu)-1-wu, scaled so the flat side crosses at -1..-5
        L=rng.uniform(1,5); s=1 if k=='wallR' else -1; A=1.92/(np.exp(-w*L)-1+w*L); f=lambda u:A*(np.exp(np.minimum(w*u*s,600))-1-w*u*s)
    if k=='wall2': f=lambda u:.3*u**2+np.exp(np.minimum(w*(u-1),600))+np.exp(np.minimum(-w*(u+rng_c),600)); rng_c=rng.uniform(.5,2)
    if k=='flat': p=rng.choice([4,6,10]); f=lambda u:1.92*np.abs(u)**p
    if k=='two': a=rng.uniform(.2,1.5); b=rng.uniform(0,1); f=lambda u:1.92*((u**2-a**2)**2/a**2/2+b*u*.2)
    if k=='log': f=lambda u:rng_n*(np.exp(-np.minimum(u*rng_s,50))+u*rng_s-1); rng_n=rng.uniform(1,10); rng_s=rng.choice([-1,1])*rng.uniform(.5,2)
    if k=='cubic': c=rng.uniform(0,.3); f=lambda u:1.92*(u**2+c*np.abs(u)**3)
    if k=='abs': c=rng.uniform(.3,3); f=lambda u:1.92*np.where(u>0,c*u,-u)
    return k,(lambda x,f=f:f(np.asarray(x,float)))
R=[]
for t in range(NN):
    k,f=shape(); lo,hi=-8,8; (a,b),_=true(f,lo,hi,n=20001)
    if a is None or b is None: continue
    W=b-a; n=int(rng.choice([5,7,9,11,15,21,31,41])); m=rng.uniform(.05,1.5,2); g=np.linspace(a-m[0]*W,b+m[1]*W,n)
    un=rng.random()<.3
    if un: g=np.sort(np.r_[g[0],g[-1],rng.uniform(g[0],g[-1],n-2)])
    nz=None if rng.random()<.6 else rng.normal(size=n)*10**rng.uniform(-6,-2)
    c,dl=ints(f,g,noise=nz); low=int((dl<1.92).sum())
    e={}
    for q,(x,y) in c.items(): e[q]=max(abs(x-a) if x is not None else 9*W,abs(y-b) if y is not None else 9*W)/W
    ia=np.searchsorted(g,a); ib=np.searchsorted(g,b); cell=max(g[min(ia+1,n-1)]-g[max(ia-2,0)],g[min(ib+1,n-1)]-g[max(ib-2,0)])/3/W if un else (g[1]-g[0])/W
    R.append((k,un,nz is not None,n,low,e['branch'],e['main'],e['old'],cell,(a,b),c,g,dl))
print(len(R)); K=sorted({r[0] for r in R}); E=np.array([r[5:9] for r in R]); low=np.array([r[4] for r in R]); kk=np.array([r[0] for r in R])
for lab,sel in(('all',low>0),('3+ low points',low>=3)):
    print(lab,int(sel.sum()),'| mean error b/m/o',E[sel,:3].mean(0).round(4),'99%',np.quantile(E[sel,:3],.99,0).round(3),'max',E[sel,:3].max(0).round(3),'| worse than main by >1%:',int((sel&(E[:,0]>E[:,1]+.01)).sum()),'>5%',int((sel&(E[:,0]>E[:,1]+.05)).sum()),'better by >1%',int((sel&(E[:,0]<E[:,1]-.01)).sum()),'>5%',int((sel&(E[:,0]<E[:,1]-.05)).sum()),'| worse than 0.6.0 by >1 cell',int((sel&(E[:,0]>E[:,2]+E[:,3])).sum()))
    for q in K: z=sel&(kk==q); print('  ',q,int(z.sum()),'mean',E[z,:3].mean(0).round(4),'max',E[z,:3].max(0).round(3),'worse main >1%/5%',int((z&(E[:,0]>E[:,1]+.01)).sum()),int((z&(E[:,0]>E[:,1]+.05)).sum()),'better',int((z&(E[:,0]<E[:,1]-.01)).sum()),int((z&(E[:,0]<E[:,1]-.05)).sum()),'>old+cell',int((z&(E[:,0]>E[:,2]+E[:,3])).sum()))
F=lambda c:tuple(None if x is None else round(float(x),3) for x in c)
def show(t,key,sel):
    print('\n'+t)
    for i in sorted(np.flatnonzero(sel),key=lambda i:-key[i])[:10]: r=R[i]; print(f"  {r[0]} uneven {int(r[1])} noise {int(r[2])} n {r[3]} low {r[4]} cell/W {r[8]:.2f}: true {F(r[9])} branch {F(r[10]['branch'])} main {F(r[10]['main'])} 0.6.0 {F(r[10]['old'])}")
show('worst against main (3+ low)',E[:,0]-E[:,1],low>=3); show('worst against 0.6.0 (3+ low)',E[:,0]-E[:,2]-E[:,3],low>=3); show('worst of branch (3+ low)',E[:,0],low>=3); show('worst against main, 1-2 low',E[:,0]-E[:,1],(low<3)&(low>0))
import pickle; pickle.dump([(r[:12]) for r in R],open('R.pkl','wb')) if 0 else None
