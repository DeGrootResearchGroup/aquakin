"""A feed with named constants replaced by a study's and by a scenario's table. RIGHT: closed form of the tank (k = 1.5)."""
import sys; sys.argv=['x']; exec(open('fs.py').read().split("if __name__")[0])
s=yaml.safe_load((R/'flowsheet.yaml').read_text()); u=s['units']['feed']; u['composition']={'A':'c0*(1+0.5*sin(t))','B':0.0}; u['constants']={'c0':200.0}; (R/'flowsheet.yaml').write_text(yaml.safe_dump(s,sort_keys=False)); (R/'f.csv').write_text('t,Q,A,B,T\n0,100,200,0,288.15\n5,100,200,0,288.15\n')
T=dict(streams=['tank'],time={'t_span':[0,3],'t_eval':t.tolist()})
for n,q in (('sim',dict(kind='simulate',influents={'feed':'../../f.csv'},**T)),('scen',dict(kind='scenarios',scenarios={'base':{},'tab':{'influents':{'feed':'../../f.csv'}},'c':{'feed.c0':100.}},**T))):
    d=R/'studies'/n; d.mkdir(parents=True); (d/'study.yaml').write_text(yaml.safe_dump({'study':q}))
    try:
        run_study(d)
        for x in sorted((d/'results').rglob('streams.csv')): a=np.genfromtxt(x,delimiter=',',names=True)['tankA']; print(n,x.parent.name,'max|A-table answer|',np.abs(a-f(1.5)[:,0]).max(),'last',a[-1])
    except Exception as e: print(n,'ERR',type(e).__name__,str(e)[:250])
