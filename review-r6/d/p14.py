import aquakin,re,warnings,io,contextlib,subprocess; warnings.simplefilter('ignore')
t=subprocess.run(['git','-C','/home/user/aquakin','show','v0.6.0:docs/fit_uncertainty.md'],capture_output=True,text=True).stdout
ns={}; exec(re.search(r'```python\n(.*?)```',t,re.S).group(1),ns)
r=aquakin.identifiability(ns['joint']); print(aquakin.__file__,ns['C0'].shape,ns['params'].shape,len(r.unidentifiable),r.names,r.correlation)
