"""Model edits saved from the Model tab's functions, on a plant at 10 C: RHS after reopening the flowsheet against the unedited plant with the same values by parameter_values, and hand changes. Plus a project model that extends the edited one."""
import shutil,pathlib,numpy as np,jax.numpy as jnp,aquakin,yaml
from aquakin.plant.model_edit import save_model_edits,model_document
from aquakin.plant.spec import load_spec_file
D=pathlib.Path(__file__).parent/'proj'/'medit'; shutil.rmtree(D,ignore_errors=True); (D/'models').mkdir(parents=True); print(aquakin.__file__)
m=aquakin.load_model('asm1')
(D/'models'/'child.yaml').write_text("model: {name: child, extends: ./asm1e.yaml}\nparameters:\n  bH: {value: 0.5}\n")
def mk(a,b): 
    p=aquakin.Plant('e',time_unit='d'); p.add_unit(aquakin.CSTRUnit('t1',a,500.,['feed'],conditions={'T':283.15},aeration=aquakin.Aeration(kla=100.))); p.add_influent('feed',a.influent({'SS':100.,'SNH':30.,'XS':100.,'SALK':7.},Q=1000.),to='t1.feed'); return p
p=mk(m,m); p.to_spec(str(D/'flowsheet.yaml')); y=jnp.asarray(m.concentrations(dict(SS=10.,XB_H=1500.,XB_A=100.,SNH=10.,SO=2.,SNO=5.,SALK=5.,XS=50.,SND=2.,XND=3.,XP=100.)))
E={'parameters':{'muH':{'value':'4.0'},'Y_H':{'value':'0.6'},'KNH_A':{'value':'0.5'}}}
r=save_model_edits(load_spec_file(D/'flowsheet.yaml'),D/'flowsheet.yaml',model='asm1',edits=E,name='asm1e'); print(r['model_file'],r['units'],r['references']); print(pathlib.Path(r['model_file']).read_text() if pathlib.Path(r['model_file']).exists() else (D/r['model_file']).read_text())
q=aquakin.Plant.from_spec(str(D/'flowsheet.yaml')); g=q.derivative(y); w=p.derivative(y,p.parameter_values({'asm1.muH':4.,'asm1.Y_H':.6,'asm1.KNH_A':.5})); print('edited values','OK' if np.allclose(g,w,rtol=1e-12) else ('***',np.asarray(g),np.asarray(w)))
c=aquakin.load_model_from_file(str(D/'models'/'child.yaml')); g=mk(c,c).derivative(y); w=p.derivative(y,p.parameter_values({'asm1.muH':4.,'asm1.Y_H':.6,'asm1.KNH_A':.5,'asm1.bH':.5})); print('child model','OK' if np.allclose(g,w,rtol=1e-12) else ('***',np.asarray(g),np.asarray(w)))
d=model_document('asm1e',str(D/'models'/'asm1e.yaml')); rx=[x['name'] for x in d['reactions']]; print(rx)
# edit a coefficient and add a species with a reaction, in place
E2={'species':{'XQ':{'new':True,'units':'g_COD/m3','default_concentration':'0','phase':'particulate','composition':{'COD':'1','N':'i_XB'}}},'reactions':{rx[0]:{'stoichiometry':{'SALK':'-i_XB/14 - 0.01'}},'grow_q':{'new':True,'rate':'0.7*[SS]','stoichiometry':{'SS':'-2','XQ':'1','SO':'-1'}}}}
r=save_model_edits(load_spec_file(D/'flowsheet.yaml'),D/'flowsheet.yaml',model='asm1e',edits=E2); print([x['message'][:120] for x in r['references']])
q=aquakin.Plant.from_spec(str(D/'flowsheet.yaml')); M=q.units['t1'].model; y2=jnp.asarray(M.concentrations({**{k:float(v) for k,v in zip(m.species,y)},'XQ':7.})); g=dict(zip(M.species,np.asarray(q.derivative(y2))))
w0=p.derivative(y,p.parameter_values({'asm1.muH':4.,'asm1.Y_H':.6,'asm1.KNH_A':.5})); W=dict(zip(m.species,np.asarray(w0))); muH=4*1.059224**(-10); rho=muH*10/(10+20)*2/2.2*1500
W['SALK']+=-.01*rho; W['SS']-=1.4*10; W['SO']-=7.; W['XQ']=7.-1000/500*7.; print('in-place edit','OK' if all(abs(g[k]-W[k])<1e-6*max(1,abs(W[k])) for k in g) else ('***',{k:(g[k],W[k]) for k in g if abs(g[k]-W[k])>1e-6*max(1,abs(W[k]))}))
