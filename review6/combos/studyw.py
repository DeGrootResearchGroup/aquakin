"""python studyw.py <dir>: project + studies written and run by whichever version runs it."""
import sys,os,pathlib,shutil; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *; from aquakin.study import run_study, check_study
print(aquakin.__file__); D=pathlib.Path(sys.argv[1]).absolute(); shutil.rmtree(D,ignore_errors=True); D.mkdir(parents=True); os.chdir(D)
m=mod('asm1')
def plant(): return line(m,InfluentExpression(m,**VAR),aer=aquakin.Aeration(do_setpoint=2.))
def st(n,t): d=D/'studies'/n; d.mkdir(parents=True); (d/'study.yaml').write_text(t); return d
OV="{asm1.muA: 0.6, sp.rec: 3000.0, aerobic_aeration.setpoint: 1.0}"
def main():
    p=plant(); p.to_spec('flowsheet.yaml'); print([n for n in p.parameter_names() if not n.startswith('asm1.')])
    st('sim',f"study:\n  kind: simulate\n  parameters: {OV}\n  initial_state: steady\n  time:\n    t_span: [0, 2]\n    t_eval: {{start: 0, stop: 2, num: 97}}\n  streams: [effluent, wastage]\n")
    st('lean',f"study:\n  kind: simulate\n  parameters: {OV}\n  initial_state: steady\n  time:\n    t_span: [0, 2]\n    t_eval: {{start: 0, stop: 2, num: 97}}\n  streams: [effluent]\n  states: none\n")
    L="  limits:\n    - {stream: effluent, channel: TN, max: 15, basis: mean, period: 0.5}\n    - {stream: effluent, channel: SNH, max: 4, basis: percentile, q: 95}\n"
    for s in('sim','lean'): st('ev_'+s,f"study:\n  kind: evaluate\n  simulation: {s}\n  window: [1, 2]\n  indices: true\n{L}  costs: {{energy_price: 0.12, currency: CAD}}\n  grid_factor: 0.1\n")
    st('scen',f"study:\n  kind: scenarios\n  parameters: {{asm1.muA: 0.6}}\n  scenarios:\n    base: {{}}\n    rec: {{sp.rec: 3000.0}}\n    cold: {{aerobic.T: 283.15, anoxic.T: 283.15}}\n  streams: [effluent]\n  limits:\n    - {{stream: effluent, channel: TN, max: 15, basis: mean}}\n    - {{stream: effluent, channel: SNH, max: 4, basis: max}}\n")
    st('scent',f"study:\n  kind: scenarios\n  initial_state: steady\n  sweep:\n    clar.underflow_Q: [1020, 1040]\n  time:\n    t_span: [0, 1]\n    t_eval: {{start: 0, stop: 1, num: 49}}\n  streams: [effluent]\n{L}")
    q=p.parameter_values({'asm1.muA':.6}); s=p.solve((0.,2.),jnp.linspace(0,2,17),params=q); e=p.stream(s,'effluent',q); sn=np.asarray(e.C_named('SNH'))*(1+.03*np.sin(np.arange(17)*7.3)); so=np.asarray(e.C_named('SNO'))*(1+.03*np.sin(np.arange(17)*3.3))
    d=st('cal',"study:\n  kind: calibrate\n  free: [asm1.muA]\n  observables:\n    - {stream: effluent, channels: [SNH, SNO]}\n  data: data.csv\n  sigma: [0.2, 0.3]\n  laplace: true\n  use_priors: false\n"); 
    (d/'data.csv').write_text('t,effluent.SNH,effluent.SNO\n'+''.join(f'{t!r},{a!r},{b!r}\n' for t,a,b in zip(map(float,np.linspace(0,2,17)),map(float,sn),map(float,so))))
    st('fish',"study:\n  kind: fisher\n  free: [asm1.muA, asm1.KNH_A]\n  observables:\n    - {stream: effluent, channels: [SNH, SNO]}\n  sigma: [0.2, 0.3]\n  t_obs: {start: 0, stop: 2, num: 9}\n")
    ONLY=sys.argv[2:] or ("sim","lean","ev_sim","ev_lean","scen","scent","cal","fish")
    for n in ONLY:
        try: run_study(D/'studies'/n); print(n,'ok',check_study(D/'studies'/n),flush=True)
        except Exception as e: print(n,'EXC',type(e).__name__,str(e)[:400],flush=True)
if __name__=='__main__': main()
