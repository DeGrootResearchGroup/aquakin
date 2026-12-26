"""Run on 0.6.0: rec6.py out.pkl  -- every reg1/reg2 plant: first solve recorded, to_spec and sol.save written."""
import sys, os, pickle, numpy as np, pathlib; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aquakin, runner; D = pathlib.Path(os.path.dirname(os.path.abspath(__file__)))/'files6'; D.mkdir(exist_ok=True)
import reg1, reg2; print(aquakin.__file__)
real = aquakin.Plant.solve; cur = {}
class Stop(Exception): pass
def solve(self, t_span, t_eval=None, params=None, **k):
    s = real(self, t_span, t_eval, params, **k)
    if cur['n'] < 2 and not k.get('events'):
        d = D/f"{cur['name']}_{cur['n']}"; cur['n'] += 1; import shutil; shutil.rmtree(d, ignore_errors=True); d.mkdir()
        rec = dict(t_span=t_span, t_eval=None if t_eval is None else np.asarray(t_eval), y0=None if k.get('y0') is None else np.asarray(k['y0']), state=np.asarray(s.state), t=np.asarray(s.t), names=self.state_names(), streams=self.list_streams(), order=[u for u in self.state_names()])
        rec['S'] = {n: (lambda e: (np.asarray(e.Q), np.asarray(e.C)))(self.stream(s, n)) for n in self.list_streams()}
        try: rec['ev'] = self.evaluate(s).as_dict()
        except Exception as e: rec['ev'] = repr(e)
        try: self.to_spec(d/'flowsheet.yaml'); 
        except Exception as e: rec['specerr'] = repr(e); print('SPEC', cur['name'], repr(e)[:300])
        try: s.save(d/'run', streams=list(self.list_streams()))
        except Exception as e: rec['saveerr'] = repr(e); print('SAVE', cur['name'], repr(e)[:300])
        pickle.dump(rec, open(d/'rec.pkl', 'wb'))
    return s
aquakin.Plant.solve = solve
for M in (reg1, reg2):
    for k, f in sorted(vars(M).items()):
        if k[0] == 'c' and k[1:3].isdigit():
            cur.update(name=f'{M.__name__}_{k}', n=0)
            try: f({})
            except Exception as e: print(k, repr(e)[:200])
            print(k, cur['n'], flush=True)
