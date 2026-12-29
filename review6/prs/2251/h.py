# overriding solve etc. as a convenience, and assigning after a solve: what each version does
exec(open("2251/f.py").read().split('w("plain Plant"')[0])
class Conv(Plant):
  def solve(self,span=(0.,1.),**k):
    k.setdefault("t_eval",TE); return super().solve(span,**k)
p=build(Conv); r=w("own solve with defaults",lambda:p.solve()); print("override used:",r.t.shape, np.array_equal(num(r),num(sv(build(Plant)))))
p=build(Plant); a=sv(p); p.initial_state=lambda:2*Plant.initial_state(p); b=w("assigned after a solve",lambda:sv(p)); print("start changed:",float(b.state[0,8]/a.state[0,8]), not np.array_equal(num(a),num(b)))
