"""The t10 gradient with the time column of the pattern declared full: RIGHT is the dense value there (-14.98873677)."""
import aquakin.plant.colored as c
o=c.ColoredJacobianManager._build_and_guard
def new(self,*a,extra_pattern,context,**k):
    if "stable_adjoint" in context: extra_pattern=extra_pattern.copy(); extra_pattern[:-1,-1]=True
    return o(self,*a,extra_pattern=extra_pattern,context=context,**k)
c.ColoredJacobianManager._build_and_guard=new
import sys,pathlib; sys.argv=["x","1.0","5.0"]
exec(pathlib.Path("t10_time_column_grad.py").read_text().split('print("reverse, dense')[0])
