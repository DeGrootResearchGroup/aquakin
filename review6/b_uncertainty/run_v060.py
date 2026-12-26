"""Run a script of this folder on another aquakin source tree: python run_v060.py <tree> <script.py>"""
import sys
sys.meta_path=[f for f in sys.meta_path if "ditable" not in type(f).__name__+getattr(f,"__name__","")+str(getattr(f,"__module__",""))]
sys.path[:0]=[sys.argv[1],"."]
import aquakin; assert aquakin.__file__.startswith(sys.argv[1]), aquakin.__file__
from aquakin.integrate.calibrate import CalibrationResult as R
if not hasattr(R,"intervals"): R.degrees_of_freedom=None; R.intervals=lambda s,l=.95:{"k1":None}
exec(open(sys.argv[2]).read())
