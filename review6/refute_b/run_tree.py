"""Run a script of this folder on another source tree: python run_tree.py <tree> <script> [args]"""
import sys, runpy
sys.path.insert(0,sys.argv[1]); sys.meta_path=[f for f in sys.meta_path if "ditable" not in getattr(f,"__name__",type(f).__name__)+str(getattr(f,"__module__",""))]
import aquakin; assert aquakin.__file__.startswith(sys.argv[1]), aquakin.__file__
print("tree",sys.argv[1]); sys.argv=sys.argv[2:]; runpy.run_path(sys.argv[0],run_name="__main__")
