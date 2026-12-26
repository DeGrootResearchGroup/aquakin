import warnings; warnings.simplefilter("ignore")
import glob, subprocess, yaml
from detect import suspects
for f in sorted(glob.glob("old/*.yaml")+glob.glob("new/*.yaml")): print(f, suspects(f),flush=True)
