import sys,warnings,pathlib,csv
import aquakin; from aquakin.study import check_study,read_trajectory,run_study
print(aquakin.__file__)
for f in sorted(pathlib.Path(sys.argv[1]).glob("*/studies/s")):
    g=lambda: float(read_trajectory(f/"results"/"streams.csv",["effluent.XI"])[1]["effluent.XI"][20])
    s=check_study(f); a=g(); print(f.parts[-3],"state",s.state if hasattr(s,'state') else s,getattr(s,'changes',getattr(s,'reasons',"")),"saved XI",a)
    if "rerun" in sys.argv: 
        try: run_study(f,replace=True); print("    rerun XI",g(),check_study(f).state if hasattr(s,'state') else "")
        except Exception as e: print("    rerun",type(e).__name__,str(e)[:200])
