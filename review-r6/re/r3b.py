from aquakin.study import read_results, study_charts, study_mass_balance
b="/tmp/claude-0/s/454775769116/scratchpad/e/work/up/b1/studies/frozen"
for n,f in {"saved":lambda:read_results(b,"streams",columns=["effluent.SNH"],stats=True)["stats"]["effluent.SNH"]["max"],"ras":lambda:read_results(b,"stream:ras",columns=["ras.SNH"]),"chart TN":lambda:len(study_charts(b,"effluent",["TN"])),"balance":lambda:study_mass_balance(b)}.items():
    try: print(n,str(f())[:100])
    except Exception as e: print(n,type(e).__name__,str(e)[:220])
