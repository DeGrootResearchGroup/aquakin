import sys,json,warnings,pathlib,numpy as np; warnings.simplefilter("ignore")
from aquakin.utils import result_files as R
D=pathlib.Path("tmp/csv"); D.mkdir(parents=True,exist_ok=True)
F={"plain":"t,a.A,a.B\n0,1,2\n1,3,4\n","unit":"t [h],a.A [mg/L]\n0,1\n1,2\n","semi":"t;a.A;a.B\n0,5;1,5;2\n1;2;3,5\n","semi1row":"t;a.A\n0;1\n","semiint":"t;a.A\n0;1\n1;2\n","mixquote":'t,"a.x;y"\n0,1\n1,2\n',"crlf":"t,a.A\r\n0,1\r\n1,2\r\n","nan":"t,a.A\n0,nan\n1,\n","trail":"t,a.A,\n0,1,\n1,2,\n","space":"t, a.A\n0, 1\n1, 2\n","brk":"t,a.A[1]\n0,1\n1,2\n","T":"t,a.T\n0,293.15\n1,294\n","tsv":"t\ta.A\n0\t1\n","hdronly":"t,a.A\n","exp":"t,a.A\n0,1e-3\n1,1E3\n","dup":"t,a.A,a.A\n0,1,2\n1,3,4\n","upperT":"T,a.A\n0,1\n","mu":"t,a.A [µg/L]\n0,1\n1,2\n","blank":"t,a.A\n0,1\n\n1,2\n","comment":"# x\nt,a.A\n0,1\n"}
out={}
for k,t in F.items():
    f=D/(k+".csv"); f.write_text(t,encoding="utf-8")
    try: a,b=R.read_trajectory(f); out[k]=str((R.detect_csv_style(f),a.tolist(),{n:v.tolist() for n,v in b.items()}))
    except Exception as e: out[k]="ERR "+type(e).__name__+" "+str(e)[-120:]
json.dump(out,open(sys.argv[1],"w"))
