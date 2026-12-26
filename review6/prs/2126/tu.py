from cases import *
warnings.simplefilter("ignore")
import aquakin; print(aquakin.__file__); out={}
for n,(y,t) in C.items():
    p=os.path.join(tempfile.mkdtemp(),"m.yaml"); open(p,"w").write(y)
    try: out[n]=(aquakin.load_model_from_file(p).time_unit,t)
    except Exception as e: out[n]=("ERR "+str(e).replace("\n"," ")[-200:],t)
json.dump(out,open(sys.argv[1],"w"))
