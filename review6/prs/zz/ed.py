"""The editor's unit check: defaults of each kind, then impossible settings."""
import warnings; warnings.simplefilter("ignore")
import aquakin
from aquakin.plant.catalog import check_unit
B={"ideal_clarifier":dict(model="asm1",underflow_Q=10.),"cstr":dict(model="asm1",volume=100.,input_port_names=["in"]),"uv":dict(model="asm1",volume=10.,intensity=5.,d10=20.),"storage_tank":dict(model="asm1",volume=100.,output_flow=5.),"influent":dict(model="asm1",Q=100.,composition={"SS":60.})}
def go(k,**s):
    try: r=check_unit(k,"u",B[k]|s)
    except TypeError: r=check_unit(kind=k,name="u",settings=B[k]|s)
    except Exception as e: r=f"{type(e).__name__} {e}"
    print(k,s,str(r)[:230])
for k in B: go(k)
go("ideal_clarifier",capture_efficiency=1); go("ideal_clarifier",capture_efficiency=1.25); go("cstr",aeration={"kla":100.,"ref_T":20.}); go("cstr",aeration={"kla":-5.}); go("uv",uvt=65.); go("uv",uvt=65.,uvt_ref=70.); go("storage_tank",initial_fraction=50.); go("influent",composition={"SS":-60.}); go("influent",Q="100+150*sin(2*pi*t)")
