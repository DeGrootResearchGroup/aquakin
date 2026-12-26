import sys; sys.path.insert(0,'ex'); sys.argv=['x']
import aquakin, aquakin.integrate.experiment_design as ed
ed._design_scale=lambda v0,*,logarithmic: max(abs(v0),1.0)
import ozone_demand_design as z; z.main(None)
