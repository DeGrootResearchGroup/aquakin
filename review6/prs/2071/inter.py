"""k1 alone moves A; a fast exchange of P, Q, S runs beside it. RIGHT: nu = n-1 whichever of its rates are fitted too."""
from cases import *
m=aquakin.load_model_from_file('inter.yaml'); r=aquakin.BatchReactor(m,m.default_conditions()); sys.argv=['x']; y=(A(T[:5])+W[:5])[:,None]
from aquakin.integrate.calibration import laplace as L
for f in(['k1','kf'],['k1','kf','kb','kq']):
    run('A observed, beside a stiff exchange '+str(len(f)),r,y,T[:5],f,rise(5,4),observed_species=['A'])
