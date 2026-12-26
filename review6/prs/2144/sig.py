import aquakin,inspect
from aquakin import *
from aquakin.plant import Plant
for n in "SolverSettings DifferentiationConfig IntegratorConfig BatchReactor PlugFlowReactor DispersedFlowReactor TanksInSeriesReactor BiofilmReactor".split():
    o=getattr(aquakin,n,None); print(n,inspect.signature(o) if o else None)
print([x for x in dir(aquakin) if 'eactor' in x or 'Event' in x])
print("batch.solve",inspect.signature(BatchReactor.solve)); print("plant.solve",inspect.signature(Plant.solve)); print(inspect.signature(Plant.dynamic_sensitivity)); print(inspect.signature(Plant.run_to_steady_state)); print(inspect.signature(aquakin.fisher_information))
