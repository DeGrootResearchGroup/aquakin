from lib import DECAY
LIM=DECAY.replace("conditions:\n","positivity_limiter: {threshold: 1.0e-3}\nconditions:\n",1).replace("units: g/m3, default_concentration: 0}\n  - {name: B","units: g/m3, default_concentration: 1.0e-4}\n  - {name: B")
