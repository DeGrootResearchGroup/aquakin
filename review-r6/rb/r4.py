import numpy as np
from aquakin.mcp.charts import chart
from aquakin.study import read_results, study_charts
d="work/long/studies/m"
a=read_results(d,"streams",columns=["effluent.SNH"],t=(.01,30.995)); v=np.array(a["columns"]["effluent.SNH"]); print(v.size,v.max(),v[-1],(v>45).sum())
print(chart(d,["effluent"],["SNH"],t=[.01,30.995],limit=45.).summary)
