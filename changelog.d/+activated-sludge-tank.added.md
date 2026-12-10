`ActivatedSludgeTank`: one activated-sludge tank divided into zones in series,
each with its volume and either aerated (at the tank's aeration, or its own
kLa or dissolved-oxygen setpoint) or anoxic, with an optional internal recycle
from the last zone to an earlier one. It is built as one CSTR per zone, so
every zone's results, parameters and DO control are those of a CSTR. The
flowsheet editor offers it as "Activated sludge tank", with the zones as a
table in its form, and a flowsheet file saves it as one `activated_sludge_tank`
unit.
