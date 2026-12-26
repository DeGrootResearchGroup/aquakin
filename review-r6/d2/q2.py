import aquakin,json
from aquakin.plant.catalog import check_unit
print(check_unit('uv','uv',dict(model='asm1',volume=1.,intensity=10.,d10=10.,uvt=55.)))
# limit on spec with hour clock through the study form text
from aquakin.study import study_form
print(study_form()['fields']['limits']['help'])
