"""Project templates: example projects a new project can start from.

Each folder here is a project, laid out as a user's project is: its flowsheet
(``flowsheet.yaml``), any model files it reads (``models/``) and its studies
(``studies/<name>/study.yaml``). :func:`aquakin.study.new_project` copies one
into a folder of the user's, and :func:`aquakin.study.project_templates` lists
them from these folders, so a template is added by adding its folder.
"""
