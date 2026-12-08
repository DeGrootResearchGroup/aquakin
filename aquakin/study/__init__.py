"""Studies: analyses of a flowsheet project saved in the project with their results.

A study (:mod:`aquakin.study.study`) is a folder under ``<project>/studies/``
holding what to run, the record of the last run and its results
(:mod:`aquakin.utils.result_files`, every value keyed by name). It is either
live (following the project's flowsheet, stale when that changes) or frozen on
a snapshot of its plant. A calibration, profile or Fisher study may study a
batch reactor in place of the flowsheet (:mod:`aquakin.study.reactor`).
``aquakin study run|check|freeze|unfreeze|copy`` is the command line.
"""

from aquakin.utils.result_files import (
    read_matrix,
    read_named_values,
    read_table,
    read_trajectory,
    write_matrix,
    write_named_values,
    write_table,
    write_trajectory,
)
from aquakin.study.form import (
    UNREADABLE,
    create_study,
    list_studies,
    plant_choices,
    read_study,
    simulation_study,
    study_form,
    study_results,
    update_study,
)
from aquakin.study.balance import study_mass_balance
from aquakin.study.charts import study_charts, study_comparison
from aquakin.study.manage import TRASH_DIR, delete_study, rename_study
from aquakin.study.preview import preview_table
from aquakin.study.project import project_settings, set_csv_style
from aquakin.study.query import read_results
from aquakin.study.running import cancel_study
from aquakin.study.size import estimate_results
from aquakin.study.templates import new_project, project_templates
from aquakin.study.study import (
    StudyError,
    StudyStatus,
    check_study,
    copy_study,
    freeze_study,
    load_study,
    run_study,
    unfreeze_study,
)

__all__ = [
    "TRASH_DIR",
    "UNREADABLE",
    "StudyError",
    "StudyStatus",
    "cancel_study",
    "check_study",
    "copy_study",
    "create_study",
    "delete_study",
    "estimate_results",
    "freeze_study",
    "list_studies",
    "load_study",
    "new_project",
    "plant_choices",
    "preview_table",
    "project_settings",
    "project_templates",
    "read_matrix",
    "read_named_values",
    "read_results",
    "read_study",
    "read_table",
    "read_trajectory",
    "rename_study",
    "run_study",
    "set_csv_style",
    "simulation_study",
    "study_charts",
    "study_comparison",
    "study_form",
    "study_mass_balance",
    "study_results",
    "unfreeze_study",
    "update_study",
    "write_matrix",
    "write_named_values",
    "write_table",
    "write_trajectory",
]
