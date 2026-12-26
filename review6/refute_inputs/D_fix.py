"""D with "constants" added to the settings the table replaces (the suggested fix, applied in memory). RIGHT: Q 10 -> 20."""
import aquakin.study.influents as I; I._FEED=(*I._FEED,'constants')
exec(open('../inputs/study_table_over_constants.py').read())
