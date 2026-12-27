S=/tmp/claude-0/s/258095737608/scratchpad; cd $S/r6/prs/zz
for t in zzbase zz; do bash rn.sh $t ways.py > ways_$t.txt 2>&1; done
cd $S/pr/zz; export JAX_COMPILATION_CACHE_DIR=$S/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$S/pr/zz
timeout 700 python -m pytest -p no:cacheprovider -q -m "not slow" docs/influents.md docs/plant_control.md docs/custom_flowsheets.md docs/plant_files.md > $S/r6/prs/zz/docs.txt 2>&1
timeout 500 python -m pytest -p no:cacheprovider -q -m "not slow" tests/ui/test_worker.py > $S/r6/prs/zz/worker.txt 2>&1
cd $S/r6/prs/zz
for n in pna_sidestream chemical_p_removal ifas_vs_cstr plant_parameter_override event_handling ozone_demand_design sensitivity_demo plot_solution bsm2_steady_state bsm2_wastage_schedule; do MPLBACKEND=Agg LIM=150 bash rn.sh zz $S/pr/zz/examples/$n.py > ex_$n.txt 2>&1; echo "$n exit $? $(grep -E '^[A-Za-z.]*Error' ex_$n.txt | tail -1 | cut -c1-200)"; done > exs2.txt; echo done > q.done
