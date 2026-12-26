#!/bin/bash
H=/tmp/claude-0/s/454775769116/scratchpad/h; . $H/env.sh; export TMPDIR=$H/work MPLBACKEND=Agg; mkdir -p $H/ex; 
for e in batch_bromate ozone_demand_design event_handling lagrangian_demo sensitivity_demo ifas_vs_cstr plant_parameter_override chemical_p_removal a2o_bio_p bsm1_target_srt pna_sidestream anammox_deammonification bsm2_steady_state scenario_monte_carlo bsm2_mass_balance bsm2_ghg_cost_report bsm2_reject_storage; do
 for v in old new; do [ $v = old ] && export PYTHONPATH=$H/pkg060 || export PYTHONPATH=/home/user/aquakin
  rm -rf $H/ex/$v; mkdir -p $H/ex/$v; cd $H/ex/$v; cp $H/old/examples/$e.py $H/old/examples/*.yaml .
  timeout 400 python $e.py > $H/ex/$e.$v.txt 2>&1; echo "rc $?" >> $H/ex/$e.$v.txt; done; done
