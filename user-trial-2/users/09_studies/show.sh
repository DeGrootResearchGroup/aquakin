#!/bin/sh
# show.sh <study folder>: the main columns of its comparison.csv
python -c "
import csv,sys
c=['limit_1','limit_2','limit_3','limit_4','effluent.TN','effluent.NOx','effluent.TSS','sludge.SRT','sludge.MLSS','energy.aeration']
rows=list(csv.DictReader(open(sys.argv[1]+'/results/comparison.csv')))
c=[k for k in c if rows and k in rows[0]]
print(' '*12,*['%15s'%k for k in c],' compliant')
for r in rows: print('%-12s'%r['scenario'],*['%15.2f'%float(r[k] or 'nan') for k in c],' ',r.get('compliant'),r['outcome'])
" "$1"
