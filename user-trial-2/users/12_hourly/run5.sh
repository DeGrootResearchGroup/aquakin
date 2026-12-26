source /opt/trial/activate
cd /opt/trial/users/12_hourly
python s5.py const,do,abac mu both > sens1.txt 2>&1
python s5.py const,do,abac ideal > sens2.txt 2>&1
python s5.py do bA cod24 nohold reps3 > sens3.txt 2>&1
