import openpyxl, numpy as np, aquakin
from aquakin.plant import *
m=aquakin.load_model('asm1')
wb=openpyxl.load_workbook('influent_april.xlsx',data_only=True)
r=np.array([[*x[1:]] for x in wb['Influent'].iter_rows(min_row=2,values_only=True)],float)
Q,COD,TKN=r[:,0],r[:,1],r[:,2]
def t(f,l):
    try: print(l,'->',f())
    except Exception as e: print(l,'->',type(e).__name__,e)
for u in ['MGD','Mgal/d','gal/d','ft3/d','m3/d']:
    t(lambda: m.influent({'SS':60.},Q=4.2,T=60.,units={'Q':u,'T':'degC'}).Q, u)
t(lambda: m.influent({'SS':60.},Q=4.2,T=60.,units={'T':'degF'}).T, 'degF')
t(lambda: m.influent({'SS':60.,'SALK':5.4},Q=4.2,units={'SALK':'mmol/L'}).C, 'SALK mmol/L')
import csv
with open('lab.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['Date','Flow (MGD)','COD (mg/L)','TKN (mg N/L)','T (C)','Alk'])
    for i,x in enumerate(r): w.writerow([i,x[0],x[1],x[2],x[8],x[6]])
fr=InfluentFractions(f_sccod=.23,f_scod=.23,f_su=.06/.23,f_xu=.14,f_oho=.03,f_xe=0.,f_snh=.7)
def rd(h,u,**k): return read_influent_csv('lab.csv',m,column_map={'t':'Date','Q':'Flow (MGD)','total_cod':'COD (mg/L)','tkn':'TKN (mg N/L)','T':'T (C)',**k},units=u,fractions=fr)
t(lambda: rd(0,{}).Q[:2],'no units')
t(lambda: rd(0,{'Q':'MGD','T':'degC'}).Q[:2],'MGD')
def go():
    s=rd(0,{'Q':'MGD','T':'degC'},alkalinity='Alk'); print(dict(zip(m.species,np.round(np.array(s.C[0]),3)))); print(derived_COD(s.C,m)[:3],derived_TKN(s.C,m)[:3],s.T[:2]);return ''
t(go,'full')
def step():
    s=InfluentSeries(t=np.array([0,1,1,2.]),Q=np.array([1,1,2,2.]),C=np.ones((4,13)),model=m); return s.at(.999).Q,s.at(1.).Q,s.at(1.001).Q
t(step,'dup')
print(TakacsClarifier('c',m,area=100.,height=4.,underflow_Q=1.).__dict__)
