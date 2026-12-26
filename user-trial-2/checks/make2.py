import numpy as np, csv, pandas as pd
from openpyxl import Workbook
rng=np.random.default_rng(11)
# 07 daily spreadsheet, 35 d, US units
wb=Workbook(); ws=wb.active; ws.title='Influent'
ws.append(['Date','Flow (MGD)','COD (mg/L)','TKN (mg N/L)','TP (mg P/L)','Nitrate (mg N/L)','pH','Alkalinity (mmol/L)','ISS (mg/L)','Temp (C)'])
rows=[]
for d in range(35):
    rain=1.35 if d in (12,13) else 1.0
    q=4.2*rain*(1+.05*np.sin(2*np.pi*d/7))+rng.normal(0,.1)
    r=[pd.Timestamp('2026-04-01')+pd.Timedelta(days=d),round(q,2),round(460/rain+rng.normal(0,20)),round(42/rain+rng.normal(0,1.5),1),round(7/rain,1),0,7.3,5.4,45,round(16+rng.normal(0,.4),1)]
    rows.append(r); ws.append([r[0].to_pydatetime()]+r[1:])
w2=wb.create_sheet('Fractions')
for a in [('Fraction','Value','Meaning'),('Fbs',0.17,'readily biodegradable (incl. VFA), g COD/g total COD'),('Fus',0.06,'unbiodegradable soluble, g COD/g total COD'),('Fup',0.14,'unbiodegradable particulate, g COD/g total COD'),('Fzbh',0.03,'ordinary heterotrophs, g COD/g total COD'),('Fna',0.70,'ammonia, g NH3-N/g TKN'),('Fnox',0.45,'particulate organic N, g N/g organic N (rest soluble biodegradable)')]: w2.append(a)
wb.save('/opt/trial/users/07_simulator/influent_april.xlsx')
q=np.array([r[1] for r in rows]);print('MGD mean',q.mean(),q.mean()*3785.41)
# 12 hourly
with open('/opt/trial/users/12_hourly/scada_hourly.csv','w') as fh:
    w=csv.writer(fh); w.writerow(['Timestamp','Influent Flow (gpm)','Influent NH3-N (mg/L)','Influent cBOD5 (mg/L)','Influent TSS (mg/L)','Wastewater Temp (F)'])
    for h in range(24*10):
        ts=pd.Timestamp('2026-10-28 00:00')+pd.Timedelta(hours=h)
        if ts==pd.Timestamp('2026-10-30 05:00') or ts==pd.Timestamp('2026-10-30 06:00'): continue
        c=1+.35*np.sin(2*np.pi*(h-9)/24)+.12*np.sin(4*np.pi*(h-5)/24)
        n=1+.30*np.sin(2*np.pi*(h-7)/24)
        w.writerow([ts.strftime('%m/%d/%Y %H:%M'),round(1950*c+rng.normal(0,40)),round(27*n+rng.normal(0,.8),1),round(190*n+rng.normal(0,8)),round(205*n+rng.normal(0,10)),round(61.5+.8*np.sin(2*np.pi*(h-12)/24),1)])
# 10 iron oxidation jar tests: Fe(II)+O2, rate = k [Fe][O2][OH]^2 , k=2.3e14 M-3 s-1?  truth at 20C
Kw=10**-14.17
k=2.0e14 # M^-3 s^-1
for ph,do,f in ((6.7,9.0,'jar_pH6.7.csv'),(7.1,9.0,'jar_pH7.1.csv')):
    kobs=k*(do/32e3)*(10**ph*Kw)**2*60 # 1/min  (activity=conc)
    t=np.array([0,5,10,20,30,45,60,90,120]) if ph<7 else np.array([0,2,4,6,10,15,20,30])
    y=4.0*np.exp(-kobs*t); y=np.maximum(y*(1+rng.normal(0,.03,t.size)),0.01)
    print(ph,'kobs/min',kobs,'t1/2',np.log(2)/kobs)
    pd.DataFrame({'time_min':t,'FeII_mg_per_L':y.round(2)}).to_csv('/opt/trial/users/10_newmodel/'+f,index=False)
