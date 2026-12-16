import sys, glob, datetime as dt, pandas as pd, numpy as np, warnings; warnings.filterwarnings("ignore")
from statsmodels.tsa.statespace.structural import UnobservedComponents as UC
from statsmodels.tsa.statespace.sarimax import SARIMAX
from korean_lunar_calendar import KoreanLunarCalendar as KLC
src,d,popf,fontdir,out=sys.argv[1:6]
v=pd.read_csv(src,skiprows=[1]); v.columns=["t","birth","marr"]
v.index=pd.to_datetime(v.t.str.extract(r"(\d{4}\.\d{2})")[0],format="%Y.%m"); marr=v.marr.astype(float)
S=slice("2006-01","2026-07"); y=np.log(marr.loc[S]); idx=y.index
# econ (lag 6)
m=pd.read_csv(f"{d}/mortgage.csv"); cols=[c for c in m.columns if "/" in c]
rate=pd.Series(m.iloc[0][cols].astype(float).values,index=pd.to_datetime([c.split(" ")[0] for c in cols],format="%Y/%m"))
e=pd.read_csv(f"{d}/emp.csv"); ec=[c for c in e.columns if c[:2]=="20"]
e=e[e.iloc[:,1].str.contains("25 - 29|30 - 34")].drop_duplicates(subset=[e.columns[1]])
emp=pd.Series(e[ec].astype(float).mean().values,index=pd.to_datetime(ec,format="%Y.%m"))
cpi=pd.read_csv(f"{d}/cpi.csv",parse_dates=["date"]).set_index("date").cpi
apt=pd.read_csv(f"{d}/apt.csv",parse_dates=["date"]).set_index("date").apt_price_index
econ=pd.DataFrame({"rate":rate,"infl":np.log(cpi).diff(12)*100,"rhouse":np.log(apt/cpi)*100,"emp":emp}).shift(6).reindex(idx).ffill().bfill()
# 1 leap month share of days
c=KLC(); cnt={}; day=dt.date(2005,1,1)
while day<=dt.date(2026,12,31):
    c.setSolarDate(day.year,day.month,day.day)
    if c.isIntercalation: k=pd.Timestamp(day.year,day.month,1); cnt[k]=cnt.get(k,0)+1
    day+=dt.timedelta(1)
leap=pd.Series(0.0,index=idx,name="leap")
for k,n in cnt.items():
    if k in leap.index: leap[k]=n/k.days_in_month
# 2 women 25-34 (annual mid-year, log-linear monthly interpolation)
p=pd.read_csv(popf,header=None,skiprows=3); yrs=pd.read_csv(popf,header=None,skiprows=2,nrows=1).iloc[0,1:].astype(int).values
w=p[p[0].isin(["25 - 29세","30 - 34세"])].iloc[:,1:].astype(float).sum().values
ann=pd.Series(np.log(w),index=[pd.Timestamp(yy,7,1) for yy in yrs])
pop=ann.reindex(ann.index.union(idx)).interpolate("time").reindex(idx).rename("lpop")
# 3 policy steps
pol=pd.DataFrame({k:(idx>=pd.Timestamp(t)).astype(float) for k,t in [("P1_2023_01","2023-01"),("P2_2024_01","2024-01"),("P3_2024_07","2024-07"),("P4_2025_01","2025-01")]},index=idx)
cov=pd.Series(((idx>='2020-03')&(idx<='2022-12')).astype(float),index=idx,name="covid")
specs={"M0 econ":[cov,econ],"M1 +leap":[cov,econ,leap],"M2 +leap+pop":[cov,econ,leap,pop],"M3 +leap+pop+policy":[cov,econ,leap,pop,pol]}
R=[]; res={}
R.append("leap months (share of days): "+", ".join(f"{k:%Y-%m} {leap[k]:.2f}" for k in leap[leap>0].index))
for name,parts in specs.items():
    ex=pd.concat(parts,axis=1)
    r=UC(y,level="local linear trend",freq_seasonal=[{"period":12,"harmonics":6}],stochastic_freq_seasonal=[True],exog=ex).fit(disp=False,maxiter=3000,method="lbfgs")
    fs=pd.Series(r.filtered_state[1],index=idx)*1200; ss=pd.Series(r.smoothed_state[1],index=idx)*1200
    sm_=r.smoother_results; aux=pd.Series(sm_.smoothed_state_disturbance[0]/np.sqrt(np.maximum(sm_.smoothed_state_disturbance_cov[0,0],1e-12)),index=idx)
    keep=[k for k in ex.columns if k not in econ.columns]
    R.append(f"\n[UC {name}] AIC {r.aic:.1f}, loglik {r.llf:.1f}")
    R.append("  "+", ".join(f"{k} {r.params['beta.'+k]:+.4f} (p={r.pvalues['beta.'+k]:.3f})" for k in keep))
    R.append("  econ p: "+", ".join(f"{k} {r.pvalues['beta.'+k]:.2f}" for k in econ.columns))
    R.append("  filtered slope %/yr: "+", ".join(f"{t} {fs.loc[t].iloc[0]:+.1f}" for t in ["2022-12","2023-06","2023-12","2024-06","2024-12","2025-12"])+f", 2026-07 {fs.iloc[-1]:+.1f}")
    R.append("  smoothed slope %/yr: "+", ".join(f"{t} {ss.loc[t].iloc[0]:+.1f}" for t in ["2021-12","2022-12","2023-12","2024-12","2025-12"]))
    R.append("  top level shocks: "+", ".join(f"{t:%Y-%m} {aux[t]:+.2f}" for t in aux.abs().sort_values(ascending=False).head(5).index))
    res[name]=fs; fs.to_csv(out+"/_fs_"+name.split()[0]+".csv")
# SARIMAX step test with leap & pop
step=pd.Series((idx>='2024-01').astype(float),index=idx,name="step2024")
for name,parts in [("step",[cov,step]),("step+leap",[cov,step,leap]),("step+leap+pop",[cov,step,leap,pop]),("step+leap+pop+econ",[cov,step,leap,pop,econ])]:
    ex=pd.concat(parts,axis=1); r=SARIMAX(y,exog=ex,order=(0,1,1),seasonal_order=(0,1,1,12)).fit(disp=False,maxiter=500)
    R.append(f"\n[SARIMAX {name}] AIC {r.aic:.1f}: step2024 {(np.exp(r.params['step2024'])-1)*100:+.1f}% (p={r.pvalues['step2024']:.4f})"+(f", leap {r.params['leap']:+.3f} (p={r.pvalues['leap']:.4f})" if 'leap' in ex else "")+(f", lpop {r.params['lpop']:+.2f} (p={r.pvalues['lpop']:.3f})" if 'lpop' in ex else ""))
# annual: 2023 leap months loss
print("\n".join(R))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
for f in glob.glob(fontdir+"/*.ttf"): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family":"Pretendard","font.size":10.5,"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold","axes.titlelocation":"left"})
fig,ax=plt.subplots(figsize=(6.2,3.8)); cols={"M0 econ":"#BDBDBD","M1 +leap":"#7FA0FF","M2 +leap+pop":"#4A7BFF","M3 +leap+pop+policy":"#1D5CFF"}
for k,s in res.items(): ax.plot(s.loc["2018":],color=cols[k],lw=2.4 if k.startswith("M3") else 1.6,label=k.split(" ",1)[1].replace("econ","economy only"))
ax.axhline(0,color="#333",lw=.7); ax.axvline(pd.Timestamp("2024-01"),color="#333",lw=.7,ls=":")
ax.axvspan(pd.Timestamp("2020-02"),pd.Timestamp("2022-12"),color="#EEF2FF",lw=0)
ax.set_title("Kalman filtered trend growth of marriages (%/yr)"); ax.legend(frameon=False,fontsize=8.5,loc="upper left")
fig.tight_layout(); fig.savefig(out+"/fig6_kalman_extra.png",dpi=220)
