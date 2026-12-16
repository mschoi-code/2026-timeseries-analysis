import sys, pandas as pd, numpy as np, statsmodels.api as sm, warnings; warnings.filterwarnings("ignore")
from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.structural import UnobservedComponents as UC
src,d,vixf=sys.argv[1:4]
v=pd.read_csv(src,skiprows=[1]); v.columns=["t","birth","marr"]
v.index=pd.to_datetime(v.t.str.extract(r"(\d{4}\.\d{2})")[0],format="%Y.%m"); marr=v.marr.astype(float)
m=pd.read_csv(f"{d}/mortgage.csv"); cols=[c for c in m.columns if "/" in c]
rate=pd.Series(m.iloc[0][cols].astype(float).values,index=pd.to_datetime([c.split(" ")[0] for c in cols],format="%Y/%m"))
e=pd.read_csv(f"{d}/emp.csv"); ec=[c for c in e.columns if c[:2]=="20"]
e=e[e.iloc[:,1].str.contains("25 - 29|30 - 34")].drop_duplicates(subset=[e.columns[1]])
emp=pd.Series(e[ec].astype(float).mean().values,index=pd.to_datetime(ec,format="%Y.%m"))
cpi=pd.read_csv(f"{d}/cpi.csv",parse_dates=["date"]).set_index("date").cpi
apt=pd.read_csv(f"{d}/apt.csv",parse_dates=["date"]).set_index("date").apt_price_index
vx=pd.read_csv(vixf,parse_dates=["DATE"]).set_index("DATE").CLOSE.resample("MS").mean()
X=pd.DataFrame({"rate":rate,"infl":np.log(cpi).diff(12)*100,"rhouse":np.log(apt/cpi)*100,"emp":emp,"vix":vx})
S=slice("2006-01","2026-07"); y=np.log(marr.loc[S]); idx=y.index; R=[]
R.append("VIX monthly mean: "+", ".join(f"{yy} {vx.loc[str(yy)].mean():.1f}" for yy in range(2018,2027)))
A=X.loc[S].dropna(); R.append("VIF levels incl. VIX: "+", ".join(f"{c} {vif(sm.add_constant(A).values,i+1):.2f}" for i,c in enumerate(A.columns)))
R.append("corr(vix, others): "+", ".join(f"{c} {A.vix.corr(A[c]):+.2f}" for c in A.columns if c!="vix"))
# YoY regression with VIX only and with all
yy_=np.log(marr).diff(12)*100
dX=pd.DataFrame({"infl":X.infl,"d_rate":X.rate.diff(12),"d_rhouse":X.rhouse.diff(12),"d_emp":X.emp.diff(12),"lvix":np.log(X.vix)*100})
for L in [0,6,12]:
    for nm,cs in [("VIX only",["lvix"]),("econ+VIX",list(dX.columns))]:
        D=pd.concat([yy_.rename("y"),dX[cs].shift(L)],axis=1).dropna(); tr=D.loc["2006":"2019"]
        f=sm.OLS(tr.y,sm.add_constant(tr[cs])).fit(cov_type="HAC",cov_kwds={"maxlags":12})
        P=D.loc["2024"]; pr=f.predict(sm.add_constant(P[cs],has_constant="add")).mean()
        R.append(f"[YoY OLS {nm}, lag {L}] lvix coef {f.params['lvix']:+.3f} (p={f.pvalues['lvix']:.3f}), R2 {f.rsquared:.3f}; 2024 actual {P.y.mean():+.1f}% vs predicted {pr:+.1f}%")
cov=pd.Series(((idx>='2020-03')&(idx<='2022-12')).astype(float),index=idx,name="covid")
step=pd.Series((idx>='2024-01').astype(float),index=idx,name="step2024")
for L in [0,6,12]:
    lv=np.log(vx).shift(L).reindex(idx).rename("lvix")
    ec_=X[["rate","infl","rhouse","emp"]].shift(L).reindex(idx).ffill().bfill()
    for nm,parts in [("step+VIX",[cov,step,lv]),("step+econ+VIX",[cov,step,lv,ec_])]:
        ex=pd.concat(parts,axis=1); r=SARIMAX(y,exog=ex,order=(0,1,1),seasonal_order=(0,1,1,12)).fit(disp=False,maxiter=500)
        R.append(f"[SARIMAX {nm}, lag {L}] lvix {r.params['lvix']:+.4f} (p={r.pvalues['lvix']:.3f}), step2024 {(np.exp(r.params['step2024'])-1)*100:+.1f}% (p={r.pvalues['step2024']:.4f})")
    r=UC(y,level="local linear trend",freq_seasonal=[{"period":12,"harmonics":6}],stochastic_freq_seasonal=[True],exog=pd.concat([cov,lv,ec_],axis=1)).fit(disp=False,maxiter=3000,method="lbfgs")
    fs=pd.Series(r.filtered_state[1],index=idx)*1200
    R.append(f"[Kalman econ+VIX, lag {L}] lvix {r.params['beta.lvix']:+.4f} (p={r.pvalues['beta.lvix']:.3f}); filtered slope 2023-12 {fs.loc['2023-12'].iloc[0]:+.1f}, 2024-12 {fs.loc['2024-12'].iloc[0]:+.1f}")
print("\n".join(R))
