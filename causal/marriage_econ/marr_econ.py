import sys, pandas as pd, numpy as np, statsmodels.api as sm, warnings; warnings.filterwarnings("ignore")
from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
from statsmodels.tsa.statespace.sarimax import SARIMAX
src, d = sys.argv[1], sys.argv[2]
v = pd.read_csv(src, skiprows=[1]); v.columns=["t","birth","marr"]
v.index=pd.to_datetime(v.t.str.extract(r"(\d{4}\.\d{2})")[0],format="%Y.%m"); marr=v.marr.astype(float)
m = pd.read_csv(f"{d}/mortgage.csv"); cols=[c for c in m.columns if "/" in c]
rate=pd.Series(m.iloc[0][cols].astype(float).values,index=pd.to_datetime([c.split(" ")[0] for c in cols],format="%Y/%m"))
e = pd.read_csv(f"{d}/emp.csv"); ec=[c for c in e.columns if c[:2]=="20"]
e=e[e.iloc[:,1].str.contains("25 - 29|30 - 34")].drop_duplicates(subset=[e.columns[1]])
emp=pd.Series(e[ec].astype(float).mean().values,index=pd.to_datetime(ec,format="%Y.%m"))
cpi=pd.read_csv(f"{d}/cpi.csv",parse_dates=["date"]).set_index("date").cpi
apt=pd.read_csv(f"{d}/apt.csv",parse_dates=["date"]).set_index("date").apt_price_index
X=pd.DataFrame({"rate":rate,"infl":np.log(cpi).diff(12)*100,"rhouse":np.log(apt/cpi)*100,"emp":emp}).loc["2005":]
R=[]
# 1 VIF
def vifs(D,name):
    D=D.dropna(); A=sm.add_constant(D).values
    R.append(f"VIF {name} ({D.index[0]:%Y-%m}~{D.index[-1]:%Y-%m}): "+", ".join(f"{c} {vif(A,i+1):.2f}" for i,c in enumerate(D.columns)))
vifs(X.loc["2006":"2026-07"],"levels")
dX=pd.DataFrame({"infl":X.infl,"d_rate":X.rate.diff(12),"d_rhouse":X.rhouse.diff(12),"d_emp":X.emp.diff(12)})
vifs(dX.loc["2006":"2026-07"],"YoY changes")
R.append("corr levels:\n"+X.loc["2006":"2026-07"].corr().round(2).to_string())
# 2 YoY regression
y=np.log(marr).diff(12)*100
for L in [6,0,12]:
    Z=dX.shift(L); D=pd.concat([y.rename("y"),Z],axis=1).dropna()
    tr=D.loc["2006":"2019"]; f=sm.OLS(tr.y,sm.add_constant(tr.drop(columns="y"))).fit(cov_type="HAC",cov_kwds={"maxlags":12})
    R.append(f"\n[YoY OLS, econ lag {L}m, fit 2006-2019] R2={f.rsquared:.3f}, n={len(tr)}\n"+pd.DataFrame({"coef":f.params,"se":f.bse,"p":f.pvalues}).round(3).to_string())
    P=D.loc["2023":"2026-07"]; pr=f.predict(sm.add_constant(P.drop(columns="y"),has_constant="add"))
    for yr in ["2023","2024","2025","2026"]:
        R.append(f"  {yr}: actual marriage YoY {P.y.loc[yr].mean():+.1f}%, econ-predicted {pr.loc[yr].mean():+.1f}%")
    ff=sm.OLS(D.y,sm.add_constant(pd.concat([D.drop(columns="y"),pd.Series(((D.index>='2020-03')&(D.index<='2022-12')).astype(float),index=D.index,name="covid")],axis=1))).fit(cov_type="HAC",cov_kwds={"maxlags":12})
    R.append(f"  full 2006-2026 + covid dummy: R2={ff.rsquared:.3f}; "+", ".join(f"{k} {ff.params[k]:+.3f} (p={ff.pvalues[k]:.3f})" for k in dX.columns))
# 3 SARIMAX step test
ly=np.log(marr).loc["2006":"2026-07"]
cov=pd.Series(((ly.index>='2020-03')&(ly.index<='2022-12')).astype(float),index=ly.index,name="covid")
step=pd.Series((ly.index>='2024-01').astype(float),index=ly.index,name="step2024")
lev=pd.DataFrame({"rate":X.rate,"infl":X.infl,"rhouse":X.rhouse,"emp":X.emp})
for L in [6,0,12]:
    for name,ex in [("step only",pd.concat([cov,step],axis=1)),("econ + step",pd.concat([cov,step,lev.shift(L).loc[ly.index]],axis=1))]:
        if name=="step only" and L!=6: continue
        if ex.isna().any().any(): print(name,L,ex.isna().sum().to_dict(), ex[ex.isna().any(axis=1)].index[:3]); ex=ex.ffill()
        r=SARIMAX(ly,exog=ex,order=(0,1,1),seasonal_order=(0,1,1,12)).fit(disp=False,maxiter=500)
        s=f"\n[SARIMAX log marriages (0,1,1)(0,1,1)12, {name}{'' if name=='step only' else f', econ lag {L}m'}] AIC {r.aic:.1f}\n"
        s+="  "+", ".join(f"{k} {r.params[k]:+.4f} (p={r.pvalues[k]:.3f})" for k in ex.columns)
        s+=f"\n  step2024 effect = {(np.exp(r.params['step2024'])-1)*100:+.1f}%"
        R.append(s)
print("\n".join(R))
# figure: actual vs econ-predicted marriage YoY (econ lag 6m, fit 2006-2019)
import glob, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
for f_ in glob.glob(sys.argv[3]+"/*.ttf"): fm.fontManager.addfont(f_)
plt.rcParams.update({"font.family":"Pretendard","font.size":10.5,"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold","axes.titlelocation":"left"})
Z=dX.shift(6); D=pd.concat([y.rename("y"),Z],axis=1).dropna(); tr=D.loc["2006":"2019"]
f=sm.OLS(tr.y,sm.add_constant(tr.drop(columns="y"))).fit()
pr=f.predict(sm.add_constant(D.drop(columns="y"),has_constant="add"))
a=D.y.rolling(3).mean().loc["2015":]; p=pr.rolling(3).mean().loc["2015":]
fig,ax=plt.subplots(figsize=(6.2,3.6))
ax.axvspan(pd.Timestamp("2020-02"),pd.Timestamp("2022-12"),color="#EEF2FF",lw=0)
ax.plot(a,color="#1D5CFF",lw=2.2,label="Actual marriages"); ax.plot(p,color="#888",lw=2,ls="--",label="Predicted by economy (rate, inflation, real house price, jobs)")
ax.axhline(0,color="#333",lw=.7); ax.axvline(pd.Timestamp("2024-01"),color="#333",lw=.7,ls=":")
ax.set_title("Marriage growth YoY (%), 3-month avg"); ax.legend(frameon=False,fontsize=8.5,loc="lower left")
ax.annotate("2024: actual +13.9%\neconomy says −3.7%",xy=(pd.Timestamp("2024-06"),13),xytext=(pd.Timestamp("2016-01"),14),fontsize=9,color="#1D5CFF",fontweight="bold",arrowprops=dict(arrowstyle="->",color="#1D5CFF"))
fig.tight_layout(); fig.savefig(sys.argv[4]+"/fig4_econ_marriage.png",dpi=220)
