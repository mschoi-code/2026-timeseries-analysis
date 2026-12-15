import sys, glob, pandas as pd, numpy as np, statsmodels.api as sm, warnings; warnings.filterwarnings("ignore")
from statsmodels.tsa.statespace.structural import UnobservedComponents as UC
src,d,fontdir,out=sys.argv[1:5]
v=pd.read_csv(src,skiprows=[1]); v.columns=["t","birth","marr"]
v.index=pd.to_datetime(v.t.str.extract(r"(\d{4}\.\d{2})")[0],format="%Y.%m"); v=v[["birth","marr"]].astype(float)
v.index.freq="MS"
m=pd.read_csv(f"{d}/mortgage.csv"); cols=[c for c in m.columns if "/" in c]
rate=pd.Series(m.iloc[0][cols].astype(float).values,index=pd.to_datetime([c.split(" ")[0] for c in cols],format="%Y/%m"))
e=pd.read_csv(f"{d}/emp.csv"); ec=[c for c in e.columns if c[:2]=="20"]
e=e[e.iloc[:,1].str.contains("25 - 29|30 - 34")].drop_duplicates(subset=[e.columns[1]])
emp=pd.Series(e[ec].astype(float).mean().values,index=pd.to_datetime(ec,format="%Y.%m"))
cpi=pd.read_csv(f"{d}/cpi.csv",parse_dates=["date"]).set_index("date").cpi
apt=pd.read_csv(f"{d}/apt.csv",parse_dates=["date"]).set_index("date").apt_price_index
X=pd.DataFrame({"rate":rate,"infl":np.log(cpi).diff(12)*100,"rhouse":np.log(apt/cpi)*100,"emp":emp}).shift(6)
R=[]
S=slice("2006-01","2026-07"); y=np.log(v.marr.loc[S])
cov=pd.Series(((y.index>='2020-03')&(y.index<='2022-12')).astype(float),index=y.index,name="covid")
res={}
for name,ex in [("no econ",cov.to_frame()),("with econ",pd.concat([cov,X.reindex(y.index).ffill().bfill()],axis=1))]:
    mod=UC(y,level="local linear trend",freq_seasonal=[{"period":12,"harmonics":6}],exog=ex,stochastic_freq_seasonal=[True])
    r=mod.fit(disp=False,maxiter=2000,method="lbfgs"); res[name]=r
    sm_=r.smoother_results; aux=pd.Series(sm_.smoothed_state_disturbance[0]/np.sqrt(np.maximum(sm_.smoothed_state_disturbance_cov[0,0],1e-12)),index=y.index)
    top=aux.abs().sort_values(ascending=False).head(6)
    R.append(f"[UC log marriages, local linear trend + stochastic seasonal, {name}] AIC {r.aic:.1f}")
    R.append("  exog: "+", ".join(f"{k} {r.params['beta.'+k]:+.4f} (p={r.pvalues['beta.'+k]:.3f})" for k in ex.columns))
    R.append("  largest level shocks (auxiliary residual t): "+", ".join(f"{t:%Y-%m} {aux[t]:+.2f}" for t in top.index))
    lvl=pd.Series(r.smoothed_state[0],index=y.index); slope=pd.Series(r.smoothed_state[1],index=y.index)*1200
    R.append("  smoothed slope (%/yr) Dec values: "+", ".join(f"{yr} {slope.loc[f'{yr}-12'].iloc[0]:+.1f}" for yr in [2015,2018,2019,2020,2021,2022,2023,2024,2025] )+f", 2026-07 {slope.iloc[-1]:+.1f}")
    fs=pd.Series(r.filtered_state[1],index=y.index)*1200; res[name+"_fslope"]=fs
    R.append("  filtered (one-sided) slope Dec: "+", ".join(f"{yr} {fs.loc[f'{yr}-12'].iloc[0]:+.1f}" for yr in [2019,2020,2021,2022,2023,2024,2025])+f", 2026-07 {fs.iloc[-1]:+.1f}")
    res[name+"_lvl"]=lvl; res[name+"_aux"]=aux; res[name+"_slope"]=slope
# time-varying elasticity: birth YoY = a + beta_t * marr YoY (lag 9-20 avg) + e ; beta_t random walk (Kalman)
lb=np.log(v.birth).diff(12)*100; lm=np.log(v.marr).diff(12)*100
mm=sum(lm.shift(L) for L in range(9,21))/12
D=pd.concat([lb.rename("b"),mm.rename("m")],axis=1).loc["2000":"2026-07"].dropna()
tv=sm.tsa.UnobservedComponents(D.b,level="fixed intercept",exog=D[["m"]],mle_regression=False)
# use state-space: time-varying coefficient via 'exog' with stochastic coef -> build manually
from statsmodels.tsa.statespace.mlemodel import MLEModel
class TVP(MLEModel):
    def __init__(s,endog,x):
        super().__init__(endog,k_states=2,initialization="diffuse")
        s["design"]=np.zeros((1,2,len(endog))); s["design",0,0,:]=1; s["design",0,1,:]=x
        s["transition"]=np.eye(2); s["selection"]=np.eye(2)
    @property
    def start_params(s): return [np.var(s.endog)/2,0.01,0.001]
    @property
    def param_names(s): return ["sigma2.obs","sigma2.intercept","sigma2.beta"]
    def transform_params(s,p): return p**2
    def untransform_params(s,p): return p**0.5
    def update(s,p,**k):
        p=super().update(p,**k); s["obs_cov",0,0]=p[0]; s["state_cov"]=np.diag(p[1:])
tvp=TVP(D.b.values,D.m.values).fit(disp=False,maxiter=2000)
beta=pd.Series(tvp.smoothed_state[1],index=D.index); bse=pd.Series(np.sqrt(tvp.smoothed_state_cov[1,1]),index=D.index)
R.append(f"\n[TVP Kalman: birth YoY = a_t + beta_t * marriage YoY(avg lag 9-20)] params {dict(zip(['obs','int','beta'],np.round(tvp.params,4)))}")
for a,b_ in [("2010","2019"),("2020-02","2022-12"),("2023","2026-07")]:
    R.append(f"  beta_t mean {a}~{b_}: {beta.loc[a:b_].mean():.3f}")
R.append("  beta_t Dec: "+", ".join(f"{yr} {beta.loc[f'{yr}-12'].iloc[0]:.2f}±{1.96*bse.loc[f'{yr}-12'].iloc[0]:.2f}" for yr in range(2010,2026)))
print("\n".join(R))
# figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
for f in glob.glob(fontdir+"/*.ttf"): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family":"Pretendard","font.size":10.5,"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold","axes.titlelocation":"left"})
B,K,G,SH="#1D5CFF","#333","#999","#EEF2FF"
fig,ax=plt.subplots(figsize=(6.2,3.8))
sl=res["with econ_slope"].loc["2012":]; fs=res["with econ_fslope"].loc["2012":]
ax.axvspan(pd.Timestamp("2020-02"),pd.Timestamp("2022-12"),color=SH,lw=0)
ax.plot(fs,color=G,lw=1.4,label="Filtered (only data up to that month)")
ax.plot(sl,color=B,lw=2.6,label="Smoothed (all data)")
ax.axhline(0,color=K,lw=.7); ax.axvline(pd.Timestamp("2024-01"),color=K,lw=.7,ls=":")
z=sl[sl>0].index[0]; ax.annotate(f"turns positive\n{z:%Y.%m}",xy=(z,0),xytext=(pd.Timestamp("2016-06"),2.5),fontsize=9.5,color=B,fontweight="bold",arrowprops=dict(arrowstyle="->",color=B))
ax.set_title("Kalman: hidden trend growth of marriages (%/yr)"); ax.set_ylabel("% per year"); ax.legend(frameon=False,fontsize=8.5,loc="upper left")
fig.tight_layout(); fig.savefig(out+"/fig5_kalman.png",dpi=220)
