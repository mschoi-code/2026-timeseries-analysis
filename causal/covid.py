import sys, pandas as pd, numpy as np, statsmodels.api as sm, warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
df = pd.read_csv(sys.argv[1], skiprows=[1]); df.columns=["t","birth","marr"]
df["t"]=pd.to_datetime(df["t"].str.extract(r"(\d{4}\.\d{2})")[0], format="%Y.%m"); df=df.set_index("t").astype(float)
out=sys.argv[2]; R=[]
P={"pre":("2015-01","2020-01"),"covid":("2020-02","2022-12"),"post":("2023-01","2026-07")}
# 1) counterfactual from pre-covid trend+season (2015-2019), per series
fig,ax=plt.subplots(2,1,figsize=(10,7),sharex=True)
for i,c in enumerate(["marr","birth"]):
    s=df.loc["2015":,c]; y=np.log(s); tr=np.arange(len(s))
    M=pd.get_dummies(s.index.month,prefix="m",drop_first=True).astype(float); M.index=s.index
    X=sm.add_constant(pd.concat([pd.Series(tr,index=s.index,name="tr"),M],axis=1))
    pre=s.index<"2020-02"; m=sm.OLS(y[pre],X[pre]).fit()
    cf=np.exp(m.predict(X)); pr=m.get_prediction(X).summary_frame(alpha=.05)
    ax[i].plot(s.index,s,color="#555",lw=1,label="actual"); ax[i].plot(s.index[~pre],cf[~pre],"--",color="#c53030",label="pre-COVID trend (2015-19) extended")
    for k,(a,b) in P.items():
        g=(s.loc[a:b]-cf.loc[a:b]); R.append(f"{c} {k} {a}~{b}: actual/trend-1 = {(s.loc[a:b].sum()/cf.loc[a:b].sum()-1)*100:+.1f}%, cumulative gap {g.sum():+,.0f}")
    R.append(f"{c} pre trend: {m.params.tr*1200:.1f}%/yr")
    ax[i].axvspan(pd.Timestamp("2020-02"),pd.Timestamp("2022-12"),color="#f6ad55",alpha=.2,label="COVID period")
    ax[i].set_title({"marr":"Marriages","birth":"Births"}[c],fontsize=10); ax[i].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{out}/covid_trend_gap.png",dpi=160)
# 2) annual yoy
a=df.resample("YE").sum().loc["2015":"2025"]; a.index=a.index.year
R.append("annual (k): "+"; ".join(f"{y}: B {r.birth/1000:.1f} ({(r.birth/a.birth.get(y-1,np.nan)-1)*100:+.1f}%), M {r.marr/1000:.1f} ({(r.marr/a.marr.get(y-1,np.nan)-1)*100:+.1f}%)" for y,r in a.iterrows()))
# 3) marriage->birth elasticity by period: yoy log growth of births on lagged marriage growth (lags 9..20 avg)
lb,lm=np.log(df.birth).diff(12),np.log(df.marr).diff(12)
mm=sum(lm.shift(L) for L in range(9,21))/12
for k,(a,b) in {"pre 2010-2019":("2010-01","2019-12"),"covid 2020-2022":("2020-01","2022-12"),"post 2023-2026":("2023-01","2026-07")}.items():
    d=pd.concat([lb,mm],axis=1).loc[a:b].dropna(); d.columns=["b","m"]
    r=sm.OLS(d.b,sm.add_constant(d.m)).fit(cov_type="HAC",cov_kwds={"maxlags":6})
    best=max(range(0,25),key=lambda L: pd.concat([lb,lm.shift(L)],axis=1).loc[a:b].corr().iloc[0,1])
    R.append(f"elasticity {k}: beta={r.params.m:.3f} (se {r.bse.m:.3f}, p={r.pvalues.m:.3g}), R2={r.rsquared:.2f}, n={len(d)}; best single lag corr={best}m")
# 4) rolling correlation births yoy vs marriage yoy lag 12
rc=lb.rolling(36).corr(lm.shift(12)).loc["2008":]
fig,ax=plt.subplots(figsize=(10,3.5)); ax.plot(rc,color="#2b6cb0"); ax.axhline(0,color="k",lw=.6)
ax.axvspan(pd.Timestamp("2020-02"),pd.Timestamp("2022-12"),color="#f6ad55",alpha=.2)
ax.set_title("36-month rolling corr: births YoY vs marriages YoY (12 months earlier)",fontsize=10); fig.tight_layout(); fig.savefig(f"{out}/covid_rolling_corr.png",dpi=160)
R.append("rolling corr (Dec): "+", ".join(f"{t.year}: {v:.2f}" for t,v in rc[rc.index.month==12].items()))
# 5) seasonality share of marriages by period
for k,(a,b) in P.items():
    s=df.loc[a:b,"marr"]; sh=s.groupby(s.index.month).mean(); sh=sh/sh.sum()*100
    R.append(f"marr seasonal share {k}: max {sh.idxmax()}월 {sh.max():.1f}%, min {sh.idxmin()}월 {sh.min():.1f}%, spread {sh.max()-sh.min():.1f}")
open(f"{out}/covid_results.txt","w").write("\n".join(R)); print("\n".join(R))
