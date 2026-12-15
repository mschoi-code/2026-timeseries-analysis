import sys, pandas as pd, numpy as np, statsmodels.api as sm, warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.api import VAR
import ruptures as rpt
df = pd.read_csv(sys.argv[1], skiprows=[1]); df.columns=["t","birth","marr"]
df["t"]=pd.to_datetime(df["t"].str.extract(r"(\d{4}\.\d{2})")[0], format="%Y.%m"); df=df.set_index("t").astype(float); df.index.freq="MS"
out=sys.argv[2]; R=[]
P={"pre":("2015-01","2020-01"),"covid":("2020-02","2022-12"),"post":("2023-01","2026-07")}
# ---- STL ----
fig,ax=plt.subplots(3,2,figsize=(12,8),sharex=True)
for j,c in enumerate(["marr","birth"]):
    y=np.log(df[c].loc["2010":]); st=STL(y,period=12,robust=True).fit()
    for i,(comp,nm) in enumerate([(st.trend,"trend (log)"),(st.seasonal,"seasonal (log)"),(st.resid,"remainder (log)")]):
        ax[i,j].plot(comp,lw=1,color="#2b6cb0"); ax[i,j].axvspan(pd.Timestamp("2020-02"),pd.Timestamp("2022-12"),color="#f6ad55",alpha=.2)
        ax[i,j].set_ylabel(nm,fontsize=8)
    ax[0,j].set_title({"marr":"Marriages","birth":"Births"}[c],fontsize=10)
    for k,(a,b) in P.items():
        tr=st.trend.loc[a:b]; yrs=(len(tr)-1)/12
        R.append(f"STL {c} {k}: trend {(np.exp(tr.iloc[-1]-tr.iloc[0])**(1/yrs)-1)*100:+.1f}%/yr, seasonal amplitude(max-min) {(st.seasonal.loc[a:b].max()-st.seasonal.loc[a:b].min())*100:.1f}%, remainder sd {st.resid.loc[a:b].std()*100:.2f}%")
fig.tight_layout(); fig.savefig(f"{out}/stl_periods.png",dpi=150)
# ---- Bai-Perron style: breaks in trend of log seasonal-adjusted series (2010-) ----
for c in ["marr","birth"]:
    y=np.log(df[c].loc["2010":]); sa=(y-STL(y,period=12,robust=True).fit().seasonal).values
    n=len(sa); X=np.column_stack([np.ones(n),np.arange(n)])
    algo=rpt.Dynp(model="linear",min_size=18,jump=1).fit(np.column_stack([sa,X]))
    res={}
    for k in [1,2,3,4]:
        bk=algo.predict(n_bkps=k); segs=[0]+bk; ssr=0
        for a,b in zip(segs[:-1],segs[1:]):
            m=sm.OLS(sa[a:b],X[a:b]).fit(); ssr+=m.ssr
        bic=n*np.log(ssr/n)+(3*k+2)*np.log(n); res[k]=(bic,bk)
        R.append(f"BP {c} k={k}: BIC={bic:.1f}, breaks="+", ".join(str(y.index[b].strftime('%Y-%m')) for b in bk[:-1]))
    kb=min(res,key=lambda k:res[k][0]); R.append(f"BP {c} best k by BIC={kb}: "+", ".join(y.index[b].strftime('%Y-%m') for b in res[kb][1][:-1]))
    # Chow tests at fixed dates
    for d in ["2020-02","2024-01"]:
        i=list(y.index).index(pd.Timestamp(d)); r0=sm.OLS(sa,X).fit().ssr; r1=sm.OLS(sa[:i],X[:i]).fit().ssr; r2=sm.OLS(sa[i:],X[i:]).fit().ssr
        F=((r0-r1-r2)/2)/((r1+r2)/(n-4)); from scipy import stats; R.append(f"Chow {c} at {d}: F={F:.1f}, p={stats.f.sf(F,2,n-4):.3g}")
# ---- rolling VAR IRF: peak lag and cumulative 24m response of births to marriage shock ----
d=pd.DataFrame({"marr":np.log(df.marr).diff(12),"birth":np.log(df.birth).diff(12)}).dropna()
rows=[]
for end in pd.date_range("2012-12","2026-07",freq="6MS"):
    w=d.loc[end-pd.DateOffset(months=119):end]
    if len(w)<100: continue
    r=VAR(w).fit(13); ir=r.irf(30).orth_irfs[:,1,0]
    rows.append((end,int(np.argmax(ir[1:]))+1,ir[1:25].sum(),r.test_causality("birth",["marr"]).pvalue))
rv=pd.DataFrame(rows,columns=["end","peak","cum24","granger_p"]).set_index("end")
for e,r in rv.iterrows(): R.append(f"rollVAR 10y window ending {e:%Y-%m}: peak lag {r.peak}m, cum24 {r.cum24:.3f}, granger p {r.granger_p:.3g}")
# period-specific VAR (pre 2010-2019 vs incl post 2015-2026)
for nm,(a,b) in {"2010-2019":("2010","2019"),"2016-2026":("2016","2026")}.items():
    w=d.loc[a:b]; r=VAR(w).fit(13); ir=r.irf(30); v=ir.orth_irfs[:,1,0]
    R.append(f"VAR {nm}: peak lag {int(np.argmax(v[1:]))+1}m (value {v[1:].max():.4f}), cum24 {v[1:25].sum():.3f}, granger p {r.test_causality('birth',['marr']).pvalue:.3g}")
fig,ax=plt.subplots(1,2,figsize=(11,3.6))
ax[0].plot(rv.index,rv.peak,"o-",color="#2b6cb0"); ax[0].set_title("Peak lag (months) of births response, 10y rolling VAR",fontsize=9)
ax[1].plot(rv.index,rv.cum24,"o-",color="#2b6cb0"); ax[1].axhline(0,color="k",lw=.6); ax[1].set_title("24-month cumulative births response to marriage shock",fontsize=9)
for a in ax: a.axvspan(pd.Timestamp("2020-02"),pd.Timestamp("2022-12"),color="#f6ad55",alpha=.2); a.set_xlabel("window end")
fig.tight_layout(); fig.savefig(f"{out}/rolling_var.png",dpi=150)
open(f"{out}/covid2_results.txt","w").write("\n".join(R)); print("\n".join(R))
