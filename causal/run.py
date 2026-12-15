import sys, pandas as pd, numpy as np, statsmodels.api as sm
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import grangercausalitytests, adfuller
src, out = sys.argv[1], sys.argv[2]
df = pd.read_csv(src, skiprows=[1])
df.columns=["t","birth","marr"]
df["t"]=pd.to_datetime(df["t"].str.extract(r"(\d{4}\.\d{2})")[0], format="%Y.%m")
df=df.set_index("t").astype(float)
lb, lm = np.log(df.birth), np.log(df.marr)
R=[]
# ---------- Granger / VAR on 12-month log growth ----------
d = pd.DataFrame({"marr":lm.diff(12),"birth":lb.diff(12)}).loc["2000":].dropna()
for c in d: R.append(f"ADF p ({c} yoy log growth): {adfuller(d[c])[1]:.4f}")
sel = VAR(d).select_order(24); p = max(1, sel.aic); R.append(f"VAR lag by AIC: {sel.aic}, BIC: {sel.bic}")
res = VAR(d).fit(p)
g1 = res.test_causality("birth",["marr"],kind="f"); g2 = res.test_causality("marr",["birth"],kind="f")
R.append(f"Granger marr->birth (VAR p={p}): F={g1.test_statistic:.3f}, p={g1.pvalue:.4g}")
R.append(f"Granger birth->marr (VAR p={p}): F={g2.test_statistic:.3f}, p={g2.pvalue:.4g}")
for L in [3,6,12,18,24]:
    r = grangercausalitytests(d[["birth","marr"]], [L])[L][0]["ssr_ftest"]
    R.append(f"  pairwise marr->birth lag {L}: F={r[0]:.3f}, p={r[1]:.4g}")
# ---------- IRF ----------
irf = res.irf(36)
fig, ax = plt.subplots(1,2, figsize=(11,4))
for i,(imp,resp,ttl) in enumerate([("marr","birth","Shock: marriage  ->  Response: births"),("birth","marr","Shock: births  ->  Response: marriage")]):
    ii, rr = list(d.columns).index(imp), list(d.columns).index(resp)
    v = irf.orth_irfs[:,rr,ii]; se = irf.stderr(orth=True)[:,rr,ii]
    ax[i].plot(v,color="#2b6cb0"); ax[i].fill_between(range(len(v)),v-1.96*se,v+1.96*se,alpha=.2,color="#2b6cb0")
    ax[i].axhline(0,color="k",lw=.6); ax[i].set_title(ttl,fontsize=10); ax[i].set_xlabel("months after shock")
    pk = int(np.argmax(np.abs(v[1:])))+1; R.append(f"IRF {imp}->{resp}: peak at month {pk}, value {v[pk]:.4f} (se {se[pk]:.4f})")
fig.suptitle(f"Orthogonalized IRF, VAR({p}) on YoY log growth, 2000-2026 (order: marriage, births)",fontsize=10)
fig.tight_layout(); fig.savefig(f"{out}/irf.png",dpi=160)
# ---------- ITS ----------
T0 = pd.Timestamp(sys.argv[3] if len(sys.argv)>3 else "2024-01")
s = df.loc["2015":].copy(); s["y"]=np.log(s.birth)
s["trend"]=np.arange(len(s)); s["post"]=(s.index>=T0).astype(int)
s["tpost"]=np.where(s.post==1,(s.index.year-T0.year)*12+s.index.month-T0.month,0)
M=pd.get_dummies(s.index.month,prefix="m",drop_first=True).astype(float); M.index=s.index
def its(extra=None, label=""):
    X=pd.concat([s[["trend","post","tpost"]],M]+([extra] if extra is not None else []),axis=1); X=sm.add_constant(X)
    m=sm.OLS(s.y,X).fit(cov_type="HAC",cov_kwds={"maxlags":12})
    R.append(f"ITS{label}: level change={m.params.post:.4f} (p={m.pvalues.post:.4g}, ~{(np.exp(m.params.post)-1)*100:.1f}%), slope change/month={m.params.tpost:.5f} (p={m.pvalues.tpost:.4g}), pre-trend/month={m.params.trend:.5f}")
    return m,X
m,X = its(label=" [trend+month]")
lm12 = np.log(df.marr).shift(12).loc[s.index].rename("lmarr_l12")
its(lm12, " [+ log marriage lag12]")
cf = X.copy(); cf["post"]=0; cf["tpost"]=0
fig,ax=plt.subplots(figsize=(10,4))
ax.plot(s.index,s.birth,color="#555",lw=1,label="actual")
ax.plot(s.index,np.exp(m.predict(X)),color="#2b6cb0",label="ITS fit")
ax.plot(s.index[s.post==1],np.exp(m.predict(cf))[s.post==1],"--",color="#c53030",label="counterfactual (no break)")
ax.axvline(T0,color="k",lw=.7); ax.legend(); ax.set_title(f"Interrupted time series: monthly births, break at {T0:%Y-%m}",fontsize=10)
fig.tight_layout(); fig.savefig(f"{out}/its.png",dpi=160)
gap = (s.birth - np.exp(m.predict(cf)))[s.post==1]
R.append(f"ITS cumulative births above counterfactual since {T0:%Y-%m}: {gap.sum():,.0f} ({gap.sum()/np.exp(m.predict(cf))[s.post==1].sum()*100:.1f}%)")
# ---------- Event study (quarter bins of event time) ----------
k=((s.index.year-T0.year)*12+s.index.month-T0.month)//3
bins=[b for b in sorted(set(k)) if b>=-8 and b!=-1]
E=pd.DataFrame({f"q{b}":(k==b).astype(float) for b in bins},index=s.index)
Xe=sm.add_constant(pd.concat([s[["trend"]],M,E],axis=1)); me=sm.OLS(s.y,Xe).fit(cov_type="HAC",cov_kwds={"maxlags":12})
co=np.array([me.params[f"q{b}"] for b in bins]); se=np.array([me.bse[f"q{b}"] for b in bins])
fig,ax=plt.subplots(figsize=(10,4))
xs=bins+[-1]; ys=list(co)+[0]; es=list(se)+[0]; o=np.argsort(xs)
ax.errorbar(np.array(xs)[o],np.array(ys)[o],yerr=1.96*np.array(es)[o],fmt="o",color="#2b6cb0",capsize=3)
ax.axhline(0,color="k",lw=.6); ax.axvline(-.5,color="#c53030",ls="--",lw=.8)
ax.set_xlabel(f"quarters relative to {T0:%Y-%m} (ref = -1)"); ax.set_ylabel("log births vs trend+season")
ax.set_title("Event study: quarterly effects on log births",fontsize=10); fig.tight_layout(); fig.savefig(f"{out}/event_study.png",dpi=160)
for b,c,e in zip(bins,co,se): R.append(f"  event q{b:+d}: {c:+.4f} (se {e:.4f}, p={me.pvalues[f'q{b}']:.3g})")
open(f"{out}/results.txt","w").write("\n".join(R)); print("\n".join(R))
