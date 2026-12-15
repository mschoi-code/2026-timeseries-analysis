import sys, pandas as pd, numpy as np, statsmodels.api as sm, warnings; warnings.filterwarnings("ignore")
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller
df = pd.read_csv(sys.argv[1], skiprows=[1]); df.columns=["t","birth","marr"]
df["t"]=pd.to_datetime(df["t"].str.extract(r"(\d{4}\.\d{2})")[0], format="%Y.%m"); df=df.set_index("t").astype(float)
lb,lm=np.log(df.birth),np.log(df.marr)
d=pd.DataFrame({"marr":lm.diff(12).diff(),"birth":lb.diff(12).diff()}).loc["2000":].dropna()
print("ADF dd:",[round(adfuller(d[c])[1],4) for c in d])
for p in [3,12,24]:
    r=VAR(d).fit(p); print(f"VAR({p}) d1d12: marr->birth p={r.test_causality('birth',['marr']).pvalue:.3g}, birth->marr p={r.test_causality('marr',['birth']).pvalue:.3g}")
# pre-2020 only (to check not driven by covid/rebound)
d2=pd.DataFrame({"marr":lm.diff(12),"birth":lb.diff(12)}).loc["2000":"2019"].dropna()
r=VAR(d2).fit(12); print(f"VAR(12) yoy 2000-2019: marr->birth p={r.test_causality('birth',['marr']).pvalue:.3g}, birth->marr p={r.test_causality('marr',['birth']).pvalue:.3g}")
# ITS sensitivity: pre-period start
T0=pd.Timestamp("2024-01")
for start in ["2015","2018","2020"]:
    s=df.loc[start:].copy(); y=np.log(s.birth); X=pd.DataFrame({"trend":np.arange(len(s)),"post":(s.index>=T0).astype(int)},index=s.index)
    X["tpost"]=np.where(X.post==1,(s.index.year-2024)*12+s.index.month-1,0)
    M=pd.get_dummies(s.index.month,prefix="m",drop_first=True).astype(float); M.index=s.index
    m=sm.OLS(y,sm.add_constant(pd.concat([X,M],axis=1))).fit(cov_type="HAC",cov_kwds={"maxlags":12})
    print(f"ITS start {start}: pre-trend {m.params.trend*12*100:.1f}%/yr, level {m.params.post*100:.1f}% (p={m.pvalues.post:.3g}), slope chg {m.params.tpost*12*100:.1f}%/yr (p={m.pvalues.tpost:.3g})")
# placebo break dates
s=df.loc["2015":"2023"].copy(); y=np.log(s.birth)
for pb in ["2019-01","2021-01","2022-01"]:
    T=pd.Timestamp(pb); X=pd.DataFrame({"trend":np.arange(len(s)),"post":(s.index>=T).astype(int)},index=s.index)
    X["tpost"]=np.where(X.post==1,(s.index.year-T.year)*12+s.index.month-T.month,0)
    M=pd.get_dummies(s.index.month,prefix="m",drop_first=True).astype(float); M.index=s.index
    m=sm.OLS(y,sm.add_constant(pd.concat([X,M],axis=1))).fit(cov_type="HAC",cov_kwds={"maxlags":12})
    print(f"placebo {pb}: level {m.params.post*100:.1f}% (p={m.pvalues.post:.3g}), slope chg {m.params.tpost*12*100:.1f}%/yr (p={m.pvalues.tpost:.3g})")
print("annual births:", (df.birth.resample("YE").sum()/1000).loc["2019":].round(1).to_dict())
