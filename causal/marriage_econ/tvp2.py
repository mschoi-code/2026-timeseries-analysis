import sys,pandas as pd,numpy as np,statsmodels.api as sm,warnings;warnings.filterwarnings("ignore")
from statsmodels.tsa.statespace.mlemodel import MLEModel
v=pd.read_csv(sys.argv[1],skiprows=[1]);v.columns=["t","birth","marr"]
v.index=pd.to_datetime(v.t.str.extract(r"(\d{4}\.\d{2})")[0],format="%Y.%m");v=v[["birth","marr"]].astype(float)
lb=np.log(v.birth).diff(12)*100;lm=np.log(v.marr).diff(12)*100;mm=sum(lm.shift(L) for L in range(9,21))/12
D=pd.concat([lb.rename("b"),mm.rename("m")],axis=1).loc["2000":"2026-07"].dropna()
class TVP(MLEModel):
    def __init__(s,y,x):
        super().__init__(y,k_states=2,k_posdef=1,initialization="diffuse");s["design"]=np.zeros((1,2,len(y)));s["design",0,0,:]=1;s["design",0,1,:]=x
        s["transition"]=np.eye(2);s["selection"]=np.eye(2)[:,[1]]
    start_params=property(lambda s:[2.,0.05]);param_names=property(lambda s:["sigma2.obs","sigma2.beta"])
    def transform_params(s,p):return p**2
    def untransform_params(s,p):return p**0.5
    def update(s,p,**k):p=super().update(p,**k);s["obs_cov",0,0]=p[0];s["state_cov",0,0]=p[1]
r=TVP(D.b.values,D.m.values).fit(disp=False,maxiter=2000)
b=pd.Series(r.smoothed_state[1],index=D.index);se=pd.Series(np.sqrt(r.smoothed_state_cov[1,1]),index=D.index);a=r.smoothed_state[0][-1]
print("intercept fixed:",round(a,2),"params",np.round(r.params,4),"loglik",round(r.llf,1))
for x,y in [("2010","2019"),("2020-02","2022-12"),("2023","2026-07")]:print(x,y,round(b.loc[x:y].mean(),3))
print(", ".join(f"{t:%Y-%m} {b[t]:.2f}±{1.96*se[t]:.2f}" for t in b.index if t.month in (6,12) and t.year>=2016))
b.to_frame("beta").assign(se=se).to_csv(sys.argv[2])
