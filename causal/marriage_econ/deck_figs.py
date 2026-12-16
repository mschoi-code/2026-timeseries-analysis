import sys, glob, pandas as pd, numpy as np, statsmodels.api as sm, warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
src,d,fontdir,out=sys.argv[1:5]
for f in glob.glob(fontdir+"/*.ttf"): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family":"Pretendard","font.size":10.5,"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold","axes.titlesize":11.5,"axes.titlelocation":"left"})
B,G,K,SH="#1D5CFF","#BDBDBD","#333333","#EEF2FF"
v=pd.read_csv(src,skiprows=[1]); v.columns=["t","birth","marr"]
v.index=pd.to_datetime(v.t.str.extract(r"(\d{4}\.\d{2})")[0],format="%Y.%m"); marr=v.marr.astype(float)
m=pd.read_csv(f"{d}/mortgage.csv"); cols=[c for c in m.columns if "/" in c]
rate=pd.Series(m.iloc[0][cols].astype(float).values,index=pd.to_datetime([c.split(" ")[0] for c in cols],format="%Y/%m"))
e=pd.read_csv(f"{d}/emp.csv"); ec=[c for c in e.columns if c[:2]=="20"]
e=e[e.iloc[:,1].str.contains("25 - 29|30 - 34")].drop_duplicates(subset=[e.columns[1]])
emp=pd.Series(e[ec].astype(float).mean().values,index=pd.to_datetime(ec,format="%Y.%m"))
cpi=pd.read_csv(f"{d}/cpi.csv",parse_dates=["date"]).set_index("date").cpi
apt=pd.read_csv(f"{d}/apt.csv",parse_dates=["date"]).set_index("date").apt_price_index
vx=pd.read_csv(f"{d}/vix_daily.csv",parse_dates=["DATE"]).set_index("DATE").CLOSE.resample("MS").mean()
dX=pd.DataFrame({"infl":np.log(cpi).diff(12)*100,"d_rate":rate.diff(12),"d_rhouse":(np.log(apt/cpi)*100).diff(12),"d_emp":emp.diff(12),"lvix":np.log(vx)*100})
y=np.log(marr).diff(12)*100
D=pd.concat([y.rename("y"),dX.shift(6)],axis=1).dropna(); tr=D.loc["2006":"2019"]
f=sm.OLS(tr.y,sm.add_constant(tr.drop(columns="y"))).fit(); pr=f.predict(sm.add_constant(D.drop(columns="y"),has_constant="add"))
# ---- fig2: exclusion ----
fig,ax=plt.subplots(2,1,figsize=(6.2,5.4),gridspec_kw={"height_ratios":[1.1,1]})
a=D.y.rolling(3).mean().loc["2016":]; p=pr.rolling(3).mean().loc["2016":]
ax[0].axvspan(pd.Timestamp("2020-02"),pd.Timestamp("2022-12"),color=SH,lw=0)
ax[0].plot(a,color=B,lw=2.2,label="Actual"); ax[0].plot(p,color="#888",lw=2,ls="--",label="Predicted by economy + VIX")
ax[0].axhline(0,color=K,lw=.7); ax[0].axvline(pd.Timestamp("2024-01"),color=K,lw=.7,ls=":")
p24=pr.loc["2024"].mean(); a24=D.y.loc["2024"].mean()
ax[0].text(pd.Timestamp("2016-03"),16,f"2024: actual {a24:+.1f}%  vs  predicted {p24:+.1f}%",fontsize=9.5,color=B,fontweight="bold")
ax[0].set_ylim(-22,22); ax[0].legend(frameon=False,fontsize=8.5,loc="lower left"); ax[0].set_title("Marriage growth YoY (%), 3-month avg")
lab=["No controls","+ leap month","+ women 25–34","+ economy","+ economy + VIX"]; val=[19.2,19.0,19.0,20.2,20.5]
ax[1].barh(range(5)[::-1],val,color=[G,B,B,B,B],height=.6)
for i,x in enumerate(val): ax[1].text(x+.3,4-i,f"+{x}%",va="center",fontsize=9.5,color=K)
ax[1].set_yticks(range(5)[::-1],lab); ax[1].set_xlim(0,25); ax[1].set_xlabel("Jan 2024 step in marriages (all p < .001)")
ax[1].set_title("The 2024 step survives every control")
fig.tight_layout(); fig.savefig(out+"/fig2_exclude.png",dpi=220); plt.close(fig)
# ---- fig3: national + kalman ----
fig,ax=plt.subplots(2,1,figsize=(6.2,5.4),gridspec_kw={"height_ratios":[1.15,1]})
fs0=pd.read_csv(out+"/_fs_M0.csv",index_col=0,parse_dates=True).iloc[:,0]; fs3=pd.read_csv(out+"/_fs_M3.csv",index_col=0,parse_dates=True).iloc[:,0]
ax[0].axvspan(pd.Timestamp("2020-02"),pd.Timestamp("2022-12"),color=SH,lw=0)
ax[0].plot(fs0.loc["2018":],color=G,lw=2,label="Without a step: model invents a new +7%/yr trend")
ax[0].plot(fs3.loc["2018":],color=B,lw=2.6,label="With Jan 2024 step: underlying trend still declining")
ax[0].axhline(0,color=K,lw=.7); ax[0].axvline(pd.Timestamp("2024-01"),color=K,lw=.7,ls=":")
ax[0].set_ylim(-10,13); ax[0].legend(frameon=False,fontsize=8.5,loc="upper left"); ax[0].set_title("Kalman: hidden trend growth of marriages (%/yr)")
lab=["Intervention dummy\n(data-chosen date)","SARIMAX step","SARIMAX step\n+ all controls","Kalman\nstate-space"]; val=[16.8,19.2,20.5,19.6]
ax[1].bar(range(4),val,color=B,width=.55)
for i,x in enumerate(val): ax[1].text(i,x+.4,f"+{x}%",ha="center",fontsize=10)
ax[1].set_xticks(range(4),lab,fontsize=8.8); ax[1].set_ylim(0,25); ax[1].set_title("Jan 2024 marriage step: four methods agree")
fig.tight_layout(); fig.savefig(out+"/fig3_national_kalman.png",dpi=220); plt.close(fig)
