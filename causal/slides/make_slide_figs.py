# Slide figures for the cause-analysis section.
# Usage (from repo root): python causal/slides/make_slide_figs.py data/월간_인구동향_출생_혼인.csv causal/slides <Pretendard ttf folder>
# Panels for DiD / synthetic control / province panel are summary bars of recorded results (see causal/SUMMARY.md).
import sys, glob, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[3]+"/*.ttf"): fm.fontManager.addfont(f)
src, out = sys.argv[1], sys.argv[2]
df = pd.read_csv(src, skiprows=[1]); df.columns=["t","birth","marr"]
df["t"]=pd.to_datetime(df["t"].str.extract(r"(\d{4}\.\d{2})")[0], format="%Y.%m"); df=df.set_index("t").astype(float)
plt.rcParams.update({"font.family":"Pretendard","font.size":10.5,"axes.spines.top":False,"axes.spines.right":False,
  "axes.edgecolor":"#444","axes.titleweight":"bold","axes.titlesize":11.5,"axes.titlelocation":"left"})
B,G,K,SH="#1D5CFF","#BDBDBD","#333333","#EEF2FF"
def shade(ax): ax.axvspan(pd.Timestamp("2020-02"),pd.Timestamp("2022-12"),color=SH,lw=0)
def lab(ax,x,y,t,up=True,**k): ax.text(x,y,t,ha="center",va="bottom" if up else "top",fontsize=9,**k)
# 1 COVID
fig,ax=plt.subplots(2,1,figsize=(6.2,5.4),gridspec_kw={"height_ratios":[1.15,1]})
r=df.rolling(12).sum().loc["2015-12":]; idx=r/r.loc[pd.Timestamp("2019-12-01")]*100
shade(ax[0]); ax[0].plot(idx.marr,color=B,lw=2.4,label="Marriages"); ax[0].plot(idx.birth,color=K,lw=2,label="Births")
ax[0].axhline(100,color="#999",lw=.7,ls=":"); ax[0].set_ylim(65,130)
ax[0].text(pd.Timestamp("2021-07"),124,"COVID-19",ha="center",fontsize=9,color=B)
ax[0].set_title("12-month totals (2019.12 = 100)"); ax[0].legend(frameon=False,fontsize=9,loc="upper right")
x=np.arange(3); w=.36; m=[-6.1,-4.1,7.4]; b=[-8.5,-5.1,5.8]
ax[1].bar(x-w/2,m,w,color=B,label="Marriages"); ax[1].bar(x+w/2,b,w,color=K,label="Births")
for i in range(3):
    lab(ax[1],x[i]-w/2,m[i]+(.4 if m[i]>0 else -.4),f"{m[i]:+.1f}",m[i]>0)
    lab(ax[1],x[i]+w/2,b[i]+(.4 if b[i]>0 else -.4),f"{b[i]:+.1f}",b[i]>0)
ax[1].axhline(0,color=K,lw=.7); ax[1].set_ylim(-16,11)
ax[1].set_xticks(x,["Pre 2015–19","COVID 2020–22","Post 2023–26"])
for i,(e,c) in enumerate([("β 0.37 (n.s.)",K),("β −0.49 (p=.04)",K),("β 0.73 (p=.009)",B)]):
    ax[1].text(x[i],-14.5,e,ha="center",fontsize=9,color=c,fontweight="bold" if c==B else "normal")
ax[1].set_title("STL trend, % per year  ·  β = marriage→birth elasticity")
fig.tight_layout(); fig.savefig(f"{out}/fig1_covid.png",dpi=220); plt.close(fig)
# 2 national
fig,ax=plt.subplots(2,1,figsize=(6.2,5.4),gridspec_kw={"height_ratios":[1.15,1]})
s=df.marr; base=s.loc["2015":"2019"]; sf=base.groupby(base.index.month).mean()/base.mean()
sa=(s/s.index.month.map(sf).values).loc["2020-06":]
ax[0].plot(sa.index,sa/1000,color=G,lw=1.3)
for a,b_ in [("2023-01","2023-12"),("2024-01","2024-12")]:
    ax[0].hlines(sa.loc[a:b_].mean()/1000,pd.Timestamp(a),pd.Timestamp(b_),color=B,lw=2.6)
ax[0].annotate("+15%",xy=(pd.Timestamp("2024-01"),sa.loc["2024"].mean()/1000),xytext=(pd.Timestamp("2023-06"),21.6),fontsize=10,color=B,fontweight="bold",arrowprops=dict(arrowstyle="->",color=B))
for d,l in [("2023-01","P1"),("2024-02","P2"),("2024-07","P3"),("2025-01","P4")]:
    ax[0].axvline(pd.Timestamp(d),color=K,ls="--",lw=.8); ax[0].text(pd.Timestamp(d),24.6,l,fontsize=9,ha="center",color=K,bbox=dict(fc="white",lw=0,pad=1))
ax[0].set_ylim(13,25.4); ax[0].set_title("Monthly marriages, seasonally adjusted (thousand)")
eff=[-8.3,10.3,3.6,2.9]; pv=[".017*",".017",".30",".30"]
ax[1].bar(np.arange(4)-.2,eff,.38,color=[G,B,G,G],label="Marriages")
ax[1].bar(np.arange(4)+.2,[.2]*4,.38,color=K,label="Births (marriage controlled)")
for i in range(4):
    lab(ax[1],i-.2,eff[i]+(.5 if eff[i]>0 else -.5),f"{eff[i]:+.1f}%  p={pv[i]}",eff[i]>0,color=B if i==1 else K)
    lab(ax[1],i+.2,.7,"≈0",True,color=K)
ax[1].axhline(0,color=K,lw=.7); ax[1].set_ylim(-14,17); ax[1].set_xticks(range(4),["P1 2023.01","P2 2024.02","P3 2024.07","P4 2025.01"],fontsize=9)
ax[1].legend(frameon=False,fontsize=8.5,loc="upper right"); ax[1].set_title("Step-dummy effect, placebo p (120 dates)")
fig.tight_layout(); fig.savefig(f"{out}/fig2_national.png",dpi=220); plt.close(fig)
# 3 regional
fig=plt.figure(figsize=(6.2,5.4)); gs=fig.add_gridspec(2,2,height_ratios=[1,1])
a0=fig.add_subplot(gs[0,0]); a1=fig.add_subplot(gs[0,1]); a2=fig.add_subplot(gs[1,:])
v=[1.8,6.5,5.3]; a0.bar(range(3),v,color=[G,G,B],width=.6)
for i,t in enumerate(v): lab(a0,i,t+.2,f"+{t}%")
a0.set_xticks(range(3),["2024","2025","Pooled"]); a0.set_ylim(0,9.5); a0.set_title("A. DiD: capital-area extra")
a0.text(1,8.4,"permutation p = .29",ha="center",fontsize=9,color=B,fontweight="bold")
a1.bar([0,1],[.818,.785],color=[B,G],width=.6)
for i,t in enumerate([.818,.785]): lab(a1,i,t+.003,f"{t:.3f}")
a1.set_xticks([0,1],["Incheon","Synthetic"]); a1.set_ylim(.72,.86); a1.set_title("B. Synthetic control: TFR 2025")
a1.text(.5,.848,"rank 4/16, p = .25",ha="center",fontsize=9,color=B,fontweight="bold")
a2.barh([1,0],[.288,-.041],color=[B,G],height=.55)
a2.text(.295,1,"+0.288  (p = .018)",va="center",fontsize=9.5,color=B,fontweight="bold"); a2.text(.01,0,"−0.041  (p = .78)",va="center",fontsize=9.5,color=K)
a2.axvline(0,color=K,lw=.7); a2.set_xlim(-.15,.5); a2.set_yticks([1,0],["Past marriage (1–2 yr before)","Future marriage (placebo)"])
a2.set_title("C. Province panel: effect on regional TFR (17 regions)")
fig.tight_layout(); fig.savefig(f"{out}/fig3_regional.png",dpi=220); plt.close(fig)
print(sa.loc["2024"].mean()/sa.loc["2023"].mean()-1)
