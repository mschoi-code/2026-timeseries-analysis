import sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
D=sys.argv[1]
BLUE=RGBColor(0x1D,0x5C,0xFF); BLK=RGBColor(0x11,0x11,0x11); GRY=RGBColor(0x55,0x55,0x55); F="Pretendard"
prs=Presentation(); prs.slide_width=Inches(13.333); prs.slide_height=Inches(7.5)
from pptx.oxml.ns import qn
from lxml import etree
def runs(p,parts,size,bold=False,color=BLK):
    for t,hl in parts:
        f = ('b' if hl is True else '') if not isinstance(hl,str) else hl
        r=p.add_run(); r.text=t; r.font.name=F; r.font.size=Pt(size)
        r.font.bold = bold or ('m' in f) or ('y' in f)
        r.font.color.rgb = BLUE if 'b' in f else color
        if 'y' in f:
            rPr=r._r.get_or_add_rPr(); sf=rPr.find(qn('a:solidFill'))
            h=etree.SubElement(rPr,qn('a:highlight')); c=etree.SubElement(h,qn('a:srgbClr')); c.set('val','FFF27A')
            sf.addnext(h)
def tb(s,x,y,w,h):
    t=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)).text_frame; t.word_wrap=True; return t
def base(title):
    s=prs.slides.add_slide(prs.slide_layouts[6])
    runs(tb(s,0.6,0.45,9,0.4).paragraphs[0],[("Time Series Analysis | Team 21",False)],14,color=GRY)
    runs(tb(s,0.6,0.85,12.2,0.9).paragraphs[0],title,34,bold=True); return s
def bullets(s,bl,size=17,y=2.0,w=6.4):
    t=tb(s,0.6,y,w,3.9)
    for i,b in enumerate(bl):
        p=t.paragraphs[0] if i==0 else t.add_paragraph(); p.space_after=Pt(12); p.line_spacing=1.12; runs(p,[("•  ",False)]+b,size)
S=[
 dict(title=[("Cause analysis 1: ",False),("COVID-19 before / during / after",True)],
  bullets=[[("STL trend → ",'m'),("during COVID, marriages fell ",False),("7% below the pre-COVID trend",'y'),("; births kept declining, just more slowly",False)],
           [("Elasticity regression → ",'m'),("marriage→birth link 0.37 (n.s.) → −0.49 → ",False),("0.73 (p = .009)",'y'),(": it broke, then came back stronger",False)],
           [("Excess vs shortfall + cohort → ",'m'),("post-COVID excess was ~4× the shortfall: ",False),("not a catch-up",'y')]],
  take=[("COVID explains the dip, ",False),("not the rebound",True)], fig="fig1_covid.png",
  foot="Pre 2015.01–2020.01 · COVID 2020.02–2022.12 · Post 2023.01–2026.07 (2026 provisional). STL on monthly KOSIS data; elasticity = birth YoY on 9–20-month-lagged marriage YoY, HAC s.e."),
 dict(title=[("Cause analysis 2: ",False),("ruling out other causes",True)],
  bullets=[[("Economic regression (rate, inflation, house price, youth jobs, VIX) → ",'m'),("predicts −3% for 2024; actual was +14%",'y')],
           [("Leap-month dummy → ",'m'),("cuts marriages by 6.5% (p = .01), but the 2023 leap month explains <1% of the year",False)],
           [("Demographics + VIF check → ",'m'),("women 25–34 not significant (p = .78–.98); all VIF < 5",False)],
           [("SARIMAX step + every control → ",'m'),("Jan 2024 step stays at +19–21%",'y')]],
  take=[("The 2024 jump is ",False),("not explained by usual suspects",True)], fig="fig2_exclude.png",
  foot="Monthly 2006.01–2026.07. Predictors lagged 6 months; YoY model fit on 2006–2019. Step test: SARIMA(0,1,1)(0,1,1)12 on log marriages + COVID dummy + controls. Leap month = share of days in the lunar leap month. VIX = CBOE monthly mean."),
 dict(title=[("Cause analysis 3: ",False),("what the Kalman filter reveals",True)],
  bullets=[[("Kalman state-space model → ",'m'),("with the step, the ",False),("underlying trend is still declining",'y'),(" (−5%/yr → −2%/yr); without it, the model invents a +7%/yr trend",False)],
           [("Four methods (intervention, SARIMAX ×2, Kalman) → ",'m'),("all find a ",False),("+17–21% marriage step in Jan 2024",'y'),(", the month of the newborn loan and gift deduction",False)],
           [("Birth model with marriages → ",'m'),("no direct step in births",False)]],
  take=[("A one-time level jump, ",False),("not a trend reversal",True)], fig="fig3_national_kalman.png",
  foot="Kalman: log marriages = local linear trend + stochastic seasonal + COVID + economy + leap month + women 25–34 (+ policy steps); filtered slope shown. AIC −524 → −538 with steps. Policy dates from press reports; one national series cannot separate policy from other Jan 2024 changes."),
 dict(title=[("Cause analysis 4: ",False),("regional policy",True)],
  bullets=[[("DiD + permutation test → ",'m'),("no capital-area premium",'y'),(" from the gift deduction (p = .29; only +1.8% in 2024)",False)],
           [("Synthetic control (Incheon) → ",'m'),("+4%, but rank 4/16 (p = .25)",'y'),("; the gap appeared before the policy could act",False)],
           [("Province panel + placebo → ",'m'),("past marriage still leads fertility (p = .018)",'y'),("; future marriage does not",False)]],
  take=[("A nationwide step, ",False),("not a regional policy effect",True)], fig="fig3_regional.png",
  foot="A: capital (Seoul·Incheon·Gyeonggi) vs others, monthly marriages 2019–2025, region & month effects; permutation over 680 three-region sets. B: donor weights Seoul 48%, Jeju 19%, Jeonnam 17%, Daegu 8%. C: annual panel 2000–2023, region & year FE, clustered s.e."),
]
for d in S:
    s=base(d["title"]); bullets(s,d["bullets"],16 if len(d["bullets"])<4 else 15)
    s.shapes.add_picture(f"{D}/{d['fig']}",Inches(7.15),Inches(1.85),height=Inches(4.75))
    runs(tb(s,0.6,5.85,6.4,0.7).paragraphs[0],d["take"],20,bold=True)
    runs(tb(s,0.6,6.7,12.2,0.6).paragraphs[0],[(d["foot"],False)],10.5,color=GRY)
# conclusion
s=base([("Cause analysis: ",False),("what drove the rebound?",True)])
cards=[("1","Births follow marriages",[("Granger test, IRF, province panel → ",'m'),("Granger p < .0001, IRF peak ~9 months, panel p = .018",False)]),
       ("2","Marriages jumped once in Jan 2024",[("SARIMAX step + controls → ",'m'),("+20% step",'y'),("; not COVID catch-up, economy, VIX, leap month or demographics",False)]),
       ("3","The base trend is still falling",[("Kalman filter → ",'m'),("underlying trend −2 to −5%/yr",'y'),(": scenarios assuming continued growth may be optimistic",False)])]
for i,(n,h,body) in enumerate(cards):
    x=0.6+i*4.1
    box=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,Inches(x),Inches(2.1),Inches(3.8),Inches(3.4))
    box.fill.solid(); box.fill.fore_color.rgb=RGBColor(0xEE,0xF2,0xFF); box.line.fill.background(); box.adjustments[0]=0.06
    t=tb(s,x+0.3,2.3,3.2,3.0)
    runs(t.paragraphs[0],[(n,True)],40,bold=True)
    p=t.add_paragraph(); p.space_before=Pt(6); runs(p,[(h,False)],20,bold=True)
    p=t.add_paragraph(); p.space_before=Pt(10); p.line_spacing=1.15; runs(p,body,15,color=RGBColor(0x33,0x33,0x33))
runs(tb(s,0.6,5.85,12.2,0.7).paragraphs[0],[("The rebound came from a one-time ",False),("nationwide jump in marriages",True),("; its exact cause cannot be pinned to a single policy",False)],20,bold=True)
runs(tb(s,0.6,6.7,12.2,0.6).paragraphs[0],[("One national series has no control group; regional comparisons (DiD, synthetic control) found no policy-exposure difference.",False)],10.5,color=GRY)
prs.save(f"{D}/원인분석_발표.pptx")
