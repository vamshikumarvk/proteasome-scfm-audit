import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":0.8})
BTZ,CIT,IXA,CFZ,HHT="#0072B2","#E69F00","#8C8C8C","#D55E00","#009E73"

# ---------- Panel A inputs (tahoe_gene_effects_all.csv, severity-matched) ----------
E=pd.read_csv("gse217898/tahoe_gene_effects_all.csv",index_col=0)
genes=["HSP90AA1","HSPA8","HSPH1","HSPA1A","UBC","DNAJB1","BAG3","CHORDC1","HSPB1","PSMD14","SQSTM1"]
A=E.loc[genes,["btz_m","cit_m","ixa_m"]]
print("PANEL A (severity-matched mean log-norm diff vs DMSO)"); print(A.round(3).to_string())
# ---------- Panel B inputs: step28.log (verified per-cell r and shifts) ----------
B=pd.DataFrame({"shift":[-0.0004,0.0212,0.0212,0.3535],"r":[0.0893,0.0681,-0.0331,-0.0726]},
               index=["Bortezomib","Ixazomib citrate","Ixazomib (plain)","Homoharringtonine"])
log=open("step28.log",encoding="utf-8",errors="replace").read()
for nm,s,r in [("Bortezomib","-0.0004","+0.0893"),("Ixazomib citrate","+0.0212","+0.0681"),("Ixazomib ","+0.0212","-0.0331"),("Homoharringtonine","+0.3535","-0.0726")]:
    line=[l for l in log.splitlines() if l.split()[:len(nm.split())]==nm.split() and "inflam" not in l and s in l and r in l][0]
    assert s in line and r in line, (nm,line)
print("\nPANEL B (from step28.log, asserted)"); print(B.to_string())
# ---------- Panel C inputs: GSE217898, ALL EIGHT DRUGS ----------
# GSE217898 is a balanced 8-drug panel: 4 endothelial lines x 9 conditions x 2 timepoints.
# Aspirin and cyclophosphamide are expected to be near-inert on endothelium in vitro
# (cyclophosphamide needs hepatic activation), so the two of them give a MEASURED null floor.
# The previous Panel C plotted HSPA5 and HMOX1. Both fail that floor and are no longer shown:
# HSPA5 24 h is -0.41 under bortezomib but -0.53 under chloroquine and -0.72 under doxorubicin,
# and HMOX1 rises +1.31 under aspirin. The HSPA5 7/8 count is kept below only as a load check.
c=pd.read_csv("gse217898/counts.txt.gz",sep="\t",index_col=0).groupby(level=0).sum()
c.columns=[x.replace("iPSC_EC","iPSC-EC") for x in c.columns]
cpm=c/c.sum()*1e6; lg=np.log2(cpm+1)
lines=["iPSC-EC1","iPSC-EC2","PAE1","PAE2"]
DRUGS=["Aspirin","Cyclophosphamide","Lapatinib","Sunitinib","Chloroquine","Doxorubicin","Bortezomib","Carfilzomib"]
INERT=["Aspirin","Cyclophosphamide"]
SHORT={"Aspirin":"Aspirin","Cyclophosphamide":"Cyclophosph.","Lapatinib":"Lapatinib","Sunitinib":"Sunitinib",
       "Chloroquine":"Chloroquine","Doxorubicin":"Doxorubicin","Bortezomib":"Bortezomib","Carfilzomib":"Carfilzomib"}
UPS=["PSMB1","PSMB2","PSMB3","PSMB4","PSMB5","PSMB6","PSMB7","PSMA7","PSMD1","PSMD3","PSMD14","PSMC4"]
JUN=["CDH5","TJP1","CTNNB1"]
expressed=cpm.index[(cpm>5).sum(axis=1)>=36]
for g in UPS+JUN: assert cpm.loc[g].mean()>5, g
def lfc(l,t,d): return lg[f"{l}_{t}_{d}"]-lg[f"{l}_{t}_DMSO"]
rows=[]
for l in lines:
    for t in (24,72):
        for dr in DRUGS:
            x=lfc(l,t,dr)
            rows.append(dict(line=l,t=t,drug=dr,UPS=x[UPS].mean(),JUN=x[JUN].mean(),
                             sev=x.reindex(expressed).abs().mean(),HMOX1=x["HMOX1"],HSPA5=x["HSPA5"]))
C=pd.DataFrame(rows); d24=C[C.t==24]
# --- pre-plot verification: print every value that will be drawn, and assert the claims ---
print("\nPANEL C: GSE217898, 24 h, mean over 4 lines")
print(d24.groupby("drug")[["UPS","JUN","sev"]].mean().reindex(DRUGS).round(3).to_string())
for col in ("UPS","JUN","sev"):
    print(f"\nPANEL C per-line values plotted - {col}")
    print(d24.pivot_table(index="drug",columns="line",values=col).reindex(DRUGS).round(3).to_string())
flo=lambda col: d24[d24.drug.isin(INERT)][col]
assert abs(d24[d24.drug=="Bortezomib"].UPS.mean()-1.081)<0.01
assert abs(d24[d24.drug=="Carfilzomib"].UPS.mean()-1.242)<0.01
assert d24[~d24.drug.isin(["Bortezomib","Carfilzomib"])].groupby("drug").UPS.mean().max()<0.20
assert abs(d24[d24.drug=="Bortezomib"].JUN.mean()+1.153)<0.01
assert abs(flo("UPS").mean()-0.170)<0.01 and abs(flo("JUN").mean()+0.487)<0.01
h5=C[(C.drug=="Bortezomib")].HSPA5; assert int((h5<0).sum())==7 and len(h5)==8
print("\nload check: HSPA5 below DMSO in",int((h5<0).sum()),"/ 8 bortezomib pairs (not plotted)")
print("load check: HMOX1 24 h aspirin %+.2f, bortezomib %+.2f (not plotted)"%(
      d24[d24.drug=="Aspirin"].HMOX1.mean(),d24[d24.drug=="Bortezomib"].HMOX1.mean()))
ups_sign=d24[d24.drug=="Bortezomib"].set_index("line").UPS
print("bortezomib UPS per line:",{k:round(v,2) for k,v in ups_sign.items()},
      "-> positive in",int((ups_sign>0).sum()),"/4 lines")
sev72=C[(C.t==72)].pivot_table(index="drug",columns="line",values="sev")
assert sev72["PAE1"].min()>0.85, "PAE1 72 h outlier check"
print("PAE1 72 h severity for every drug incl. inert:",sev72["PAE1"].round(2).to_dict())

# ---------- figure ----------
fig=plt.figure(figsize=(11,11.8))
gs=fig.add_gridspec(2,12,height_ratios=[1.05,1],hspace=0.72,wspace=2.3,left=0.09,right=0.985,top=0.935,bottom=0.235)
axA=fig.add_subplot(gs[0,0:6]); axB1=fig.add_subplot(gs[0,7:10]); axB2=fig.add_subplot(gs[0,10:12])
axC1=fig.add_subplot(gs[1,0:4]); axC2=fig.add_subplot(gs[1,4:8]); axC3=fig.add_subplot(gs[1,8:12])
def tag(ax,t,x=None):
    pass
def head(ax,t,title,dx=0.0):
    pos=ax.get_position(); fig.text(pos.x0-0.075+dx if t!="B" else pos.x0-0.075,pos.y1+0.035,t,fontsize=14,fontweight="bold",va="bottom")
    fig.text(pos.x0-0.05+dx if t!="B" else pos.x0-0.05,pos.y1+0.035,title,fontsize=9.5,va="bottom")
# A
y=np.arange(len(genes))[::-1]; h=0.26
for k,(col,colr,lab) in enumerate([("btz_m",BTZ,"Bortezomib"),("cit_m",CIT,"Ixazomib citrate"),("ixa_m",IXA,"Plain ixazomib")]):
    axA.barh(y+(1-k)*h,A[col],h,color=colr,label=lab,edgecolor="none")
axA.set_yticks(y); axA.set_yticklabels(genes,fontsize=8.5); axA.axvline(0,color="k",lw=0.8)
axA.get_yticklabels()[-1].set_fontweight("bold")
axA.set_xlabel("Mean expression change vs DMSO (log-normalised)")
axA.legend(frameon=False,fontsize=8,loc="center right")
head(axA,"A","Tahoe-100M, 50 cancer lines: cytosolic proteotoxic response")
axA.text(-0.12,-0.17,"ER-UPR and death markers CHOP, PERK, IRE1α, ICAM-1, CASP8, RIPK1, RIPK3\nare flat or undetected in these cells.  Severity-matched; plate offset ≈ +0.04.",transform=axA.transAxes,fontsize=7.8,va="top",color="#222")
# B
names=list(B.index); cols=[BTZ,CIT,IXA,HHT]; xs=np.arange(4)
axB1.bar(xs,B["shift"],color=cols,width=0.65); axB1.axhline(0,color="k",lw=0.8); axB1.set_ylim(-0.02,0.38)
axB1.set_xticks(xs); axB1.set_xticklabels(["Bort.","Citrate","Plain\nixaz.","HHT"],fontsize=8)
axB1.set_ylabel("Inflammatory score shift vs DMSO")
for x_,v in zip(xs,B["shift"]): axB1.text(x_,max(v,0)+0.012,(f"{v:+.2f}" if abs(v)>=0.005 else "0.00"),ha="center",va="bottom",fontsize=7.5)
axB2.bar(xs,B["r"],color=cols,width=0.65); axB2.axhline(0,color="k",lw=0.8); axB2.set_ylim(-0.25,0.25)
axB2.set_xticks(xs); axB2.set_xticklabels(["B","C","I","H"],fontsize=8); axB2.set_ylabel("Per-cell r, inflammation vs severity",fontsize=7.5)
for x_,v in zip(xs,B["r"]): axB2.text(x_,v+(0.02 if v>=0 else -0.02),f"{v:+.2f}",ha="center",va="bottom" if v>=0 else "top",fontsize=7)
head(axB1,"B","22-gene NF-κB/TNF inflammatory panel (OUR panel, not from Mandal/Sawant)")
axB1.text(-0.35,-0.22,"Proteasome inhibitors leave the panel unchanged and\nuncoupled from severity (|r| < 0.1). Homoharringtonine\n(HHT) raises it +0.35 without tracking severity.\nGene set defined in this project, not a published signature.\nBort. = bortezomib; HHT = homoharringtonine.",transform=axB1.transAxes,fontsize=7.4,va="top",color="#222")
# C -- all eight drugs, scored against the aspirin / cyclophosphamide floor
mk={"iPSC-EC1":"o","iPSC-EC2":"o","PAE1":"s","PAE2":"s"}; fc={"iPSC-EC1":"full","iPSC-EC2":"none","PAE1":"full","PAE2":"none"}
GREY,INERTC="#9A9A9A","#C8C8C8"
dcol={d:(INERTC if d in INERT else GREY) for d in DRUGS}; dcol["Bortezomib"]=BTZ; dcol["Carfilzomib"]=CFZ
def drugpanel(ax,col,ylab,title,zero=True):
    for xi,d in enumerate(DRUGS):
        sub=d24[d24.drug==d]; colr=dcol[d]
        for i,l in enumerate(lines):
            v=float(sub[sub.line==l][col].iloc[0])
            ax.plot(xi+(i-1.5)*0.11,v,marker=mk[l],ms=5.2,mfc=colr if fc[l]=="full" else "white",mec=colr,mew=1.2,ls="none",zorder=3)
        ax.hlines(sub[col].mean(),xi-0.32,xi+0.32,color=colr,lw=2.0,zorder=4)
    lo,hi=flo(col).min(),flo(col).max()
    ax.axhspan(lo,hi,color="#000000",alpha=0.055,zorder=0)
    ax.annotate("inert-drug floor",xy=(7.45,(lo+hi)/2),fontsize=6.6,color="#555",ha="right",va="center")
    if zero: ax.axhline(0,color="k",lw=0.8,zorder=1)
    ax.set_xticks(range(len(DRUGS))); ax.set_xticklabels([SHORT[d] for d in DRUGS],fontsize=7,rotation=40,ha="right",rotation_mode="anchor")
    for lab,d in zip(ax.get_xticklabels(),DRUGS):
        if d in ("Bortezomib","Carfilzomib"): lab.set_fontweight("bold"); lab.set_color(dcol[d])
    ax.set_xlim(-0.6,len(DRUGS)-0.4); ax.set_ylabel(ylab,fontsize=8)
    ax.set_title(title,fontsize=8.2,loc="left",pad=5)
drugpanel(axC1,"UPS","log2 fold change vs DMSO, 24 h",
          "Proteasome subunit feedback (12 genes)")
drugpanel(axC2,"JUN","log2 fold change vs DMSO, 24 h",
          "Junction genes CDH5, TJP1, CTNNB1")
drugpanel(axC3,"sev","Mean |log2 FC|, 10,638 genes",
          "Overall response size (severity)",zero=False)
head(axC1,"C","GSE217898: eight drugs in human endothelium, against a measured null floor")
axC1.text(0.0,-0.42,"Only the proteasome inhibitors raise the module\n(+1.08 and +1.24 vs +0.09 to +0.19 for all six\ncomparators). Bortezomib is flat in iPSC-EC1,\nthe line that barely responded to it at all.",
          transform=axC1.transAxes,fontsize=7.0,va="top",color="#222")
axC2.text(0.0,-0.42,"Bortezomib drops them furthest on average\n(-1.15), but the per-line spread overlaps the\nfloor: doxorubicin and sunitinib reach -0.69,\nand one line gives bortezomib only -0.26.",
          transform=axC2.transAxes,fontsize=7.0,va="top",color="#222")
axC3.text(0.0,-0.42,"The two inhibitors are also the two largest\nresponses overall, so severity remains the\nalternative explanation for any gene that\nseparates them from the comparators.",
          transform=axC3.transAxes,fontsize=7.0,va="top",color="#222")
leg=[Line2D([],[],marker="o",color="#444",mfc="#444",ls="none",label="iPSC-EC line 1"),Line2D([],[],marker="o",color="#444",mfc="white",ls="none",label="iPSC-EC line 2"),
     Line2D([],[],marker="s",color="#444",mfc="#444",ls="none",label="Aortic EC 1"),Line2D([],[],marker="s",color="#444",mfc="white",ls="none",label="Aortic EC 2"),
     Line2D([],[],color=BTZ,lw=6,label="Bortezomib 0.002 µM"),Line2D([],[],color=CFZ,lw=6,label="Carfilzomib 0.025 µM"),
     Line2D([],[],color=GREY,lw=6,label="Six comparator drugs"),Line2D([],[],color=INERTC,lw=6,label="Aspirin, cyclophosphamide (near-inert)")]
fig.legend(handles=leg,loc="lower center",ncol=4,frameon=False,fontsize=7.6,bbox_to_anchor=(0.5,0.030))
fig.text(0.5,0.004,"Panel C: carfilzomib was dosed 12.5× higher than bortezomib, so this is not a potency comparison.  n = 1 per line per drug per timepoint, no statistics; the floor band is the range of the two near-inert drugs.\nAortic and iPSC-derived endothelium, not lung or brain microvascular cells.  24 h only: at 72 h every drug including the inert ones moves PAE1 by 0.89–1.09, so that stratum is unusable.",ha="center",fontsize=7.4,color="#222")
fig.savefig("figures/sawant_2026_summary.png",dpi=300,facecolor="white")
print("saved")
