import sys, re
import numpy as np, pandas as pd
sys.path.insert(0, "toxprobe_run1/toxprobe/src")
import importlib.util
spec = importlib.util.spec_from_file_location("gs", "toxprobe_run1/toxprobe/src/toxprobe/data/gene_sets.py",
        submodule_search_locations=None)
# gene_sets uses a relative import (.interface); read constants by exec of the text sans that import
src = open("toxprobe_run1/toxprobe/src/toxprobe/data/gene_sets.py").read().replace("from .interface import CellBatch","CellBatch=None")
ns = {}; exec(compile(src,"gs","exec"), ns)
c = pd.read_csv("gse217898/counts.txt.gz", sep="\t", index_col=0)
c = c.groupby(level=0).sum(); c.columns=[x.replace("iPSC_EC","iPSC-EC") for x in c.columns]
print("genes", c.shape)
meta = pd.DataFrame([dict(sample=s, line=s.split("_")[0], t=int(s.split("_")[1]), drug=s.split("_")[2].capitalize()) for s in c.columns]).set_index("sample")
meta["drug"] = meta.drug.replace({"Dmso":"DMSO"})
print(meta.groupby(["drug","t"]).size().unstack())
print("lib sizes (M):", (c.sum()/1e6).describe()[["min","50%","max"]].round(1).to_dict())
keep = (c>=10).sum(1) >= 8
cpm = c / c.sum() * 1e6
lg = np.log2(cpm + 1)
pc = c.sum()
sets = {"cross_PI_up":ns["CONSENSUS_CROSS_PI"]["up"], "cross_PI_down":ns["CONSENSUS_CROSS_PI"]["down"],
        "btz_consensus_up":ns["CONSENSUS_BORTEZOMIB"]["up"], **ns["arm_sets"]()}
pre = ns["PROTEASOME_BOUNCEBACK_PREFIXES"]
sets["proteasome_bounceback"] = [g for g in c.index if g.startswith(pre) and re.fullmatch(r"PSM[ABCD]\d+",g)] + ns["PROTEASOME_BOUNCEBACK_EXTRA"]
cov = {k:(sum(g in c.index and keep[g] for g in v), len(v), [g for g in v if g not in c.index or not keep[g]]) for k,v in sets.items()}
for k,v in cov.items(): print(f"coverage {k}: {v[0]}/{v[1]} missing/lowexpr={v[2]}")
rows=[]; gene_rows=[]
for t in (24,72):
    for line in ["iPSC-EC1","iPSC-EC2","PAE1","PAE2"]:
        d0 = meta[(meta.line==line)&(meta.t==t)&(meta.drug=="DMSO")].index[0]
        for drug in ["Bortezomib","Carfilzomib"]:
            s = meta[(meta.line==line)&(meta.t==t)&(meta.drug==drug)].index[0]
            lfc = lg[s]-lg[d0]
            for k,v in sets.items():
                gg=[g for g in v if g in c.index and keep[g]]
                rows.append(dict(t=t,line=line,drug=drug,set=k,score=lfc[gg].mean(),n=len(gg)))
            for g in ["HSPA5","HMOX1","DDIT3","ATF3","DNAJB1","BAG3","HSPA1A"]:
                gene_rows.append(dict(t=t,line=line,drug=drug,gene=g,lfc=lfc[g]))
r = pd.DataFrame(rows)
# signed consensus
piv = r.pivot_table(index=["t","line","drug"],columns="set",values="score").reset_index()
piv["cross_PI_signed"] = piv.cross_PI_up - piv.cross_PI_down
r.to_csv("gse217898/set_scores_long.csv",index=False)
pd.set_option("display.width",250); pd.set_option("display.max_columns",30)
sc = ["cross_PI_signed","btz_consensus_up","er_upr","nrf2_oxidative","hsp_control","proteasome_bounceback","mitochondrial"]
print("\nmean over 4 lines of drug-minus-DMSO log2FC (set mean)")
print(piv.groupby(["t","drug"])[sc].mean().round(2))
print("\nper-line, 24h and 72h, cross_PI_signed and hsp_control")
for s_ in ["cross_PI_signed","hsp_control","er_upr"]:
    print(s_); print(piv.pivot_table(index=["t","line"],columns="drug",values=s_).round(2))
g = pd.DataFrame(gene_rows)
print("\nsingle genes, mean lfc over 4 lines"); print(g.groupby(["t","drug","gene"]).lfc.mean().unstack().round(2))
print("\nHSPA5 per line"); print(g[g.gene=="HSPA5"].pivot_table(index=["t","line"],columns="drug",values="lfc").round(2))
