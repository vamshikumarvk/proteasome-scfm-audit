import numpy as np, pandas as pd
z=np.load("tahoe_data/shortlist_effects.npz",allow_pickle=True)
g=z["genes"].astype(str); det=z["det"]
D={}
for k,n in [("Bortezomib","btz"),("Ixazomib citrate","cit"),("Ixazomib","ixa")]:
    D[n+"_u"]=z[k+"__unm"]; D[n+"_m"]=z[k+"__mat"]; D[n+"_neg"]=z[k+"__unm_neg"]; D[n+"_mneg"]=z[k+"__mat_neg"]
    D[n+"_t"]=z[k+"__unm"]/(z[k+"__unm_sd"]/np.sqrt(150)+1e-9)
df=pd.DataFrame(D,index=g); df["det"]=det
df=df[~df.index.duplicated()]
df.to_csv("gse217898/tahoe_gene_effects_all.csv")
ok=df[df.det>=0.05].copy()
print("genes detected>=5%:",len(ok))
cons=lambda neg,s: np.where(s>0,1-neg,neg)  # fraction of strata with the same sign as the mean
for n in ("btz","cit","ixa"):
    ok[n+"_cons"]=cons(ok[n+"_neg"],np.sign(ok[n+"_u"]))
# A: agreement btz & citrate, both unmatched and severity-matched, same sign, each >=0.10 and consistent
A=ok[(np.sign(ok.btz_u)==np.sign(ok.cit_u))&(np.sign(ok.btz_m)==np.sign(ok.cit_m))&(np.sign(ok.btz_m)==np.sign(ok.btz_u))
     &(ok[["btz_m","cit_m"]].abs().min(axis=1)>=0.10)&(ok.btz_cons>=0.7)&(ok.cit_cons>=0.7)].copy()
A["weak"]=A[["btz_m","cit_m"]].abs().min(axis=1)
A=A.sort_values("weak",ascending=False); print("\nA agree:",len(A)); print(A.head(25)[["btz_m","cit_m","ixa_m","btz_cons","cit_cons","det"]].round(3))
# B: separate btz from inert ixazomib; citrate must agree with btz (not plate)
B=ok[(ok.btz_m.abs()>=0.15)&(np.sign(ok.cit_m)==np.sign(ok.btz_m))&(ok.btz_cons>=0.7)&((ok.btz_m-ok.ixa_m).abs()>=0.15)&(np.sign(ok.btz_m-ok.ixa_m)==np.sign(ok.btz_m))].copy()
B["gap"]=(B.btz_m-B.ixa_m).abs(); B=B.sort_values("gap",ascending=False); print("\nB btz-vs-ixa:",len(B)); print(B.head(25)[["btz_m","cit_m","ixa_m","gap","btz_cons","det"]].round(3))
names=["HSPA5","DDIT3","EIF2AK3","ERN1","ICAM1","TJP1","CASP8","RIPK1","RIPK3","XBP1","ATF4","ATF3","HMOX1","HSPH1","DNAJB1","BAG3","HSPA1A","CXCL8","PSMB5","PSMA4","NFE2L1","SQSTM1","CASP3","PARP1","MAP1LC3B","GADD45A","DDIT4","HERPUD1","TRIB3","CHAC1"]
print("\nnamed:"); print(df.reindex(names)[["btz_u","btz_m","btz_neg","cit_u","cit_m","cit_neg","ixa_u","ixa_m","det"]].round(3))
A.to_csv("gse217898/tahoe_agree_btz_cit.csv"); B.to_csv("gse217898/tahoe_btz_vs_ixa.csv")
