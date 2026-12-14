"""
studydesign_20261213_r02.py  -- run id studydesign-20261213-r02 (r01 scenarios were wrong: line spread 0.6 is mismatch+iPSC_EC1 failure, not donor sd)
Variance components from GSE217898 + signal-injection detection floor + prospective power
for the BTZ-vs-CFZ crossover design. Cheap CPU only. Paths hardcoded.

Inputs : gse217898/counts.txt.gz
Outputs: studydesign/runs/results_studydesign-20261213-r01_<UTC>/results.json (+csv)

PRE-REGISTERED BEFORE RUNNING (module lists fixed here):
  PSM   = all expressed PSMA/B/C/D genes (a-priori, no hand picking)
  UPRmt = HSPD1 HSPE1 HSPA9 CLPP LONP1 YME1L1 SPG7 HTRA2 ATF5 TRAP1
  BARR  = CDH5 CLDN5 OCLN TJP1
  ER    = DDIT3 HSPA5 XBP1 ATF6 ERN1 EIF2AK3 DNAJB9 HERPUD1   (exploratory, our list)
Module score = mean over module genes of (log2CPM+1 drug - same line/time DMSO).
Severity S    = mean |delta| over expressed genes EXCLUDING all module genes (orthogonal to readouts).
NOTE: n=1 per line x drug x time, so within-line replicate variance is NOT measured; the proxy is
the spread between the two near-inert drugs (aspirin, cyclophosphamide) in the same stratum, which
is an UPPER bound (it includes any true small drug difference).
"""
import gzip, json, re, datetime, os
import numpy as np, pandas as pd
from scipy import stats

RUN = "studydesign-20261213-r02"
IN = "gse217898/counts.txt.gz"
OUT = f"studydesign/runs/results_{RUN}_{datetime.datetime.utcnow():%Y%m%dT%H%M%SZ}"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261213)

# ---------- load ----------
df = pd.read_csv(IN, sep="\t", index_col=0)
cpm = df / df.sum(0) * 1e6
L = np.log2(cpm + 1)
expressed = (cpm >= 1).sum(1) >= 36
L = L[expressed]
genes = np.array(L.index)
print("expressed genes", len(genes))
meta = pd.DataFrame([c.rsplit("_", 2) for c in L.columns], columns=["line", "t", "drug"], index=L.columns)
meta["t"] = meta.t.astype(int)
lines = ["PAE1", "PAE2", "iPSC_EC1", "iPSC_EC2"]
drugs = [d for d in meta.drug.unique() if d != "DMSO"]
comp = ["Aspirin", "Cyclophosphamide", "Lapatinib", "Chloroquine", "Sunitinib", "Doxorubicin"]
inert = ["Aspirin", "Cyclophosphamide"]

D = {}  # (line,t,drug) -> delta vector
for (ln, t), g in meta.groupby(["line", "t"]):
    ref = L[g.index[g.drug == "DMSO"][0]].values
    for c in g.index[g.drug != "DMSO"]:
        D[(ln, t, g.loc[c, "drug"])] = L[c].values - ref

gi = {g: i for i, g in enumerate(genes)}
mods = {
    "PSM": [g for g in genes if re.match(r"^PSM[ABCD]\d+$", g)],
    "UPRmt": [g for g in "HSPD1 HSPE1 HSPA9 CLPP LONP1 YME1L1 SPG7 HTRA2 ATF5 TRAP1".split() if g in gi],
    "BARR": [g for g in "CDH5 CLDN5 OCLN TJP1".split() if g in gi],
    "ER": [g for g in "DDIT3 HSPA5 XBP1 ATF6 ERN1 EIF2AK3 DNAJB9 HERPUD1".split() if g in gi],
}
print({k: len(v) for k, v in mods.items()})
modidx = {k: np.array([gi[g] for g in v]) for k, v in mods.items()}
allmod = np.unique(np.concatenate(list(modidx.values())))
keep = np.ones(len(genes), bool); keep[allmod] = False

def sev(v): return np.abs(v[keep]).mean()
S = {k: sev(v) for k, v in D.items()}
M = {m: {k: v[ix].mean() for k, v in D.items()} for m, ix in modidx.items()}

# ---------- A. variance components ----------
res = {"run_id": RUN, "n_expressed": int(len(genes)), "module_sizes": {k: len(v) for k, v in mods.items()}}
strata = [(l, t) for l in lines for t in (24, 72) if not (l == "PAE1" and t == 72)]  # PAE1_72 outlier stratum dropped

def sw(getter):  # within-stratum sd from the two inert drugs, upper bound on replicate sd
    d = np.array([getter(l, t, "Aspirin") - getter(l, t, "Cyclophosphamide") for l, t in strata])
    return float(np.sqrt(np.mean(d ** 2) / 2)), len(strata)

res["sigma_w_inert_pair"] = {}
for m in mods:
    s, n = sw(lambda l, t, d, m=m: M[m][(l, t, d)]); res["sigma_w_inert_pair"][m] = s
s, n = sw(lambda l, t, d: S[(l, t, d)]); res["sigma_S_w"] = s; res["sigma_w_df"] = n

# module-agnostic noise as function of module size k (random gene sets, non-module genes)
pool = np.where(keep)[0]
sizes = [4, 8, 10, 34]
res["sigma_w_random_by_k"] = {}
res["beta_random_by_k"] = {}
def pooled_beta(score_fn, sev_fn, drugs_use, t=24):
    xs, ys = [], []
    for l in lines:
        x = np.array([sev_fn(l, t, d) for d in drugs_use]); y = np.array([score_fn(l, t, d) for d in drugs_use])
        xs.append(x - x.mean()); ys.append(y - y.mean())
    x = np.concatenate(xs); y = np.concatenate(ys)
    return float((x * y).sum() / (x * x).sum())
RS = {}
for k in sizes:
    sws, bs = [], []
    for _ in range(400):
        ix = rng.choice(pool, k, replace=False)
        sc = {kk: v[ix].mean() for kk, v in D.items()}
        d = np.array([sc[(l, t, "Aspirin")] - sc[(l, t, "Cyclophosphamide")] for l, t in strata])
        sws.append(np.sqrt(np.mean(d ** 2) / 2))
        bs.append(pooled_beta(lambda l, t, dr: sc[(l, t, dr)], lambda l, t, dr: S[(l, t, dr)], comp))
    RS[k] = (np.array(sws), np.array(bs))
    res["sigma_w_random_by_k"][k] = {"mean": float(np.mean(sws)), "p90": float(np.percentile(sws, 90))}
    res["beta_random_by_k"][k] = {"rms": float(np.sqrt(np.mean(np.square(bs)))), "mean": float(np.mean(bs))}

# real-module severity slope (comparators only) and PI contrast residual per line
res["modules"] = {}
bpool = {}
for m in mods:
    b = pooled_beta(lambda l, t, d, m=m: M[m][(l, t, d)], lambda l, t, d: S[(l, t, d)], comp)
    bpool[m] = b
    r = []
    for l in lines:
        raw = M[m][(l, 24, "Bortezomib")] - M[m][(l, 24, "Carfilzomib")]
        adj = raw - b * (S[(l, 24, "Bortezomib")] - S[(l, 24, "Carfilzomib")])
        r.append((raw, adj))
    r = np.array(r)
    sd_adj = float(r[:, 1].std(ddof=1)); df_ = 3
    lo = sd_adj * np.sqrt(df_ / stats.chi2.ppf(0.9, df_)); hi = sd_adj * np.sqrt(df_ / stats.chi2.ppf(0.1, df_))
    res["modules"][m] = {"beta_comparators": b, "per_line_BTZ_minus_CFZ_raw": r[:, 0].tolist(),
                         "per_line_adj": r[:, 1].tolist(), "mean_adj": float(r[:, 1].mean()),
                         "sd_adj_across_lines": sd_adj, "sd_adj_80CI": [float(lo), float(hi)]}
# severity: spread and reliability
sev_in_line = []
for l in lines:
    x = np.array([S[(l, 24, d)] for d in comp]); sev_in_line.append(x - x.mean())
var_S = float(np.var(np.concatenate(sev_in_line), ddof=1))
res["severity"] = {"var_within_line_across_comparators_24h": var_S,
                   "reliability_lambda": float(max(0, 1 - res["sigma_S_w"] ** 2 / var_S)),
                   "PI_vs_comparator_range_24h": {l: {"BTZ": S[(l, 24, "Bortezomib")], "CFZ": S[(l, 24, "Carfilzomib")],
                                                      "comp_min": min(S[(l, 24, d)] for d in comp), "comp_max": max(S[(l, 24, d)] for d in comp)} for l in lines},
                   "BTZ_minus_CFZ_severity_24h": [S[(l, 24, "Bortezomib")] - S[(l, 24, "Carfilzomib")] for l in lines]}
sigS = res["sigma_S_w"]; lam = res["severity"]["reliability_lambda"]
S_lo = float(np.mean([min(S[(l, 24, d)] for d in comp) for l in lines]))
S_hi = float(np.mean([max(S[(l, 24, d)] for d in ("Bortezomib", "Carfilzomib")) for l in lines]))
res["severity"]["S_ladder_range_used"] = [S_lo, S_hi]

# ---------- C. signal injection: detection floor in the EXISTING 4-line data ----------
# Test: T_main = mean_l r_l ; T_x = mean(r over aortic lines) - mean(r over iPSC lines)
# r_l = [M_BTZ - M_CFZ] - beta_hat * [S_BTZ - S_CFZ], beta_hat from the six comparators (pooled within line)
def Tstats(sc, beta):
    r = np.array([sc[(l, 24, "Bortezomib")] - sc[(l, 24, "Carfilzomib")] - beta * (S[(l, 24, "Bortezomib")] - S[(l, 24, "Carfilzomib")]) for l in lines])
    return r.mean(), r[:2].mean() - r[2:].mean()
res["injection_floor_existing_data"] = {}
for k in (10, 34):
    Tm, Tx = [], []
    for _ in range(1500):
        ix = rng.choice(pool, k, replace=False)
        sc = {kk: v[ix].mean() for kk, v in D.items()}
        b = pooled_beta(lambda l, t, d: sc[(l, t, d)], lambda l, t, d: S[(l, t, d)], comp)
        a, c = Tstats(sc, b); Tm.append(a); Tx.append(c)
    Tm, Tx = np.array(Tm), np.array(Tx)
    out = {}
    for name, T, gain in (("main_effect", Tm, 1.0), ("crossover", Tx, 1.0)):
        thr = np.percentile(np.abs(T - np.median(T)), 95)
        # inject +delta (main) or +delta/2,+delta/2,-delta/2,-delta/2 per line (crossover => T shifts by delta)
        grid = np.linspace(0, 3, 301)
        pw = [np.mean(np.abs(T + dlt * gain - np.median(T)) > thr) for dlt in grid]
        d80 = float(grid[np.argmax(np.array(pw) >= 0.8)]) if max(pw) >= 0.8 else None
        out[name] = {"null_sd": float(T.std()), "threshold_95": float(thr), "delta_80pct_power_log2": d80}
    res["injection_floor_existing_data"][f"k{k}"] = out

# ---------- B. prospective power ----------
def fit_noise(n, R, sig_e, sig_d, beta, tau_pair, sigS, nsim=2000):
    """Return donor-level m-hat noise for two cell types under the NULL (m_true=0), shape (nsim, n) each."""
    out = []
    for c in range(2):
        eps = rng.normal(0, tau_pair / np.sqrt(2), nsim)[:, None]            # cell-type-level arm placement error in S units
        grid = np.linspace(S_lo, S_hi, R)
        Strue = np.stack([np.broadcast_to(grid, (nsim, n, R)), np.broadcast_to(grid, (nsim, n, R)) + eps[:, :, None]], -1)  # (nsim,n,R,2)
        Strue = Strue.reshape(nsim, n, 2 * R)
        g = np.concatenate([np.zeros(R), np.ones(R)])
        donor_m = rng.normal(0, sig_d, (nsim, n))
        a = rng.normal(0, 1, (nsim, n))[:, :, None] * 0  # donor intercept absorbed by free intercept
        y = beta * Strue + donor_m[:, :, None] * g + rng.normal(0, sig_e, Strue.shape)
        Sobs = Strue + rng.normal(0, sigS, Strue.shape)
        X = np.stack([np.ones_like(Sobs), Sobs, np.broadcast_to(g, Sobs.shape)], -1)   # (nsim,n,2R,3)
        XtX = np.einsum("abri,abrj->abij", X, X); Xty = np.einsum("abri,abr->abi", X, y)
        coef = np.linalg.solve(XtX, Xty[..., None])[..., 0]
        out.append(coef[..., 2])
    return out

def power_grid(mA, mB, n, deltas, alpha, kind):
    pw = []
    for dlt in deltas:
        if kind == "crossover":
            a = mA + dlt / 2; b = mB - dlt / 2
            se = np.sqrt(a.var(1, ddof=1) / n + b.var(1, ddof=1) / n)
            t = (a.mean(1) - b.mean(1)) / se
            tc = stats.t.ppf(1 - alpha / 2, 2 * n - 2)
        else:
            a = mA + dlt
            t = a.mean(1) / (a.std(1, ddof=1) / np.sqrt(n)); tc = stats.t.ppf(1 - alpha / 2, n - 1)
        pw.append(np.mean(np.abs(t) > tc))
    return np.array(pw)

def mde(mA, mB, n, alpha, kind, hi=6.0):
    grid = np.linspace(0, hi, 241)
    pw = power_grid(mA, mB, n, grid, alpha, kind)
    return float(grid[np.argmax(pw >= 0.8)]) if pw.max() >= 0.8 else None

k_mod = 34
beta_use = 0.78  # |mean| generic slope of random-gene module score on severity (compositional drift), measured
sig_e0 = res["sigma_w_random_by_k"][34]["mean"]
beta_rms = res["beta_random_by_k"][34]["rms"]
# donor-level heterogeneity: line spread of adjusted contrast minus fit noise of two single points (2*sig_e^2)
sd_line = res["modules"]["PSM"]["sd_adj_across_lines"]
sig_d_meas = float(np.sqrt(max(sd_line ** 2 - 2 * sig_e0 ** 2, 0)))
res["power_params"] = {"sigma_e_random_k34": sig_e0, "beta_rms_random_k34": beta_rms,
                       "sd_line_adj_PSM": sd_line, "sigma_d_true_from_PSM_line_spread": sig_d_meas,
                       "sigma_S_w": sigS, "lambda": lam}
scen = {  # sigma_d = donor x drug SD of the matched-severity offset. NOT identifiable at n=1: scenarios, labelled
    "d_floor(0.06=sigma_w, assumed)": dict(sig_e=sig_e0, sig_d=sig_e0),
    "d_mid(0.20, assumed)": dict(sig_e=sig_e0, sig_d=0.20),
    "d_high(0.60=line spread, confounded)": dict(sig_e=sig_e0, sig_d=sd_line),
}
sig_e10 = res["sigma_w_random_by_k"][10]["mean"]
scen["k10 module, d_mid(0.20)"] = dict(sig_e=sig_e10, sig_d=0.20)
R = 6
res["power"] = {}
rows = []
for sname, p in scen.items():
    for tau in (0.0, 0.05, 0.10):
        for n in (2, 3, 4, 6, 8, 12):
            mA, mB = fit_noise(n, R, p["sig_e"], p["sig_d"], beta_use, tau, sigS, nsim=1500)
            for kind, alpha in (("crossover", 0.05), ("crossover", 0.05 / 3), ("main", 0.05 / 3)):
                rows.append(dict(scenario=sname, tau=tau, n=n, test=kind, alpha=round(alpha, 4), mde_log2=mde(mA, mB, n, alpha, kind)))
pw = pd.DataFrame(rows); pw.to_csv(f"{OUT}/power_mde.csv", index=False)
res["power_table_file"] = "power_mde.csv"
json.dump(res, open(f"{OUT}/results.json", "w"), indent=1, default=float)
print(json.dumps({k: res[k] for k in ("sigma_w_inert_pair", "sigma_S_w", "sigma_w_random_by_k", "beta_random_by_k", "severity", "power_params", "injection_floor_existing_data")}, indent=1, default=float))
for m, v in res["modules"].items(): print(m, v)
print(pw.pivot_table(index=["scenario", "tau", "test", "alpha"], columns="n", values="mde_log2").to_string())
print("OUT", OUT)
