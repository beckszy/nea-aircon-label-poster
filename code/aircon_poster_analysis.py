"""
Air-conditioner energy label analysis for the NUS Statistics Poster Competition.

Poster: "Designing to the Line: Where Should a High Energy Efficiency Mark Sit for Singapore's
Air-Conditioners?"
Main question: how do manufacturers respond to NEA's 5-tick line, and where would a
High Energy Efficiency Mark separate multi-split models?

Confirmatory tests (Holm-corrected together)
  H1  Single-split models cluster just above the 5-tick line (weighted COP 5.50): exact binomial test.
  H2  Newer multi-split registrations (2024+) sit nearer the 5.50 floor: Fisher's exact test.
Exploratory / estimation (not in the Holm family)
  Brand breakdown of H2 (new brands, Midea, other established brands): groups chosen after seeing the data.
  P75 of multi-split weighted COP as a High Energy Efficiency Mark cut-off, and per-unit savings.
Workbook only
  T4  Near-floor multi-splits are lower at both full and part load (no "masking").
  T6  Capacity: clear 75th-percentile slope for single-splits; multi-split interval touches zero.

All headline numbers use unique hardware specs (duplicate specs removed); all registrations are
reported as a sensitivity check. Every bootstrap uses N_BOOT resamples and a fixed seed.

Input : raw NEA snapshot workbook (sheet "Raw Data"), extracted 24 Nov 2026.
Output: poster figures 1, 2a, 2b, 3a, 3b and 4 (PNG, 300 dpi) and a results workbook in ./poster_outputs/

Usage:
    python aircon_poster_analysis.py path/to/nea_aircon_raw_2026-11-24.xlsx
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import Patch
from scipy import stats
from scipy.optimize import linprog

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- settings
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("nea_aircon_raw_2026-11-24.xlsx")
OUT = Path(__file__).resolve().parent / "poster_outputs"
OUT.mkdir(exist_ok=True)

SNAPSHOT = pd.Timestamp("2026-11-24")
THRESHOLD = 5.50        # 5-tick weighted COP line; also the multi-split minimum since 1 Apr 2025
SINGLE_MIN = 4.86       # single-split minimum since 1 Apr 2025 (4-tick level)
NEAR_FLOOR = (5.50, 5.70)
NEW_SINCE = 2024        # "newer" = COR year 2024 or later; "older" = 2023 or earlier (all renewals)
TARIFF = 0.27           # S$/kWh used on NEA's air-con label (with 8 h/day use); NEA does not state the tariff year
GEF = 0.404417          # kg CO2/kWh, 2025 grid emission factor, EMA Singapore Energy Statistics, Table T2.3
CAP = 6.0               # kW, worked savings example
MARK = "Energy Label with High Energy Efficiency Mark"  # wording in NEA's 2026 consultation
N_BOOT = 5000           # used for every bootstrap in this script
SEED = 42
SPEC = ["Type", "Cooling_Capacity_kW", "Full_Load_COP", "Part_Load_COP", "Weighted_COP", "Annual_Energy_kWh"]
RAW_COLS = ["COR_Number", "Brand", "Model", "Type", "Green_Ticks", "Cooling_Capacity_kW", "Full_Load_COP",
            "Part_Load_COP", "Weighted_COP", "Annual_Energy_kWh", "Annual_Energy_Cost_SGD", "Date_of_Expiry"]

# T1 bunching design (single split)
BW, DEG, Z_L, Z_U = 0.05, 4, 5.25, 5.70   # excluded window [Z_L, Z_U) widened so missing ~= excess
SPEC_GRID = dict(bw=[0.025, 0.05], deg=[3, 4, 5, 6], zL=[5.45, 5.35, 5.30, 5.25], zU=[5.60, 5.65, 5.70])

BLUE, ORANGE = "#4e6319", "#d1b000"  # poster green and gold
INK, INK2, MUTED, GRID, AXIS, SURFACE, SHADE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff", "#e6e9d5"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "axes.titlesize": 16, "axes.titleweight": "bold",
    "axes.labelsize": 13, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 1,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.dpi": 300, "legend.frameon": False,
})
rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------- data
sheets = pd.ExcelFile(SRC).sheet_names
d = pd.read_excel(SRC, sheet_name="Raw Data" if "Raw Data" in sheets else "Clean Data")
missing = [c for c in RAW_COLS if c not in d.columns]
if missing:
    sys.exit(f"Input is missing columns: {missing}")
d = d[RAW_COLS].copy()
for c in ["Cooling_Capacity_kW", "Full_Load_COP", "Part_Load_COP", "Weighted_COP"]:
    d[c] = d[c].round(2)  # portal reports 2 dp
d["Date_of_Expiry"] = pd.to_datetime(d["Date_of_Expiry"], dayfirst=True)
d["Reg_Year"] = 2000 + d["COR_Number"].str.extract(r"AC(\d\d)")[0].astype(int)  # verify with NEA
d["Newer"] = d.Reg_Year >= NEW_SINCE
d["PL_FL_Ratio"] = d.Part_Load_COP / d.Full_Load_COP
d["Near_Floor"] = (d.Weighted_COP >= NEAR_FLOOR[0]) & (d.Weighted_COP < NEAR_FLOOR[1])
d["Duplicate_Spec"] = d.duplicated(SPEC, keep="first")
U = d[~d.Duplicate_Spec].copy()
PRIMARY, SENS = "Unique specs (headline)", "All registrations (sensitivity)"
SAMPLES = {PRIMARY: U, SENS: d}
single = lambda D: D[D.Type == "Single Split"]
multi = lambda D: D[D.Type == "Multi Split"]


# ---------------------------------------------------------------- helpers
def holm(p):
    items = sorted(p.items(), key=lambda kv: kv[1])
    out, run, m = {}, 0, len(items)
    for i, (k, v) in enumerate(items):
        run = max(run, min(1, (m - i) * v))
        out[k] = run
    return out


def boot(fn, df, cluster=None, n=N_BOOT):
    vals = []
    if cluster is None:
        for _ in range(n):
            vals.append(fn(df.iloc[rng.integers(0, len(df), len(df))]))
    else:
        groups = {k: g for k, g in df.groupby(cluster)}
        keys = list(groups)
        for _ in range(n):
            vals.append(fn(pd.concat([groups[k] for k in rng.choice(keys, len(keys))])))
    return np.array(vals)


def hodges_lehmann(a, b):
    return np.median(np.subtract.outer(a, b))


def quantreg(x, y, tau=0.75):
    n = len(y)
    X = np.c_[np.ones(n), x]
    cost = np.r_[0, 0, tau * np.ones(n), (1 - tau) * np.ones(n)]
    A = np.c_[X, np.eye(n), -np.eye(n)]
    bounds = [(None, None)] * 2 + [(0, None)] * (2 * n)
    return linprog(cost, A_eq=A, b_eq=y, bounds=bounds, method="highs").x[:2]


def leave_one_brand_out(D, fn):
    rows = [(b, int((D.Brand == b).sum()), fn(D[D.Brand != b])) for b in sorted(D.Brand.unique())]
    return pd.DataFrame(rows, columns=["Brand left out", "Models dropped", "Estimate"])


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return c - h, c + h


# ================================================================ T1 bunching at 5.50 (single split)
def bunch(c, bw=BW, deg=DEG, zL=Z_L, zU=Z_U, thr=THRESHOLD, lo=SINGLE_MIN, hi=6.35, full=False):
    """Polynomial counterfactual fitted outside [zL, zU) and outside the bin holding the 4.86
    minimum; bins aligned so 5.50 is always an edge. Returns excess above and missing below."""
    c = np.asarray(c) + 1e-9
    start = thr - bw * np.ceil((thr - lo) / bw - 1e-9)
    e = np.round(np.arange(start, hi + bw / 2, bw), 4)
    h, _ = np.histogram(c, e)
    L, R = e[:-1], e[1:]
    mid = (L + R) / 2
    ex = (L >= zL - 1e-9) & (L < zU - 1e-9)
    mn = (L <= lo + 1e-9) & (R > lo + 1e-9)
    fit = ~ex & ~mn
    cf = np.polyval(np.polyfit(mid[fit], h[fit], deg), mid)
    above, below = ex & (L >= thr - 1e-9), ex & (L < thr - 1e-9)
    B, M = (h - cf)[above].sum(), (cf - h)[below].sum()
    if full:
        return dict(B=B, M=M, edges=e, h=h, cf=cf, mn=mn, above=above, below=below, fit=fit)
    return B, M


t1_rows, t1_lobo = [], {}
for lab, D in SAMPLES.items():
    S = single(D)
    c = S.Weighted_COP.values
    B, M = bunch(c)
    bs = boot(lambda x: bunch(x.Weighted_COP.values)[0], S)
    bs_cl = boot(lambda x: bunch(x.Weighted_COP.values)[0], S, cluster="Brand")
    k_lo, k_hi = int(((c >= 5.40) & (c < 5.50)).sum()), int(((c >= 5.50) & (c < 5.60)).sum())
    t1_rows.append((lab, len(c), B, B / len(c), M, *np.quantile(bs, [.025, .975]), *np.quantile(bs_cl, [.025, .975]),
                    max((bs <= 0).mean(), 1 / N_BOOT), k_lo, k_hi,
                    stats.binomtest(k_hi, k_lo + k_hi, 0.5, alternative="greater").pvalue))
    t1_lobo[lab] = leave_one_brand_out(S, lambda x: bunch(x.Weighted_COP.values)[0])
T1 = pd.DataFrame(t1_rows, columns=["Sample", "n single split", "Excess models", "Excess share", "Missing below 5.50",
                                    "CI low", "CI high", "Brand-cluster CI low", "Brand-cluster CI high",
                                    f"Bootstrap p (floor {1 / N_BOOT:g})", "n in [5.40, 5.50)", "n in [5.50, 5.60)",
                                    "Binomial p"])
t1_window = pd.DataFrame([(lab, zL, zU, *bunch(single(D).Weighted_COP.values, zL=zL, zU=zU))
                          for lab, D in SAMPLES.items() for zU in SPEC_GRID["zU"] for zL in [5.45, 5.40, 5.35, 5.30, 5.25, 5.20]],
                         columns=["Sample", "Excluded from", "Excluded to", "Excess above", "Missing below"])
t1_window["Main window"] = (t1_window["Excluded from"] == Z_L) & (t1_window["Excluded to"] == Z_U)
spec = []
for lab, D in SAMPLES.items():
    c = single(D).Weighted_COP.values
    for bw in SPEC_GRID["bw"]:
        for deg in SPEC_GRID["deg"]:
            for zL in SPEC_GRID["zL"]:
                for zU in SPEC_GRID["zU"]:
                    B_, M_ = bunch(c, bw, deg, zL, zU)
                    spec.append((lab, bw, deg, zL, zU, B_, M_, B_ / len(c),
                                 bw == BW and deg == DEG and zL == Z_L and zU == Z_U))
spec = pd.DataFrame(spec, columns=["Sample", "Bin width", "Polynomial degree", "Excluded from", "Excluded to",
                                   "Excess models", "Missing models", "Excess share", "Main spec"])
placebo = pd.DataFrame([(t, *bunch(single(U).Weighted_COP.values, zL=t - (THRESHOLD - Z_L), zU=t + (Z_U - THRESHOLD), thr=t))
                        for t in [5.1, 5.2, 5.3, 5.4, 5.5, 5.7, 5.8, 5.9, 6.0]],
                       columns=["Cut-off tested", "Excess above", "Missing below"]).round(2)
placebo["Rank by excess"] = placebo["Excess above"].rank(ascending=False).astype(int)

# ================================================================ T2/T3 who is registering near the floor (multi split)
t23_rows, t23_groups = [], {}
for lab, D in SAMPLES.items():
    m = multi(D).copy()
    old_brands = set(m.loc[~m.Newer, "Brand"])
    m["Brand group"] = np.where(m.Brand == "Midea", "Midea",
                                np.where(m.Brand.isin(old_brands), "Other established brands",
                                         "Brands with no pre-2024 model"))
    g = m.groupby(["Brand group", "Newer"]).Near_Floor.agg(["sum", "size"]).reset_index()
    g["Period"] = np.where(g.Newer, f"Registered {NEW_SINCE}+", f"Registered before {NEW_SINCE} (renewals)")
    g["Near-floor share"] = g["sum"] / g["size"]
    t23_groups[lab] = (m, g.rename(columns={"sum": "Near floor", "size": "Models"}))
    overall = stats.fisher_exact([[m[~m.Newer].Near_Floor.sum(), (~m[~m.Newer].Near_Floor).sum()],
                                  [m[m.Newer].Near_Floor.sum(), (~m[m.Newer].Near_Floor).sum()]])
    est = m[m["Brand group"] == "Other established brands"]
    eo, en = est[~est.Newer].Near_Floor, est[est.Newer].Near_Floor
    est_f = stats.fisher_exact([[eo.sum(), (~eo).sum()], [en.sum(), (~en).sum()]])
    newer_nf = m[m.Newer & m.Near_Floor]
    by_grp = newer_nf["Brand group"].value_counts()
    p1, p0 = en.mean(), eo.mean()
    l1, u1 = wilson(int(en.sum()), len(en)); l0, u0 = wilson(int(eo.sum()), len(eo))
    est_diff = (p1 - p0, p1 - p0 - np.sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2), p1 - p0 + np.sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2))
    t23_rows.append((lab, (~m.Newer).sum(), m[~m.Newer].Near_Floor.mean(), m.Newer.sum(), m[m.Newer].Near_Floor.mean(),
                     overall.pvalue, len(newer_nf), int(by_grp.get("Brands with no pre-2024 model", 0)),
                     m.loc[m["Brand group"] == "Brands with no pre-2024 model", "Brand"].nunique(),
                     int(by_grp.get("Midea", 0)), int(by_grp.get("Other established brands", 0)),
                     f"{int(eo.sum())} of {len(eo)}", f"{int(en.sum())} of {len(en)}", est_f.pvalue, *est_diff))
T23 = pd.DataFrame(t23_rows, columns=["Sample", "n older", "Near-floor share older", "n newer", "Near-floor share newer",
                                      "Fisher p (older vs newer, all brands)", "Newer near-floor specs",
                                      "...from brands with no pre-2024 model", "Number of such brands", "...from Midea",
                                      "...from other established brands", "Established non-Midea: older near floor",
                                      "Established non-Midea: newer near floor", "Fisher p (established non-Midea)",
                                      "Established difference (newer - older)", "Newcombe CI low", "Newcombe CI high"])
t3_brand = t23_groups[PRIMARY][0].groupby(["Brand group", "Brand"]).agg(
    Models=("Model", "size"), Older=("Newer", lambda x: int((~x).sum())), Newer=("Newer", "sum"),
    Near_floor=("Near_Floor", "sum"), Median_COP=("Weighted_COP", "median")).reset_index()

# ================================================================ T4 full vs part load (supporting)
t4_rows = []
for lab, D in SAMPLES.items():
    m = multi(D)
    nf = m.Near_Floor.values
    a, b = m.PL_FL_Ratio.values[nf], m.PL_FL_Ratio.values[~nf]
    hl_bs = boot(lambda x: hodges_lehmann(x.PL_FL_Ratio.values[x.Near_Floor.values],
                                          x.PL_FL_Ratio.values[~x.Near_Floor.values]), m)
    t4_rows.append((lab, nf.sum(), (~nf).sum(),
                    m.Full_Load_COP[~nf].median() - m.Full_Load_COP[nf].median(),
                    m.Part_Load_COP[~nf].median() - m.Part_Load_COP[nf].median(),
                    np.median(a), np.median(b), hodges_lehmann(a, b), *np.quantile(hl_bs, [.025, .975]),
                    stats.mannwhitneyu(a, b, alternative="two-sided").pvalue))
T4 = pd.DataFrame(t4_rows, columns=["Sample", "n near floor", "n others", "Full-load COP gap (others - near)",
                                    "Part-load COP gap (others - near)", "Median PL/FL near floor", "Median PL/FL others",
                                    "Hodges-Lehmann diff", "CI low", "CI high", "Mann-Whitney p"])

# ================================================================ T5 cut-off and savings (multi split)
t5_rows, t5_lobo = [], {}
for lab, D in SAMPLES.items():
    m = multi(D)
    for q in [0.75, 0.85]:
        bs = boot(lambda x: np.quantile(x.Weighted_COP.values, q), m)
        bs_cl = boot(lambda x: np.quantile(x.Weighted_COP.values, q), m, cluster="Brand")
        t5_rows.append((lab, f"P{int(q * 100)}", np.quantile(m.Weighted_COP, q), *np.quantile(bs, [.025, .975]),
                        *np.quantile(bs_cl, [.025, .975]), len(m)))
    t5_lobo[lab] = leave_one_brand_out(m, lambda x: np.quantile(x.Weighted_COP.values, 0.75))
T5 = pd.DataFrame(t5_rows, columns=["Sample", "Percentile", "Weighted COP", "CI low", "CI high",
                                    "Brand-cluster CI low", "Brand-cluster CI high", "n registered models"])
mU = multi(U)
k_label = float((mU.Annual_Energy_kWh * mU.Weighted_COP / mU.Cooling_Capacity_kW).median())
pU = T5[T5.Sample == PRIMARY].set_index("Percentile")["Weighted COP"]
P75, P85 = float(pU["P75"]), float(pU["P85"])
P25 = float(np.quantile(mU.Weighted_COP, 0.25))
sav = []
for lo_lab, lo in [("5-tick floor", THRESHOLD), ("P25", P25)]:
    for hi_lab, hi in [("P75", P75), ("P85", P85)]:
        kwh = CAP * k_label / lo - CAP * k_label / hi
        sav.append((f"{lo_lab} ({lo:.3f})", f"{hi_lab} ({hi:.3f})", CAP, CAP * k_label / lo, kwh, 100 * (1 - lo / hi),
                    kwh * TARIFF, kwh * TARIFF * 10, kwh * GEF, kwh * GEF * 10 / 1000))
savings = pd.DataFrame(sav, columns=["From", "To", "Capacity kW", "Label kWh/yr at 'From'", "kWh saved/yr", "% saved",
                                     "S$ saved/yr", "S$ saved/10 yr", "kg CO2 saved/yr", "t CO2 saved/10 yr"]).round(2)
assumptions = pd.DataFrame([
    ("Usage basis", "NEA air-con label: 8 hours' use a day (plus 16 hours standby) at 27 cents/kWh"),
    ("Label energy factor k = median(kWh x weighted COP / kW), unique multi-split specs", round(k_label, 1)),
    ("k as hours a day at full rated capacity", round(k_label / 365, 2)),
    ("Why about 6 h, not 8", "NEA's 8 hours are mostly part-load running; its own kWh figures fit about 3 h/day at full "
                             "load plus 5.5 h/day at half load. k is read from NEA's kWh, not assumed."),
    ("Tariff", f"S${TARIFF}/kWh, as printed on NEA's label; NEA does not state the tariff year"),
    ("Grid emission factor", f"{GEF:.4f} kg CO2/kWh (2025) - EMA, Singapore Energy Statistics, Table T2.3"),
    ("Scope", "Per unit at label conditions; operational electricity only. Percentiles are of registered models, "
              "not units sold."),
], columns=["Item", "Value"])

# ================================================================ T6 capacity (supporting)
t6_rows, qr_fit = [], {}
for typ in ["Single Split", "Multi Split"]:
    for lab, D in SAMPLES.items():
        s = D[D.Type == typ]
        x, y = s.Cooling_Capacity_kW.values, s.Weighted_COP.values
        b = quantreg(x, y)
        bs = np.array([quantreg(x[i], y[i])[1] for i in (rng.integers(0, len(y), len(y)) for _ in range(N_BOOT))])
        lo_, hi_ = np.quantile(bs, [.025, .975])
        t6_rows.append((typ, lab, len(y), b[0], b[1], lo_, hi_,
                        max(min(1, 2 * min((bs >= 0).mean(), (bs <= 0).mean())), 2 / N_BOOT),
                        b[0] + 3 * b[1], b[0] + 8 * b[1]))
        qr_fit[(typ, lab)] = b
T6 = pd.DataFrame(t6_rows, columns=["Type", "Sample", "n", "Intercept", "Slope per kW", "Slope CI low", "Slope CI high",
                                    "Bootstrap p (two-sided)", "P75 COP at 3 kW", "P75 COP at 8 kW"])

# ================================================================ summary
t1, t1s = T1.iloc[0], T1.iloc[1]
t23, t23s = T23.iloc[0], T23.iloc[1]
t4 = T4.iloc[0]
t5, t5s = T5[(T5.Sample == PRIMARY) & (T5.Percentile == "P75")].iloc[0], T5[(T5.Sample == SENS) & (T5.Percentile == "P75")].iloc[0]
t6s = T6[(T6.Type == "Single Split") & (T6.Sample == PRIMARY)].iloc[0]
t6m = T6[(T6.Type == "Multi Split") & (T6.Sample == PRIMARY)].iloc[0]
s0 = savings.iloc[0]
lo_rng = lambda t: f"{t.Estimate.min():.3g} to {t.Estimate.max():.3g}"
spec_p = spec[spec.Sample == PRIMARY]
w_lo, w_hi = wilson(int(t1["n in [5.50, 5.60)"]), int(t1["n in [5.40, 5.50)"] + t1["n in [5.50, 5.60)"]))
pv = {"H1": t1["Binomial p"], "H2": t23["Fisher p (older vs newer, all brands)"]}
adj = holm(pv)
summary = pd.DataFrame([
    ("H1", "Poster, confirmatory", "Do single-split models cluster just above the 5-tick line?",
     f"{t1['n in [5.50, 5.60)']} of {t1['n in [5.40, 5.50)'] + t1['n in [5.50, 5.60)']} specs in COP 5.40-5.59 sit at "
     f"5.50-5.59; excess above 5.50 = {t1['Excess models']:.1f} specs ({t1['Excess share']:.0%} of {t1['n single split']}), "
     f"{t1['Missing below 5.50']:.1f} missing below",
     f"share {w_lo:.2f}-{w_hi:.2f} (Wilson); excess {t1['CI low']:.1f} to {t1['CI high']:.1f} (bootstrap)",
     pv["H1"], adj["H1"],
     f"Exact binomial test, one-sided. Window [{Z_L:.2f}, {Z_U:.2f}). Brand-cluster excess CI "
     f"{t1['Brand-cluster CI low']:.1f} to {t1['Brand-cluster CI high']:.1f}. Positive in "
     f"{(spec_p['Excess models'] > 0).sum()}/{len(spec_p)} specifications; leave-one-brand-out {lo_rng(t1_lobo[PRIMARY])} "
     f"specs. All registrations: {t1s['Excess models']:.1f}."),
    ("H2", "Poster, confirmatory", "Do newer multi-split registrations sit nearer the floor?",
     f"Near-floor share {t23['Near-floor share older']:.0%} of {t23['n older']} older vs "
     f"{t23['Near-floor share newer']:.0%} of {t23['n newer']} newer unique specs",
     "-", pv["H2"], adj["H2"],
     f"Fisher's exact test. Older = registered before {NEW_SINCE}; all are renewals, so read as newer registrations "
     f"concentrating near the floor, not a trend over time."),
    ("Brand breakdown", "Poster, exploratory", "Who registers the newer near-floor specs?",
     f"Of {t23['Newer near-floor specs']} newer near-floor specs, {t23['...from brands with no pre-2024 model']} come from "
     f"{t23['Number of such brands']} brands with no pre-2024 model still registered and {t23['...from Midea']} from Midea. "
     f"Other established brands: {t23['Established non-Midea: newer near floor']} newer vs "
     f"{t23['Established non-Midea: older near floor']} older",
     f"difference {100 * t23['Established difference (newer - older)']:+.1f} points "
     f"({100 * t23['Newcombe CI low']:+.0f} to {100 * t23['Newcombe CI high']:+.0f}, Newcombe)",
     t23["Fisher p (established non-Midea)"], np.nan,
     "Groups chosen after seeing the data, so not in the Holm family. Verdict: no evidence of drift among established "
     "brands; the interval is too wide to rule a drift out."),
    ("High Energy Efficiency Mark", "Poster, estimation", f"Where would the '{MARK}' sit for multi-splits?",
     f"P75 = COP {P75:.3f} of {int(t5['n registered models'])} registered unique multi-split specs (not units sold)",
     f"{t5['CI low']:.3f} to {t5['CI high']:.3f}", np.nan, np.nan,
     f"Brand-cluster CI {t5['Brand-cluster CI low']:.3f} to {t5['Brand-cluster CI high']:.3f}; leave-one-brand-out "
     f"{lo_rng(t5_lobo[PRIMARY])}; all registrations {t5s['Weighted COP']:.3f}. No clear capacity trend (see T6). "
     f"{CAP:.0f} kW unit, 5.50 -> P75: {s0['kWh saved/yr']:.0f} kWh/yr ({s0['% saved']:.1f}%), S${s0['S$ saved/yr']:.0f}/yr, "
     f"{s0['kg CO2 saved/yr']:.0f} kg CO2/yr."),
    ("T4", "Workbook only", "Do near-floor multi-splits mask weak full-load performance?",
     f"No. Lower at both full load ({t4['Full-load COP gap (others - near)']:.2f}) and part load "
     f"({t4['Part-load COP gap (others - near)']:.2f}); part-load/full-load ratio {t4['Median PL/FL near floor']:.3f} vs "
     f"{t4['Median PL/FL others']:.3f}, i.e. lower near the floor",
     f"HL {t4['CI low']:+.3f} to {t4['CI high']:+.3f}", t4["Mann-Whitney p"], np.nan, "Masking claim dropped."),
    ("T6", "Workbook only", "Does the 75th-percentile COP fall with capacity?",
     f"Single split {t6s['Slope per kW']:+.3f}/kW; multi split {t6m['Slope per kW']:+.3f}/kW",
     f"single {t6s['Slope CI low']:+.3f} to {t6s['Slope CI high']:+.3f}; multi {t6m['Slope CI low']:+.3f} to "
     f"{t6m['Slope CI high']:+.3f}", t6s["Bootstrap p (two-sided)"], np.nan,
     f"Clear for single-splits only; for multi-splits the interval touches zero (p {t6m['Bootstrap p (two-sided)']:.3f}): "
     f"no clear capacity trend."),
], columns=["Analysis", "Role", "Question", "Effect (unique specs)", "95% CI", "p (raw)", "p (Holm, H1 + H2)", "Notes"])


# ================================================================ figures
def finish(fig, name, note=None):
    if note:
        fig.text(0.01, -0.03, note, fontsize=10, color=MUTED, ha="left", va="top")
    fig.savefig(OUT / name, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# Poster Fig 1 - T1 bunching
r = bunch(single(U).Weighted_COP.values, full=True)
e, h, cf = r["edges"], r["h"], r["cf"]
mid = (e[:-1] + e[1:]) / 2
top = h.max()
fig, ax = plt.subplots(figsize=(10.5, 5.8))
ax.axvspan(Z_L, Z_U, color=SHADE, zorder=0, lw=0)
ax.axvspan(e[:-1][r["mn"]][0], e[1:][r["mn"]][0], color=SHADE, zorder=0, lw=0)
ax.bar(mid, h, width=BW * 0.9, color=np.where(r["above"], ORANGE, BLUE), zorder=2)
xs = np.linspace(e[0], e[-1], 400)
p_fit = np.polyfit(mid[r["fit"]], h[r["fit"]], DEG)
ax.plot(xs, np.clip(np.polyval(p_fit, xs), 0, None), color=INK, lw=2, ls="--", zorder=3)
ax.fill_between(mid[r["below"]], h[r["below"]], cf[r["below"]], step="mid", where=cf[r["below"]] > h[r["below"]],
                color=BLUE, alpha=0.18, lw=0, zorder=1)
ax.axvline(THRESHOLD, color=INK2, lw=1.5, zorder=4)
ax.text(THRESHOLD + 0.215, top * 0.98, f"+{t1['Excess models']:.0f} specs above the line\n"
        f"({t1['Excess share']:.0%} of single-split specs)\n{t1['n in [5.40, 5.50)']} just below vs "
        f"{t1['n in [5.50, 5.60)']} just above", color=INK, fontsize=11.5, va="top", fontweight="bold")
ax.text(Z_L + 0.01, top * 0.55, f"{t1['Missing below 5.50']:.0f} 'missing'\nbelow", color=INK2, fontsize=10.5, va="top")
ax.text(THRESHOLD - 0.012, top * 1.12, "5-tick line 5.50", color=INK2, fontsize=11, ha="right", va="top")
ax.text(e[1:][r["mn"]][0] + 0.01, top * 1.12, "4.86 minimum\n(excluded)", color=INK2, fontsize=9.5, va="top")
ax.legend(handles=[plt.Line2D([], [], color=INK, lw=2, ls="--", label="Expected without the 5-tick line (fitted)"),
                   Patch(color=SHADE, label="Excluded from the fit")],
          loc="upper right", fontsize=10.5, bbox_to_anchor=(1, 0.66))
ax.set_ylim(0, top * 1.15)
ax.set_xlabel("Weighted COP (higher = more efficient)")
ax.set_ylabel("Single-split models (unique specs)")
ax.set_title("Single-split models pile up just above the 5-tick line", loc="left")
finish(fig, "figure2a_bunching.png",
       f"n = {t1['n single split']} unique single-split specs, 0.05 bins. Excess {t1['Excess models']:.1f} specs "
       f"(95% CI {t1['CI low']:.1f} to {t1['CI high']:.1f}); {t1['Missing below 5.50']:.1f} missing below 5.50. "
       f"Count {t1['n in [5.40, 5.50)']} vs {t1['n in [5.50, 5.60)']}: binomial p = {t1['Binomial p']:.1e}.\n"
       f"Degree-{DEG} polynomial fitted outside [{Z_L:.2f}, {Z_U:.2f}) and the 4.86 minimum bin (Kleven 2016). "
       f"Source: NEA, 24 Nov 2026.")

# Poster Fig 2 - T2/T3 who is registering near the floor
m2, g2 = t23_groups[PRIMARY]
order = ["Brands with no pre-2024 model", "Midea", "Other established brands"]
periods = [(False, f"Before {NEW_SINCE} (renewals)", BLUE), (True, f"{NEW_SINCE} or later", ORANGE)]
fig, ax = plt.subplots(figsize=(10, 5.8))
w = 0.36
for j, (newer, plab, col) in enumerate(periods):
    for i, grp in enumerate(order):
        row = g2[(g2["Brand group"] == grp) & (g2.Newer == newer)]
        x = i + (j - 0.5) * w
        if row.empty:
            ax.text(x, 0.015, "none", ha="center", va="bottom", fontsize=10.5, color=MUTED)
            continue
        k, n = int(row["Near floor"].iloc[0]), int(row["Models"].iloc[0])
        lo, hi = wilson(k, n)
        ax.bar(x, k / n, width=w * 0.92, color=col, label=plab if i == 2 else None, zorder=2)
        ax.errorbar(x, k / n, yerr=[[k / n - lo], [hi - k / n]], color=INK2, lw=1.2, capsize=4, zorder=3)
        ax.text(x, hi + 0.02, f"{k} of {n}", ha="center", va="bottom", fontsize=11, color=INK, fontweight="bold")
ax.set_xticks(range(3), ["Brands with no\npre-2024 model", "Midea", "Other established\nbrands"])
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
ax.set_ylim(0, 1.05)
ax.set_xlim(-0.6, 2.6)
ax.set_ylabel("Share of multi-split specs with COP 5.50-5.69")
ax.set_title("Near-floor multi-splits come from new brands and Midea", loc="left")
ax.legend(loc="upper right", fontsize=11, title="Registered", title_fontsize=11)
finish(fig, "figure2b_who_registers_near_floor.png",
       f"Unique multi-split specs. Of {t23['Newer near-floor specs']} near-floor specs registered {NEW_SINCE} or later, "
       f"{t23['...from brands with no pre-2024 model']} come from {t23['Number of such brands']} brands with no earlier model "
       f"and {t23['...from Midea']} from Midea.\nOther established brands: {t23['Established non-Midea: newer near floor']} newer "
       f"vs {t23['Established non-Midea: older near floor']} older (Fisher p = {t23['Fisher p (established non-Midea)']:.2f}). "
       f"Error bars: 95% Wilson CI. Pre-{NEW_SINCE} records are renewals.\nRegistration year from the COR number. "
       f"Source: NEA, 24 Nov 2026.")

# Poster Fig 3 - T5 cut-off + savings
fig, ax = plt.subplots(figsize=(10, 6))
x, y = mU.Cooling_Capacity_kW.values, mU.Weighted_COP.values
above = y >= P75
ax.scatter(x[~above], y[~above], s=38, color=BLUE, alpha=0.85, edgecolor="white", lw=0.7, zorder=3,
           label="Multi-split specs below the cut-off")
ax.scatter(x[above], y[above], s=38, color=ORANGE, edgecolor="white", lw=0.7, zorder=3,
           label="Would carry the High Energy Efficiency Mark")
ax.axhline(P75, color=INK, lw=1.5, ls="--", zorder=2)
ax.axhspan(t5["CI low"], t5["CI high"], color=SHADE, zorder=0, lw=0)
ax.text(x.max(), P75 + 0.012, f"Top-quarter cut-off {P75:.3f}\n(95% CI {t5['CI low']:.2f}-{t5['CI high']:.2f})",
        color=INK, fontsize=10.5, ha="right", va="bottom")
ax.axhline(THRESHOLD, color=INK2, lw=1.2, ls=":", zorder=2)
ax.text(x.max(), THRESHOLD + 0.015, "5-tick floor 5.50", color=INK2, fontsize=10.5, ha="right", va="bottom")
box = (f"What the mark is worth\n"
       f"A {CAP:.0f} kW multi-split at COP {P75:.3f} instead of 5.50:\n"
       f"  {s0['kWh saved/yr']:.0f} kWh less a year ({s0['% saved']:.1f}%)\n"
       f"  S\\${s0['S$ saved/yr']:.0f} a year, S\\${s0['S$ saved/10 yr']:.0f} over 10 years\n"
       f"  {s0['kg CO2 saved/yr']:.0f} kg CO2 a year\n"
       f"NEA label basis: 8 h/day, S\\${TARIFF:.2f}/kWh;\nEMA 2025 grid factor {GEF:.4f} kg/kWh")
ax.text(0.985, 0.97, box, transform=ax.transAxes, ha="right", va="top", multialignment="left", fontsize=10,
        color=INK, linespacing=1.4, bbox=dict(boxstyle="round,pad=0.6", fc=SHADE, ec=AXIS))
ax.set_xlabel("Cooling capacity (kW)")
ax.set_ylabel("Weighted COP")
ax.set_ylim(THRESHOLD - 0.08, max(y.max(), P75) + 0.5)
ax.set_title(f"A top-quarter High Energy Efficiency Mark would start at COP {P75:.3f}", loc="left", fontsize=15)
ax.legend(loc="upper left", fontsize=10)
finish(fig, "figure3a_high_energy_efficiency_mark.png",
       f"P75 of {len(mU)} registered unique multi-split specs (registered models, not units sold); brand-cluster CI "
       f"{t5['Brand-cluster CI low']:.3f} to {t5['Brand-cluster CI high']:.3f}.\nNo clear capacity trend for multi-splits "
       f"(75th-percentile slope {t6m['Slope per kW']:+.3f}/kW, 95% CI {t6m['Slope CI low']:+.3f} to {t6m['Slope CI high']:+.3f}). "
       f"Savings use NEA's label kWh\n(capacity x {k_label:.0f} / weighted COP). "
       f"'{MARK}': NEA 2026 consultation. Grid factor: EMA Singapore Energy Statistics, Table T2.3.")

# Descriptive figure - weighted COP by group (unique specs)
groups = [("Single split\n4-tick", U[(U.Type == "Single Split") & (U.Green_Ticks == 4)], BLUE),
          ("Single split\n5-tick", U[(U.Type == "Single Split") & (U.Green_Ticks == 5)], BLUE),
          ("Multi split\n5-tick", multi(U), ORANGE)]
jit = np.random.default_rng(1)
fig, ax = plt.subplots(figsize=(10, 5.6))
bp = ax.boxplot([g.Weighted_COP for _, g, _ in groups], positions=range(3), widths=0.5, showfliers=False,
                patch_artist=True, medianprops=dict(color=INK, lw=2), whiskerprops=dict(color=INK2),
                capprops=dict(color=INK2))
for p, (_, _, col) in zip(bp["boxes"], groups):
    p.set_facecolor(col); p.set_alpha(0.25); p.set_edgecolor(col)
for i, (_, g, col) in enumerate(groups):
    ax.scatter(i + jit.uniform(-0.17, 0.17, len(g)), g.Weighted_COP, s=18, color=col, edgecolor="white", lw=0.5, zorder=3)
    ax.text(i + 0.3, g.Weighted_COP.median(), f"median {g.Weighted_COP.median():.2f}\nn = {len(g)}", fontsize=10.5,
            color=INK, va="center")
ax.axhline(THRESHOLD, color=INK2, lw=1.2, ls="--")
ax.text(0.5, THRESHOLD + 0.015, "5-tick line 5.50", color=INK2, fontsize=10.5, ha="center", va="bottom")
ax.axhline(SINGLE_MIN, color=MUTED, lw=1, ls=":")
ax.text(2.62, SINGLE_MIN + 0.01, "single-split minimum 4.86", color=INK2, fontsize=10.5, ha="right", va="bottom")
ax.set_xticks(range(3), [g[0] for g in groups]); ax.set_xlim(-0.5, 2.7)
ax.set_ylabel("Weighted COP")
ax.set_title("Every group is cut off at a legal minimum and skews upward", loc="left")
finish(fig, "figure1_cop_by_group.png",
       f"Unique specs (n = {len(U)}). Boxes: median and IQR; whiskers: 1.5 x IQR. Source: NEA, 24 Nov 2026.")

# Assumption check - residuals of the bunching counterfactual fit
res = h - cf
fig, ax = plt.subplots(figsize=(8, 4))
ax.axvspan(Z_L, Z_U, color=SHADE, lw=0)
ax.axhline(0, color=INK2, lw=1)
ax.axvline(THRESHOLD, color=INK2, lw=1, ls="--")
ax.scatter(mid[r["fit"]], res[r["fit"]], s=40, color=BLUE, zorder=3, label="Bins used in the fit")
excl = ~r["fit"] & ~r["mn"]
ax.scatter(mid[excl], res[excl], s=40, facecolor="white", edgecolor=ORANGE, lw=1.5, zorder=3,
           label="Excluded window (not fitted)")
ax.set_xlabel("Weighted COP (bin centre)")
ax.set_ylabel("Observed - fitted (specs)")
ax.set_title("Fit residuals outside the window scatter around zero", loc="left", fontsize=14)
ax.legend(loc="upper right", fontsize=10)
finish(fig, "figure3b_bunching_residuals.png", f"Degree-{DEG} polynomial, {BW} bins, unique single-split specs; 4.86 bin excluded.")

# Appendix - specification curve
sp = spec_p.sort_values("Excess share").reset_index(drop=True)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.8), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1], hspace=0.08))
a1.scatter(sp.index, sp["Excess share"], s=22, color=np.where(sp["Main spec"], ORANGE, BLUE), zorder=3)
a1.axhline(0, color=INK2, lw=1)
a1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
a1.set_ylabel("Excess, share of models")
a1.set_title(f"Excess above 5.50 is positive in {(sp['Excess models'] > 0).sum()} of {len(sp)} specifications",
             loc="left", fontsize=14)
labels, yi = [], 0
for name, col, vals in [("Bin width", "Bin width", SPEC_GRID["bw"]), ("Degree", "Polynomial degree", SPEC_GRID["deg"]),
                        ("Window from", "Excluded from", SPEC_GRID["zL"]), ("Window to", "Excluded to", SPEC_GRID["zU"])]:
    for v in vals:
        hit = sp.index[sp[col] == v]
        a2.scatter(hit, np.full(len(hit), yi), s=8, color=np.where(sp.loc[hit, "Main spec"], ORANGE, INK2), marker="|")
        labels.append(f"{name} {v:g}")
        yi += 1
a2.set_yticks(range(len(labels)), labels, fontsize=9)
a2.invert_yaxis()
a2.grid(axis="x", visible=False)
a2.set_xlabel("Specification (sorted by estimate); gold = main specification")
finish(fig, "figure4_specification_curve.png", "Unique single-split specs. Bins aligned so 5.50 is always a bin edge; "
                                       "the 4.86 minimum bin is always excluded from the fit.")

# ================================================================ workbook
nt = lambda D, typ, t: D[(D.Type == typ) & (D.Green_Ticks == t)]
data_checks = pd.DataFrame([
    ("Records / unique specs", f"{len(d)} / {len(U)}"),
    ("Unique multi / single split", f"{len(multi(U))} / {len(single(U))}"),
    (f"Expiry before snapshot ({SNAPSHOT:%d %b %Y})", int((d.Date_of_Expiry < SNAPSHOT).sum())),
    ("Max |0.4*FL + 0.6*PL - Weighted COP|", round(float((0.4 * d.Full_Load_COP + 0.6 * d.Part_Load_COP - d.Weighted_COP).abs().max()), 4)),
    ("Multi split below 5.50 or not 5-tick", int(((multi(d).Weighted_COP < THRESHOLD) | (multi(d).Green_Ticks != 5)).sum())),
    ("5-tick single splits with full-load COP < 4.86",
     f"{int((nt(d, 'Single Split', 5).Full_Load_COP < 4.86).sum())} of {len(nt(d, 'Single Split', 5))} - so full load "
     "does not decide 5 ticks"),
    ("4-tick single splits with weighted COP >= 5.50",
     f"{int((nt(d, 'Single Split', 4).Weighted_COP >= THRESHOLD).sum())} - likely the standby-power limit "
     "(not in the portal data); check NEA's current criteria"),
    ("Spot-check against a fresh portal export", "TO DO before printing"),
], columns=["Check", "Value"])
tick_issues = d[(d.Type == "Single Split") & (d.Green_Ticks == 4) & (d.Weighted_COP >= THRESHOLD)][
    ["COR_Number", "Brand", "Model", "Green_Ticks", "Cooling_Capacity_kW", "Full_Load_COP", "Part_Load_COP", "Weighted_COP", "Reg_Year"]]
readme = pd.DataFrame({"Item": [
    "Question", "Source", "Headline sample", "Bootstrap", "Poster", "Workbook only", "Multiple testing", "Wording",
    "Grid factor", "Open items"], "Detail": [
    "How do manufacturers respond to the 5-tick line, and where would a High Energy Efficiency Mark separate multi-split models?",
    f"{SRC.name}: NEA Energy Labelling Scheme product search, currently valid registrations, 24 Nov 2026",
    f"Unique hardware specs ({len(U)}); all {len(d)} registrations as a sensitivity check",
    f"{N_BOOT} resamples for every bootstrap, seed {SEED}; brand-cluster and leave-one-brand-out checks on H1 and P75",
    "Fig 1 COP by group; Fig 2a H1 bunching; Fig 2b H2 brand breakdown; Fig 3a High Energy Efficiency Mark and savings; "
    "Fig 3b fit residuals; Fig 4 specification curve",
    "T4 full vs part load (no masking), T6 capacity (single-split slope only)",
    "Holm across the two confirmatory tests, H1 and H2; the brand breakdown is exploratory",
    f"Use the consultation's wording: '{MARK}'",
    "0.4044 kg CO2/kWh (2025), EMA Singapore Energy Statistics, Table T2.3",
    "Spot-check records against a fresh portal export; confirm NEA's current 5-tick criteria (standby power); "
    "confirm the COR year reading with NEA"]})

with pd.ExcelWriter(OUT / "aircon_poster_results.xlsx", engine="openpyxl") as xw:
    readme.to_excel(xw, sheet_name="Read Me", index=False)
    summary.to_excel(xw, sheet_name="Summary", index=False)
    data_checks.to_excel(xw, sheet_name="Data checks", index=False)
    tick_issues.to_excel(xw, sheet_name="4-tick above 5.50", index=False)
    T1.to_excel(xw, sheet_name="T1 Bunching", index=False)
    t1_window.to_excel(xw, sheet_name="T1 Window", index=False)
    spec.to_excel(xw, sheet_name="T1 Spec curve", index=False)
    placebo.to_excel(xw, sheet_name="T1 Placebo", index=False)
    pd.concat([t.assign(Sample=k) for k, t in t1_lobo.items()]).rename(columns={"Estimate": "Excess models"}
                                                                       ).to_excel(xw, sheet_name="T1 Leave one brand out", index=False)
    T23.to_excel(xw, sheet_name="T2 T3 Summary", index=False)
    t23_groups[PRIMARY][1].drop(columns="Newer").to_excel(xw, sheet_name="T2 T3 By group", index=False)
    t3_brand.to_excel(xw, sheet_name="T3 By brand", index=False)
    T5.to_excel(xw, sheet_name="T5 Cut-off", index=False)
    pd.concat([t.assign(Sample=k) for k, t in t5_lobo.items()]).rename(columns={"Estimate": "P75"}
                                                                       ).to_excel(xw, sheet_name="T5 Leave one brand out", index=False)
    savings.to_excel(xw, sheet_name="T5 Savings", index=False)
    assumptions.to_excel(xw, sheet_name="T5 Assumptions", index=False)
    T4.to_excel(xw, sheet_name="T4 Full vs part load", index=False)
    T6.to_excel(xw, sheet_name="T6 Capacity", index=False)
    d.to_excel(xw, sheet_name="Data used", index=False)
    for ws in xw.book.worksheets:
        for col in ws.columns:
            width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 70)
            for c in col:
                if isinstance(c.value, float):
                    c.number_format = "0.0000" if abs(c.value) < 1 else "0.000"

for _, row in summary.iterrows():
    print(f"\n[{row.Analysis}, {row.Role}] {row.Question}\n  {row['Effect (unique specs)']}\n  CI: {row['95% CI']}   "
          f"p={row['p (raw)']:.4g}  Holm={row['p (Holm, H1 + H2)']:.4g}\n  {row.Notes}")
print(f"\nOutputs written to {OUT}")
