"""Independent check of Table IV and the stress-test statistics from the released case-level files only.
Needs pandas, numpy, scipy. No simulator, no models. Usage: python sens_verify.py [folder with the CSVs]
  results/sensitivity_records.csv     one row per scenario x case x evidence condition x system (4 x 400 x 5 x 4 = 32,000 rows)
  results/sensitivity_case_level.csv  one row per scenario x case: regret of each system averaged over the five conditions
Recomputes: mean regret, material recall, false-alarm rate, action frequency (pooled over records), ranking by mean regret,
paired Wilcoxon signed-rank E vs A/B/H on case-level regret (zero differences dropped) with Holm over the three
comparisons, 10,000-draw case bootstrap 95% interval (seed 0), and the cases where E beat or lost to never acting.
Compares every value with results/table_sensitivity*.csv and prints PASS or the mismatches."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results"
R = pd.read_csv(RES / "sensitivity_records.csv"); CL = pd.read_csv(RES / "sensitivity_case_level.csv")
T = pd.read_csv(RES / "table_sensitivity.csv"); K = pd.read_csv(RES / "table_sensitivity_ranks.csv").set_index("scenario")
bad = []
def chk(name, a, b, tol=1e-6):
    if not np.isclose(a, b, rtol=tol, atol=tol):
        bad.append(f"{name}: recomputed {a} vs reported {b}")
for r in T.itertuples():
    d = R[(R.scenario == r.scenario) & (R.system == r.system)]
    chk(f"{r.scenario}/{r.system} mean_regret", d.regret.mean(), r.mean_regret)
    chk(f"{r.scenario}/{r.system} recall", d[d.true_material].pred_material.mean(), r.material_recall)
    chk(f"{r.scenario}/{r.system} false_alarm", d[~d.true_material].pred_material.mean(), r.false_alarm)
    chk(f"{r.scenario}/{r.system} action_freq", d.acts.mean(), r.action_freq)
    chk(f"{r.scenario} n_material", CL[CL.scenario == r.scenario].true_material.sum(), r.n_material)
for sc, c in CL.groupby("scenario"):
    order = c[["A_rule", "B_ml", "E_proposed", "H_hold"]].mean().sort_values()
    if " < ".join(order.index) != K.loc[sc, "ranking"]:
        bad.append(f"{sc} ranking")
    ps = {}
    for o in ("A_rule", "B_ml", "H_hold"):
        x = (c.E_proposed - c[o]).values
        chk(f"{sc} E-{o}", x.mean(), K.loc[sc, f"E_minus_{o}"])
        rng = np.random.default_rng(0)
        bs = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(10000)])
        chk(f"{sc} CI lo E-{o}", np.percentile(bs, 2.5), K.loc[sc, f"ci_lo_E_{o}"]); chk(f"{sc} CI hi E-{o}", np.percentile(bs, 97.5), K.loc[sc, f"ci_hi_E_{o}"])
        nz = x[x != 0]; ps[o] = wilcoxon(nz).pvalue if len(nz) else 1.0
    run = 0.0
    for i, (o, p) in enumerate(sorted(ps.items(), key=lambda t: t[1])):
        run = max(run, min(1.0, (3 - i) * p)); chk(f"{sc} Holm p E-{o}", run, K.loc[sc, f"p_holm_E_{o}"])
    dh = c.E_proposed - c.H_hold
    chk(f"{sc} saves", (dh < 0).sum(), K.loc[sc, "n_cases_E_saves_vs_H"]); chk(f"{sc} loses", (dh > 0).sum(), K.loc[sc, "n_cases_E_loses_vs_H"])
    if sc == "sensC":
        print("Scenario C, cases where E and never-act differ (E minus H, CU):")
        print(c.assign(d=dh)[dh != 0].sort_values("d")[["case_id", "true_material", "d"]].round(0).to_string(index=False))
print("PASS" if not bad else "FAIL\n" + "\n".join(bad))
sys.exit(1 if bad else 0)
