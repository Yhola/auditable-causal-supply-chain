"""Final tables, statistics and figures from executed outputs only. Writes results/*.csv|json and figures/*.png."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import stats as ST
import evaluate as EV
from run_benchmark import read_recs

RES = ROOT / "results"; FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
MAIN = ["A_rule", "B_ml", "E_proposed", "H_hold"]
ABL = ["E_proposed", "E_no_causal", "E_no_audit", "E_no_retrieval", "E_no_optimiser", "E_no_verify", "E_no_abstention"]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})


def add_hold(ts):
    h = ts[ts.system == "E_proposed"].copy()
    h["system"] = "H_hold"; h["pred_class"] = "none"; h["pred_material"] = False; h["action"] = "hold"; h["acts"] = False
    h["cost"] = h.hold_cost; h["regret"] = h.hold_cost - h.best_cost; h["realised_regret"] = h.regret
    h["correct"] = h.regret <= EV.CORRECT_REGRET; h["decision"] = "AUTONOMOUS"; h["aff_f1"] = np.where(h.true_material, 0.0, 1.0)
    h["effect_pred"] = 0.0; h["effect_abs_err"] = h.effect_true.abs()
    return pd.concat([ts, h], ignore_index=True)


def case_mean(ts, metric, systems):
    d = ts[ts.system.isin(systems)].groupby(["system", "case_id"])[metric].mean().unstack(0)
    return d[systems].dropna()


def main():
    ts = add_hold(pd.read_csv(RES / "scores_ref_test.csv"))
    out = {}
    # ---------------- Table: main comparison (pooled over the five conditions), case-level bootstrap CIs
    rows = []
    for s in MAIN + ABL[1:]:
        d = ts[ts.system == s]
        cm = d.groupby("case_id").regret.mean()
        m, lo, hi = ST.boot_ci(cm.to_numpy())
        f1, flo, fhi = ST.boot_group(d, ST.macro_f1, b=1000)
        mat = d[d.true_material]; non = d[~d.true_material]
        rows.append({"system": s, "macro_f1": f1, "f1_lo": flo, "f1_hi": fhi, "recall": mat.pred_material.mean(),
                     "false_alarm": non.pred_material.mean(), "aff_f1_mat": mat.aff_f1.mean(), "path_f1_mat": mat.path_f1.mean(),
                     "effect_log_mae": d.effect_log_err.mean(), "regret": m, "regret_lo": lo, "regret_hi": hi,
                     "regret_material": mat.regret.mean(), "fill": d.fill.mean(), "ttr": d.ttr.mean(), "act_rate": d.acts.mean(),
                     "coverage": (d.decision == "AUTONOMOUS").mean(), "incorrect_autonomy": ((d.decision == "AUTONOMOUS") & ~d.correct).mean(),
                     "latency_ms": 1000 * d.latency_s.mean()})
    T1 = pd.DataFrame(rows); T1.to_csv(RES / "table_main_pooled.csv", index=False)
    # ---------------- by condition (robustness) and retention vs clean
    S = ST.summary(ts); S.to_csv(RES / "table_by_condition.csv", index=False)
    ret = []
    for s in MAIN[:3]:
        c0 = S[(S.system == s) & (S.condition == "clean")].iloc[0]
        for cond in ("partial", "noisy", "conflicting", "adversarial"):
            c = S[(S.system == s) & (S.condition == cond)].iloc[0]
            ret.append({"system": s, "condition": cond, "macro_f1": c.macro_f1, "f1_retention": c.macro_f1 / c0.macro_f1,
                        "recall": c.material_recall, "false_alarm": c.false_alarm, "regret": c.regret, "regret_delta": c.regret - c0.regret})
    pd.DataFrame(ret).to_csv(RES / "table_robustness.csv", index=False)
    # ---------------- paired tests (case = unit; metric averaged over the five conditions first)
    tests = {}
    cm = case_mean(ts, "regret", ["E_proposed", "A_rule", "B_ml", "H_hold"])
    from scipy import stats as sst
    fr = sst.friedmanchisquare(*[cm[c] for c in cm.columns])
    pairs, ps = [], []
    for o in ["A_rule", "B_ml", "H_hold"]:
        diff = cm["E_proposed"] - cm[o]
        w = sst.wilcoxon(cm["E_proposed"], cm[o]) if (diff != 0).any() else None
        p = float(w.pvalue) if w else 1.0; ps.append(p)
        m, lo, hi = ST.boot_ci(diff.to_numpy())
        pairs.append({"comparison": f"E_proposed - {o}", "metric": "regret", "n_cases": len(diff), "mean_diff": m, "ci_lo": lo, "ci_hi": hi,
                      "wilcoxon_p": p, "rank_biserial": ST.rank_biserial(diff), "n_nonzero": int((diff != 0).sum())})
    for r, a in zip(pairs, ST.holm(ps)):
        r["holm_p"] = float(a)
    f1t = [ST.paired_f1_test(ts, "E_proposed", o, b=1000) for o in ["A_rule", "B_ml"]]
    for r, a in zip(f1t, ST.holm([x["boot_p"] for x in f1t])):
        r["holm_p"] = float(a)
    tests = {"friedman_regret": {"chi2": float(fr.statistic), "p": float(fr.pvalue), "n_cases": len(cm), "systems": list(cm.columns)},
             "regret_pairs": pairs, "macro_f1_pairs": f1t}
    # false-alarm McNemar-style comparison E vs A on non-material cases (pooled conditions, exact binomial on discordant)
    a = ts[(ts.system == "A_rule") & ~ts.true_material].set_index(["case_id", "condition"]).pred_material
    e = ts[(ts.system == "E_proposed") & ~ts.true_material].set_index(["case_id", "condition"]).pred_material
    j = pd.concat([a, e], axis=1, keys=["A", "E"]).dropna()
    b_, c_ = int((j.A & ~j.E).sum()), int((~j.A & j.E).sum())
    tests["false_alarm_E_vs_A"] = {"A_only": b_, "E_only": c_, "binom_p": float(sst.binomtest(min(b_, c_), b_ + c_).pvalue) if b_ + c_ else 1.0}
    (RES / "tests.json").write_text(json.dumps(tests, indent=1, default=float))
    # ---------------- abstention: risk-coverage from validation-calibrated confidence on test
    E = ts[ts.system == "E_no_abstention"].copy()
    rc = ST.risk_coverage(E); rc.to_csv(RES / "risk_coverage.csv", index=False)
    tau = json.loads((RES / "tau_ref.json").read_text())
    out["tau"] = tau
    # ---------------- OOD retention
    ood = []
    for g in ("cat", "geo"):
        for kind in ("ood", "id"):
            f = ROOT / "outputs" / f"records_ref_test_{kind}_{g}_w0.jsonl"
            if f.exists():
                recs = read_recs(f); EV.ensure_actions(recs, "ref")
                sc = EV.score(recs, "ref", pd.read_csv(ROOT / "data/processed/EVENT.csv").set_index("event_id"), {})
                for s, d in sc.groupby("system"):
                    mat = d[d.true_material]; non = d[~d.true_material]
                    ood.append({"group": g, "train": kind, "system": s, "n_cases": d.case_id.nunique(), "n_material": int(mat.case_id.nunique()),
                                "macro_f1": ST.macro_f1(d), "recall": mat.pred_material.mean() if len(mat) else np.nan,
                                "false_alarm": non.pred_material.mean(), "regret": d.regret.mean()})
    pd.DataFrame(ood).to_csv(RES / "table_ood.csv", index=False)
    # ---------------- network size transfer
    ns = []
    for tag in ("small", "ref", "large"):
        f = ROOT / "outputs" / (f"records_{tag}_test.jsonl")
        if tag == "ref":
            sub = set(pd.read_csv(ROOT / "data/processed/CASE_small.csv").case_id)
            d0 = ts[ts.case_id.isin(sub) & ts.system.isin(["A_rule", "B_ml", "E_proposed", "H_hold"])]
        elif f.exists():
            recs = read_recs(f); EV.ensure_actions(recs, tag)
            d0 = add_hold(EV.score(recs, tag, pd.read_csv(ROOT / "data/processed/EVENT.csv").set_index("event_id"), {}))
        else:
            continue
        for s, d in d0.groupby("system"):
            mat = d[d.true_material]; non = d[~d.true_material]
            ns.append({"network": tag, "system": s, "n_cases": d.case_id.nunique(), "n_material": int(mat.case_id.nunique()),
                       "macro_f1": ST.macro_f1(d), "recall": mat.pred_material.mean() if len(mat) else np.nan,
                       "false_alarm": non.pred_material.mean(), "regret": d.regret.mean(), "latency_ms": 1000 * d.latency_s.mean()})
    pd.DataFrame(ns).to_csv(RES / "table_netsize.csv", index=False)
    (RES / "report_meta.json").write_text(json.dumps(out, indent=1, default=float))
    figures(ts, S, rc)
    return T1, tests


def figures(ts, S, rc):
    lab = {"A_rule": "A Rule", "B_ml": "B ML", "E_proposed": "E Proposed", "H_hold": "Hold (never act)"}
    conds = ["clean", "partial", "noisy", "conflicting", "adversarial"]
    plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})
    fig, ax = plt.subplots(2, 1, figsize=(3.45, 3.9), sharex=True)
    for s, mk in zip(["A_rule", "B_ml", "E_proposed"], ["o", "s", "^"]):
        d = S[S.system == s].set_index("condition").loc[conds]
        ax[0].plot(conds, d.macro_f1, marker=mk, label=lab[s], lw=1)
        ax[1].plot(conds, d.false_alarm, marker=mk, label=lab[s], lw=1)
    ax[0].set_ylabel("Impact-class macro-F1"); ax[1].set_ylabel("False-alarm rate")
    for a in ax:
        a.grid(alpha=0.3, lw=0.5)
    ax[1].tick_params(axis="x", rotation=20); ax[0].legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(); fig.savefig(FIG / "fig_robustness.png", dpi=300); plt.close(fig)
    # regret by condition with hold reference
    fig, ax = plt.subplots(figsize=(3.45, 2.7))
    w = 0.2
    for k, s in enumerate(["A_rule", "B_ml", "E_proposed", "H_hold"]):
        vals = [ts[(ts.system == s) & (ts.condition == c)].regret.mean() / 1000 for c in conds]
        ax.bar(np.arange(5) + (k - 1.5) * w, vals, w, label=lab[s])
    ax.set_xticks(range(5)); ax.set_xticklabels(conds, rotation=20); ax.set_ylabel("Mean regret (thousand CU)")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0)); ax.grid(axis="y", alpha=0.3, lw=0.5)
    fig.tight_layout(); fig.savefig(FIG / "fig_regret.png", dpi=300); plt.close(fig)
    # causal scatter
    cu = pd.read_csv(RES / "causal_units_ref.csv"); cu = cu[cu.split == "test"]
    fig, ax = plt.subplots(2, 1, figsize=(3.45, 4.4))
    for m, mk, c in (("gcm", "o", "C0"), ("naive", "x", "C3")):
        ax[0].scatter(np.log1p(cu.y_do), np.log1p(cu[f"pred_{m}"]), s=8, marker=mk, alpha=0.6, label={"gcm": "DoWhy-GCM", "naive": "Unadjusted"}[m], c=c)
    lim = [0, np.log1p(max(cu.y_do.max(), 1))]; ax[0].plot(lim, lim, "k--", lw=0.7)
    ax[0].set_xlabel("log(1+late units), simulator do()"); ax[0].set_ylabel("log(1+late units), estimate"); ax[0].legend(frameon=False)
    ce = json.loads((RES / "causal_eval_ref.json").read_text())["test"]
    names = ["gcm", "linear", "misspec", "naive"]; nm = ["GCM", "Linear", "Misspec.", "Naive"]
    ax[1].bar(nm, [ce[n]["mae"] for n in names], color=["C0", "C1", "C2", "C3"])
    ax[1].set_ylabel("MAE (late units)"); ax[1].grid(axis="y", alpha=0.3, lw=0.5)
    fig.tight_layout(); fig.savefig(FIG / "fig_causal.png", dpi=300); plt.close(fig)
    # risk-coverage
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    ax.plot(rc.coverage, rc.selective_error, lw=1)
    ax.set_xlabel("Automation coverage"); ax.set_ylabel("Accepted-decision error"); ax.grid(alpha=0.3, lw=0.5)
    fig.tight_layout(); fig.savefig(FIG / "fig_risk_coverage.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    T1, tests = main()
    pd.set_option("display.width", 250)
    print(T1.round(4).to_string()); print(json.dumps(tests, indent=1, default=float))
