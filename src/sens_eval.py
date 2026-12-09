"""Prespecified stress tests of the FROZEN policies (not tuning).
Scenarios on the same 400 test cases as the network-size subset:
  base  : reference network, buffers 100%, backorder cost 100%
  sensA : inventory cover days x0.5
  sensB : backorder cost x2
  sensC : both
Truth (material label, best observed action) is recomputed in each scenario by the simulator. To keep the
'best observed action' comparable, every action key evaluated for a case in ANY scenario (or the reference)
is evaluated in every scenario with that case's evaluation seeds before scoring.
Scenario buffers and backorder cost come from data/processed/network_<tag>/sim_override.json:
  python src/sens_eval.py keys                     # writes outputs/sens_keys.json (union of action keys)
  python src/sens_eval.py fill sensBase   # copy of ref truth; main benchmark files untouched
  python src/sens_eval.py fill sensA
  python src/sens_eval.py fill sensB
  python src/sens_eval.py fill sensC
  python src/sens_eval.py table
"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import evaluate as EV
import stats as ST

SCEN = {"base": ("sensBase", 1.0, 1.0), "sensA": ("sensA", 0.5, 1.0), "sensB": ("sensB", 1.0, 2.0), "sensC": ("sensC", 0.5, 2.0)}
SUB = sorted(pd.read_csv(ROOT / "data/processed/CASE_sensA.csv").case_id)
SYS = ["A_rule", "B_ml", "E_proposed", "H_hold"]


def read_recs(f):
    return [json.loads(l) for l in open(f)]


def recs_for(sc):
    tag = SCEN[sc][0]
    if sc == "base":
        R = read_recs(ROOT / "outputs/records_ref_test.jsonl")
        return [r for r in R if r["case_id"] in set(SUB) and r["system"] in SYS and not r.get("ablation")]
    return read_recs(ROOT / f"outputs/records_{tag}_test.jsonl")


def keys():
    U = {cid: set() for cid in SUB}
    for sc, (tag, _, _) in SCEN.items():
        for cid in SUB:
            U[cid] |= set(EV.load_case(tag, cid)["actions"])
        for r in recs_for(sc):
            U[r["case_id"]].add(r["action_key"])
    (ROOT / "outputs/sens_keys.json").write_text(json.dumps({k: sorted(v) for k, v in U.items()}))
    print(sum(len(v) for v in U.values()), "keys")


def fill(tag):
    from twin import Network
    net = Network(tag); want = [(b, m) for s, (t, b, m) in SCEN.items() if t == tag][0]
    assert abs(net.override.get("backorder_mult", 1.0) - want[1]) < 1e-9 and abs(net.override.get("buffer_mult", 1.0) - want[0]) < 1e-9, tag
    assert "ACSC_BACKORDER_MULT" not in os.environ, "obsolete variable; costs come from sim_override.json"
    U = json.loads((ROOT / "outputs/sens_keys.json").read_text())
    fake = [{"case_id": cid, "action_key": k} for cid, ks in U.items() for k in ks]
    print(tag, "evaluated", EV.ensure_actions(fake, tag, workers=2))


def table():
    events = pd.read_csv(ROOT / "data/processed/EVENT.csv").set_index("event_id")
    from final_report import add_hold
    rows, ranks, recs_out = [], [], []
    for sc, (tag, buf, bo) in SCEN.items():
        R = [r for r in recs_for(sc) if r["system"] in SYS]
        d0 = add_hold(EV.score(R, tag, events, {}))
        assert d0.case_id.nunique() == len(SUB)
        n_mat = int(d0.drop_duplicates("case_id").true_material.sum())
        recs_out.append(d0.assign(scenario=sc)[["scenario", "case_id", "condition", "system", "true_class", "pred_class", "true_material",
                                                 "pred_material", "acts", "action", "cost", "best_cost", "hold_cost", "regret", "ref_action"]])
        # case-level mean regret (average over five conditions first)
        cm = d0.groupby(["system", "case_id"]).regret.mean().unstack(0)
        for s in SYS:
            d = d0[d0.system == s]; mat = d[d.true_material]; non = d[~d.true_material]
            rows.append({"scenario": sc, "buffers": buf, "backorder_cost": bo, "system": s, "n_cases": d.case_id.nunique(),
                         "n_material": n_mat, "mean_regret": d.regret.mean(), "material_recall": mat.pred_material.mean() if len(mat) else np.nan,
                         "false_alarm": non.pred_material.mean(), "action_freq": d.acts.mean(), "macro_f1": ST.macro_f1(d),
                         "mean_regret_material": mat.regret.mean() if len(mat) else np.nan})
        order = cm.mean().sort_values()
        rk = {s: int(i + 1) for i, s in enumerate(order.index)}
        # paired E vs others (case level), Holm over the three comparisons
        from scipy.stats import wilcoxon
        ps = {}
        for o in ("A_rule", "B_ml", "H_hold"):
            dd = (cm["E_proposed"] - cm[o]).values
            ps[o] = float(wilcoxon(dd[dd != 0]).pvalue) if (dd != 0).sum() > 0 else 1.0
        hp = _holm(ps)
        ranks.append({"scenario": sc, "ranking": " < ".join(order.index), **{f"rank_{s}": rk[s] for s in SYS},
                      **{f"E_minus_{o}": float((cm["E_proposed"] - cm[o]).mean()) for o in ("A_rule", "B_ml", "H_hold")},
                      **{f"p_holm_E_{o}": hp[o] for o in ps}, **_boot(cm),
                      "n_cases_E_saves_vs_H": int(((cm["E_proposed"] - cm["H_hold"]) < 0).sum()),
                      "n_cases_E_loses_vs_H": int(((cm["E_proposed"] - cm["H_hold"]) > 0).sum()),
                      "max_case_loss_E_vs_H": float((cm["E_proposed"] - cm["H_hold"]).max()),
                      "n_cases_E_saves_over_1M": int(((cm["E_proposed"] - cm["H_hold"]) < -1e6).sum()), **{f"n_diff_E_{o}": int(((cm["E_proposed"] - cm[o]) != 0).sum()) for o in ps}})
    T = pd.DataFrame(rows); K = pd.DataFrame(ranks)
    RO = pd.concat(recs_out, ignore_index=True); RO.to_csv(ROOT / "results/sensitivity_records.csv", index=False)
    CL = RO.groupby(["scenario", "case_id", "system"]).regret.mean().unstack("system").reset_index()
    CL = CL.merge(RO.drop_duplicates(["scenario", "case_id"])[["scenario", "case_id", "true_material", "best_cost", "hold_cost"]])
    CL.to_csv(ROOT / "results/sensitivity_case_level.csv", index=False)
    T.to_csv(ROOT / "results/table_sensitivity.csv", index=False); K.to_csv(ROOT / "results/table_sensitivity_ranks.csv", index=False)
    print(T.round(4).to_string()); print(K.to_string())


def _boot(cm, b=10000):
    out = {}
    for o in ("A_rule", "B_ml", "H_hold"):
        x = (cm["E_proposed"] - cm[o]).values; rng = np.random.default_rng(0)
        bs = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(b)])
        out[f"ci_lo_E_{o}"] = float(np.percentile(bs, 2.5)); out[f"ci_hi_E_{o}"] = float(np.percentile(bs, 97.5))
    return out


def _holm(ps):
    items = sorted(ps.items(), key=lambda x: x[1]); m = len(items); out = {}; run = 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p)); out[k] = run
    return out


if __name__ == "__main__":
    {"keys": keys, "fill": lambda: fill(sys.argv[2]), "table": table}[sys.argv[1]]()
