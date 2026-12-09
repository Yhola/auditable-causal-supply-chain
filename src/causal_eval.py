"""RQ2 causal-estimation experiment: effect of a node outage on downstream late units.

Estimators fitted on TRAIN observational incident units (confounded by co-exposure and intensity):
  gcm      - dowhy.gcm structural causal model on the explicit DAG (interventional prediction)
  linear   - dowhy CausalModel backdoor linear regression with effect modifiers
  misspec  - backdoor linear regression on a DAG that omits intensity / co-exposure / edge delay
  naive    - unadjusted regression of Y on T
Truth: simulator interventional runs do(node h fails alone, same severity/duration) on val/test units.
Treatment fed to estimators = TRUE outage (isolates effect estimation from exposure estimation).
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from run_benchmark import load_models, load_split, evidence_items
from evidence import Gazetteer
from extract import extract_claims, audit


def main(tag="ref"):
    E = load_models(tag)["E"]; eff = E.eff; net = E.net; gaz = Gazetteer()
    V = pd.read_csv(ROOT / "data/processed/EVIDENCE.csv")
    rows = []
    for split in ("val", "test"):
        cs, _ = load_split(tag, split)
        for c in cs:
            do = c.get("do_truth") or {}
            if not do:
                continue
            items = evidence_items(V, c["event_id"]); f = audit(extract_claims(items, gaz), items)[0]
            U = eff.unit_rows(c, f, float(len(c["disruption"]["edge_delay"]) > 0))
            for meth in ("gcm", "linear", "misspec", "naive"):
                U[f"pred_{meth}"] = eff.predict_units(U, meth)
            for _, u in U.iterrows():
                h = net.ids[int(u.h)]
                rows.append({"split": split, "case_id": c["case_id"], "node": h, "type": net.type[int(u.h)], "T": u["T"],
                             "coexp": u.coexp, "y_do": do[h]["late_units"], "effect_do_cost": do[h]["effect_cost"],
                             **{f"pred_{m}": u[f"pred_{m}"] for m in ("gcm", "linear", "misspec", "naive")}})
    D = pd.DataFrame(rows)
    out = {}
    for split in ("val", "test", "all"):
        d = D if split == "all" else D[D.split == split]
        r = {"n_units": int(len(d)), "n_cases": int(d.case_id.nunique()), "mean_true": float(d.y_do.mean())}
        for m in ("gcm", "linear", "misspec", "naive"):
            e = d[f"pred_{m}"] - d.y_do
            r[m] = {"mae": float(e.abs().mean()), "bias": float(e.mean()), "spearman": float(st.spearmanr(d[f"pred_{m}"], d.y_do)[0]),
                    "material_auc": _auc(d[f"pred_{m}"], d.effect_do_cost >= 10000)}
        out[split] = r
    out["ate_linear_train"] = float(eff.lin.value); out["ate_misspec_train"] = float(eff.mis_est.value)
    out["naive_slope_train"] = float(eff.naive.coef_[0]); out["train_units"] = int(len(eff.data))
    out["refutations"] = eff.refute()
    # interventional ATE on evaluation units (slope of y_do on T) as a reference value
    out["do_slope_eval"] = float(np.polyfit(D["T"], D.y_do, 1)[0]) if len(D) > 2 else None
    D.to_csv(ROOT / "results" / f"causal_units_{tag}.csv", index=False)
    (ROOT / "results" / f"causal_eval_{tag}.json").write_text(json.dumps(out, indent=1))
    return out


def _auc(score, y):
    y = np.asarray(y, bool); s = np.asarray(score, float)
    if y.all() or (~y).all():
        return None
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1] if len(sys.argv) > 1 else "ref"), indent=1))
