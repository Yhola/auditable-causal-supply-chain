"""Retrieval evaluation (test split, clean and noisy evidence).
Evidence retrieval: each extracted claim queries the case's FAISS evidence index; gold = evidence items that
state the claim value (deterministic check). Reports recall@k, precision@k (k = 1, 3), MRR.
Analog retrieval: k = 10 nearest training events; precision@10 of same category; AUC of analog material
rate for the query's true material label."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from run_benchmark import load_models, load_split, presentations
from evidence import Gazetteer
from extract import extract_claims, _supported
from retrieval import EvidenceIndex, claim_text
from sklearn.metrics import roc_auc_score


def main(tag="ref", conds=("clean", "noisy")):
    E = load_models(tag)["E"]; gaz = Gazetteer()
    V = pd.read_csv(ROOT / "data/processed/EVIDENCE.csv")
    cs, meta = load_split(tag, "test")
    P = presentations(cs, meta, V, conds)
    ev_rows, an_rows = [], []
    for c in cs:
        for cond in conds:
            items, _ = P[(c["case_id"], cond)]
            if len(items) < 2:
                continue
            claims = [x for x in extract_claims(items, gaz) if x["field"] in ("magnitude", "alert", "category", "subtype", "place", "lat", "lon")]
            if not claims:
                continue
            ix = EvidenceIndex(items)
            res = ix.search([claim_text(x) for x in claims], k=3)
            for x, r in zip(claims, res):
                gold = {i["evidence_id"] for i in items if _supported(x, i["text"] + " " + str(i.get("title", "")))}
                if not gold:
                    continue
                ids = [a for a, _ in r]
                rank = next((k + 1 for k, a in enumerate(ids) if a in gold), None)
                ev_rows.append({"cond": cond, "field": x["field"], "n_items": len(items), "r1": float(ids[:1] and ids[0] in gold),
                                "r3": float(any(a in gold for a in ids[:3])), "p3": sum(a in gold for a in ids[:3]) / len(ids[:3]),
                                "rr": 1 / rank if rank else 0.0})
        items, _ = P[(c["case_id"], "clean")]
        q = E.analog.query(" ".join(f"{i['title']}. {i['text']}" for i in items))
        cat = meta.loc[c["case_id"]].category
        an_rows.append({"material": c["material"], "analog_material": q["analog_material"],
                        "p10_cat": float(np.mean([a == (c["impact_class"]) for a in q["analog_cats"]])),
                        "sim": q["analog_sim"]})
    R = pd.DataFrame(ev_rows); A = pd.DataFrame(an_rows)
    out = {"evidence": {cond: {"n_claims": int(len(g)), "recall@1": g.r1.mean(), "recall@3": g.r3.mean(),
                               "precision@3": g.p3.mean(), "mrr": g.rr.mean(), "mean_items": g.n_items.mean()}
                        for cond, g in R.groupby("cond")},
           "analog": {"n": int(len(A)), "precision@10_same_impact_class": A.p10_cat.mean(),
                      "auc_material": float(roc_auc_score(A.material, A.analog_material)) if A.material.any() else None,
                      "mean_sim": A.sim.mean()}}
    (ROOT / "results" / f"retrieval_eval_{tag}.json").write_text(json.dumps(out, indent=1, default=float))
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=float))
