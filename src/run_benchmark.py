"""Run non-LLM systems (A rule, B ML, E proposed with deterministic front end + ablations).

Usage: python src/run_benchmark.py <network_tag> [stage]
stages: fit, val, calibrate, test, ood, all
Train split -> fitting. Val split -> confidence calibration and threshold (all conditions).
Test split -> locked final evaluation (all conditions). Nothing is tuned on test.
"""
import json, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from twin import Network
from features import NodeStatic
from evidence import present, CONDITIONS, Gazetteer
from extract import extract_claims, resolve_naive, audit
import systems as SY
import evaluate as EV
from retrieval import AnalogIndex

OUT = ROOT / "outputs"
ABLATIONS = [("no_causal",), ("no_audit",), ("no_optimiser",), ("no_verify",)]


def load_split(tag, split):
    S = pd.read_csv(ROOT / "data/processed" / f"CASE_{tag}.csv")
    S = S[S.split == split]
    out = []
    for cid in S.case_id:
        f = ROOT / "data/processed/cases" / tag / f"{cid}.json"
        if f.exists():
            out.append(json.loads(f.read_text()))
    meta = S.set_index("case_id")
    return out, meta


def evidence_items(V, eid):
    return V[V.event_id == eid].sort_values("evidence_id")[["evidence_id", "source", "title", "text", "pub_time", "domain"]].fillna("").to_dict("records")


def presentations(cases, meta, V, conds=CONDITIONS):
    P = {}
    for c in cases:
        m = meta.loc[c["case_id"]].to_dict(); m["case_id"] = c["case_id"]
        items = evidence_items(V, c["event_id"])
        for cond in conds:
            P[(c["case_id"], cond)] = present(m, items, cond)
    return P


def fit(tag, exclude=None, suffix=""):
    net = Network(tag); ns = NodeStatic(net); gaz = Gazetteer()
    V = pd.read_csv(ROOT / "data/processed/EVIDENCE.csv")
    tr, meta = load_split(tag, "train")
    if exclude is not None:
        tr = [c for c in tr if not exclude(meta.loc[c["case_id"]])]
    items = [evidence_items(V, c["event_id"]) for c in tr]
    claims = [extract_claims(i, gaz) for i in items]
    naive = [resolve_naive(c) for c in claims]
    aud = [audit(c, i)[0] for c, i in zip(claims, items)]
    ml = SY.MLBaseline(net, ns).fit(tr, naive)
    an = AnalogIndex([{"case_id": c["case_id"], "text": " ".join(f"{x['title']}. {x['text']}" for x in i),
                       "material": float(c["material"]), "effect": c["effect_cost"], "category": c["impact_class"]}
                      for c, i in zip(tr, items)])
    E = SY.Proposed(net, ns, an).fit(tr, aud)
    with open(OUT / f"models_{tag}{suffix}.pkl", "wb") as fh:
        pickle.dump({"ml": ml, "E": E}, fh)
    return ml, E


def load_models(tag, suffix=""):
    with open(OUT / f"models_{tag}{suffix}.pkl", "rb") as fh:
        return pickle.load(fh)


def run_split(tag, split, models, conds=CONDITIONS, systems=("A", "B", "E", "abl"), suffix="", case_filter=None):
    net = Network(tag); ns = models["E"].ns; gaz = Gazetteer()
    V = pd.read_csv(ROOT / "data/processed/EVIDENCE.csv")
    cs, meta = load_split(tag, split)
    if case_filter is not None:
        cs = [c for c in cs if case_filter(meta.loc[c["case_id"]])]
    P = presentations(cs, meta, V, conds)
    recs = []
    t0 = time.time()
    for k, c in enumerate(cs):
        m = meta.loc[c["case_id"]].to_dict(); m["case_id"] = c["case_id"]
        for cond in conds:
            items, _ = P[(c["case_id"], cond)]
            if "A" in systems:
                recs.append(SY.run_rule(net, m, items, cond, gaz))
            if "B" in systems:
                recs.append(models["ml"].run(m, items, cond, gaz))
            if "E" in systems:
                recs.append(models["E"].run(m, items, cond, gaz))
            if "abl" in systems:
                for ab in ABLATIONS:
                    recs.append(models["E"].run(m, items, cond, gaz, ablate=ab, system="E_" + ab[0]))
        if k % 5 == 0:
            print(f"{split} {k}/{len(cs)} {time.time() - t0:.0f}s", flush=True)
    f = OUT / f"records_{tag}_{split}{suffix}.jsonl"
    with open(f, "w") as fh:
        for r in recs:
            fh.write(json.dumps(r, default=float) + "\n")
    return recs, P


def read_recs(path):
    return [json.loads(l) for l in open(path)]


if __name__ == "__main__":
    tag = sys.argv[1]; stage = sys.argv[2] if len(sys.argv) > 2 else "all"
    if stage in ("fit", "all"):
        fit(tag)
    if stage in ("val", "all"):
        run_split(tag, "val", load_models(tag))
    if stage in ("test", "all"):
        run_split(tag, "test", load_models(tag))
