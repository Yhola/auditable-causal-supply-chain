"""Analysis orchestrator.
python src/analyse.py main <tag>      # non-LLM systems: val calibration -> locked test scoring -> tables/tests
python src/analyse.py llm  <tag>      # adds LLM systems (C, D, E-LLM) on the LLM benchmark subset
"""
import json, sys, pickle
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import evaluate as EV
import stats as ST
from run_benchmark import read_recs, load_split, presentations, load_models
from evidence import CONDITIONS

OUT = ROOT / "outputs"; RES = ROOT / "results"; RES.mkdir(exist_ok=True)
E_VARIANTS = ["E_proposed", "E_no_causal", "E_no_audit", "E_no_optimiser", "E_no_verify"]


def events():
    E = pd.read_csv(ROOT / "data/processed/EVENT.csv").set_index("event_id")
    return E


def pres_for(tag, split, recs):
    V = pd.read_csv(ROOT / "data/processed/EVIDENCE.csv")
    cs, meta = load_split(tag, split)
    ids = {r["case_id"] for r in recs}
    cs = [c for c in cs if c["case_id"] in ids]
    return presentations(cs, meta, V, sorted({r["condition"] for r in recs}))


def calibrate(val_recs, val_scores, models, variants, target_err):
    """Fit one confidence model per E variant on validation records only; returns {variant: (calib, cols, tau)}."""
    import copy
    cal = {}
    for v in variants:
        rs = [r for r in val_recs if r["system"] == v]
        if not rs:
            continue
        sc = val_scores[val_scores.system == v].set_index(["case_id", "condition"])
        y = [bool(sc.loc[(r["case_id"], r["condition"]), "correct"]) for r in rs]
        E = copy.copy(models["E"])
        tau = E.fit_confidence(rs, y, use_analog=True, target_err=target_err)
        cal[v] = E
        if v == "E_proposed":
            E2 = copy.copy(models["E"]); E2.fit_confidence(rs, y, use_analog=False, target_err=target_err); cal["E_no_retrieval"] = E2
    return cal


def apply(recs, cal):
    out = []
    for r in recs:
        if r["system"] in cal:
            out.append(cal[r["system"]].apply_confidence(dict(r)))
            if r["system"] == "E_proposed":
                rr = cal["E_no_retrieval"].apply_confidence(dict(r)); rr["system"] = "E_no_retrieval"; out.append(rr)
                ra = dict(out[-2]); ra["system"] = "E_no_abstention"; ra["decision"] = "AUTONOMOUS"; out.append(ra)
            if r["system"] == "E_proposed_llm":
                ra = dict(out[-1]); ra["system"] = "E_llm_no_abstention"; ra["decision"] = "AUTONOMOUS"; out.append(ra)
        else:
            out.append(r)
    return out


def main(tag, suffix="", target_err=0.10):
    cfg = json.loads((ROOT / "config/benchmark.json").read_text())
    models = load_models(tag)
    Ev = events()
    val = read_recs(OUT / f"records_{tag}_val{suffix}.jsonl")
    print("val records", len(val)); EV.ensure_actions(val, tag)
    vs = EV.score(val, tag, Ev, {})
    cal = calibrate(val, vs, models, E_VARIANTS, target_err)
    with open(OUT / f"calibration_{tag}{suffix}.pkl", "wb") as fh:
        pickle.dump({k: (v.calib, v.cal_cols, v.tau) for k, v in cal.items()}, fh)
    tau = {k: v.tau for k, v in cal.items()}
    test = read_recs(OUT / f"records_{tag}_test{suffix}.jsonl")
    print("test records", len(test)); EV.ensure_actions(test, tag)
    test = apply(test, cal)
    P = pres_for(tag, "test", test)
    ts = EV.score(test, tag, Ev, P)
    ts.to_csv(RES / f"scores_{tag}_test{suffix}.csv", index=False)
    vs2 = EV.score(apply(val, cal), tag, Ev, {}); vs2.to_csv(RES / f"scores_{tag}_val{suffix}.csv", index=False)
    summ = ST.summary(ts); summ.to_csv(RES / f"summary_{tag}_test{suffix}.csv", index=False)
    pooled = ST.summary(ts.assign(condition="pooled")); pooled.to_csv(RES / f"summary_{tag}_test_pooled{suffix}.csv", index=False)
    (RES / f"tau_{tag}{suffix}.json").write_text(json.dumps(tau, indent=1))
    return ts, summ, tau


def llm(tag, target_err=0.10):
    """LLM systems on the LLM subset: E-LLM confidence fitted on validation LLM records only."""
    models = load_models(tag); Ev = events()
    val = read_recs(OUT / f"records_{tag}_val_llm.jsonl"); test = read_recs(OUT / f"records_{tag}_test_llm.jsonl")
    EV.ensure_actions(val, tag); EV.ensure_actions(test, tag)
    vs = EV.score(val, tag, Ev, {})
    cal = calibrate(val, vs, models, ["E_proposed_llm"], target_err)
    test = apply(test, cal)
    P = pres_for(tag, "test", test)
    ts = EV.score(test, tag, Ev, P)
    sub = set(json.loads((ROOT / "config/llm_subset.json").read_text())["test"])
    base = pd.read_csv(RES / f"scores_{tag}_test.csv")
    base = base[base.case_id.isin(sub) & base.system.isin(["A_rule", "B_ml", "E_proposed"])]
    allp = pd.concat([ts, base], ignore_index=True); allp.to_csv(RES / f"scores_{tag}_test_llm_subset.csv", index=False)
    summ = ST.summary(allp.assign(condition="pooled")); summ.to_csv(RES / f"summary_{tag}_llm_pooled.csv", index=False)
    ST.summary(allp).to_csv(RES / f"summary_{tag}_llm_by_condition.csv", index=False)
    tests = {"regret": ST.paired_tests(allp.groupby(["system", "case_id"]).regret.mean().reset_index().assign(condition="pooled"),
                                       "regret", "E_proposed_llm", ["C_single_llm", "D_noncausal_mas"]),
             "macro_f1": [ST.paired_f1_test(allp, "E_proposed_llm", o, b=1000) for o in ("C_single_llm", "D_noncausal_mas")]}
    (RES / f"tests_{tag}_llm.json").write_text(json.dumps(tests, indent=1, default=float))
    (RES / f"tau_{tag}_llm.json").write_text(json.dumps({k: v.tau for k, v in cal.items()}, indent=1))
    return summ


if __name__ == "__main__":
    mode, tag = sys.argv[1], sys.argv[2]
    if mode == "llm":
        print(llm(tag).round(3).to_string())
    if mode == "main":
        ts, summ, tau = main(tag)
        print(tau); print(summ.round(3).to_string())
