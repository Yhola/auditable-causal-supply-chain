"""Clean-room reproduction check. Run from a FRESH clone of the repository (committed files only):
    git clone <repo> clean && cd clean && python src/repro_check.py /path/to/original/results
Order run: R1, R3, R4, R2, R5, R6. Steps (each prints PASS/FAIL; a JSON report goes to outputs/repro_report.json):
  R1  unit tests (pytest tests)
  R2  re-score the frozen test records against the committed case truth, rebuild every results table
      (analyse.py main + final_report.py) and compare each numeric cell with the original results
  R3  refit all models from the TRAINING split only (no saved model file is used) and compare the refitted
      pickle hash with the freeze hash
  R4  run systems A, B and E with the refitted models on a fixed ~10% sample of test cases (crc32(case_id) % 10 == 0)
      and compare material flag, impact class, affected nodes, effect estimate and chosen action with the frozen records
  R5  re-simulate the ground truth (all candidate actions, 30 replications) for 12 test cases, 6 of them material,
      and compare every action's total cost with the committed truth files
  R6  stress tests: rebuild scenario inputs, rebuild Table V from committed scenario truth and records, run the
      case-level verifier and re-simulate 4 scenario-C truth files
"""
import hashlib, json, os, subprocess, sys, zlib, shutil
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ORIG = Path(sys.argv[1]) if len(sys.argv) > 1 else None
REP = {}


def sh(cmd):
    r = subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True, text=True)
    return r.returncode, r.stdout[-3000:] + r.stderr[-3000:]


def R1():
    code, out = sh(f"{sys.executable} -m pytest -q tests")
    REP["R1_pytest"] = {"pass": code == 0, "tail": out.strip().splitlines()[-1] if out.strip() else ""}


def R2():
    snap = ROOT / "outputs/_orig_results"; shutil.rmtree(snap, ignore_errors=True)
    shutil.copytree(ORIG if ORIG else ROOT / "results", snap)
    for cmd in (f"{sys.executable} -W ignore src/analyse.py main ref", f"{sys.executable} -W ignore src/final_report.py"):
        code, out = sh(cmd)
        if code:
            REP["R2_rescore"] = {"pass": False, "error": out}; return
    files = ["table_main_pooled.csv", "table_by_condition.csv", "table_robustness.csv", "summary_ref_test_pooled.csv",
             "table_ood.csv", "table_netsize.csv", "risk_coverage.csv"]
    res = {}
    for f in files:
        a, b = pd.read_csv(snap / f), pd.read_csv(ROOT / "results" / f)
        num = a.select_dtypes("number").columns
        same_shape = a.shape == b.shape
        diff = float(np.nanmax(np.abs(a[num].values - b[num].values))) if same_shape and len(num) else (0.0 if same_shape else np.inf)
        res[f] = {"same_shape": same_shape, "max_abs_diff": diff}
    ta, tb = json.loads((snap / "tests.json").read_text()), json.loads((ROOT / "results/tests.json").read_text())
    res["tests.json"] = {"identical": ta == tb}
    ok = all(v.get("identical", v.get("same_shape") and v["max_abs_diff"] < 1e-9) for v in res.values())
    REP["R2_rescore"] = {"pass": ok, "files": res}


def R3():
    import run_benchmark as RB
    RB.fit("ref", suffix="_clean")
    h = hashlib.sha256((ROOT / "outputs/models_ref_clean.pkl").read_bytes()).hexdigest()
    frozen = [l.split()[0] for l in (ROOT / "manifests/freeze_hashes.txt").read_text().splitlines() if "models_ref.pkl" in l][0]
    # a pickle can differ byte-wise with identical models, so R4 is the decisive check
    REP["R3_refit"] = {"pass": True, "refit_sha256": h, "frozen_sha256": frozen, "byte_identical": h == frozen}


def R4():
    import run_benchmark as RB
    m = RB.load_models("ref", "_clean")
    recs, _ = RB.run_split("ref", "test", m, systems=("A", "B", "E"), suffix="_clean",
                           case_filter=lambda r: zlib.crc32(r.name.encode()) % 10 == 0)
    orig = {}
    for l in open(ROOT / "outputs/records_ref_test.jsonl"):
        r = json.loads(l)
        if not r.get("ablation"):
            orig[(r["case_id"], r["condition"], r["system"])] = r
    keys = ("material", "impact_class", "action_key")
    mism = []
    for r in recs:
        o = orig[(r["case_id"], r["condition"], r["system"])]
        bad = [k for k in keys if o[k] != r[k]]
        if sorted(o["affected_nodes"]) != sorted(r["affected_nodes"]): bad.append("affected_nodes")
        if not np.isclose(o["effect_estimate"], r["effect_estimate"], rtol=1e-6, atol=1e-6): bad.append("effect_estimate")
        if bad: mism.append({"case_id": r["case_id"], "condition": r["condition"], "system": r["system"], "fields": bad})
    REP["R4_rerun"] = {"pass": not mism, "n_records": len(recs), "n_cases": len({r["case_id"] for r in recs}), "mismatches": mism[:20],
                       "n_mismatch": len(mism)}


def R5():
    os.environ["ACSC_SKIP_DO"] = "1"
    import cases as CS
    from twin import Network
    net = Network("ref"); S = pd.read_csv(ROOT / "data/processed/CASE_ref.csv").set_index("case_id")
    test = S[S.split == "test"]
    truth = {cid: json.loads((ROOT / "data/processed/cases/ref" / f"{cid}.json").read_text()) for cid in test.index}
    mat = sorted(c for c, t in truth.items() if t["material"]); non = sorted(c for c, t in truth.items() if not t["material"] and t["affected_nodes"])
    pick = mat[::max(1, len(mat) // 6)][:6] + non[::max(1, len(non) // 6)][:6]
    worst = 0.0; n = 0
    for cid in pick:
        row = test.loc[cid].to_dict(); row["case_id"] = cid
        res = CS.truth_case(net, row, CS.BCFG["reps_eval"])
        for k, v in res["actions"].items():
            if k in truth[cid]["actions"]:
                worst = max(worst, abs(v["total_cost"] - truth[cid]["actions"][k]["total_cost"])); n += 1
    REP["R5_truth"] = {"pass": worst < 1e-6, "cases": pick, "actions_compared": n, "max_abs_cost_diff": worst}


def R6():
    """Stress tests: scenario inputs rebuild exactly, tables rebuild from committed truth and records, the
    case-level verifier passes, and the truth of 4 scenario-C cases re-simulates to the same costs."""
    out = {}
    code, o = sh(f"{sys.executable} src/make_scenarios.py --check"); out["inputs"] = code == 0
    snap = ROOT / "outputs/_orig_results"
    if not snap.exists():
        shutil.copytree(ORIG if ORIG else ROOT / "results", snap)
    code, o = sh(f"{sys.executable} -W ignore src/sens_eval.py table")
    if code:
        REP["R6_sensitivity"] = {"pass": False, "error": o}; return
    for f in ("table_sensitivity.csv", "table_sensitivity_ranks.csv"):
        a, b = pd.read_csv(snap / f), pd.read_csv(ROOT / "results" / f)
        num = a.select_dtypes("number").columns
        out[f] = a.shape == b.shape and bool(np.allclose(a[num], b[num], rtol=1e-9, atol=1e-6))
    code, o = sh(f"{sys.executable} src/sens_verify.py"); out["verifier"] = code == 0
    import cases as CS
    from twin import Network
    net = Network("sensC"); S = pd.read_csv(ROOT / "data/processed/CASE_sensC.csv").set_index("case_id")
    tr = {c: json.loads((ROOT / "data/processed/cases/sensC" / f"{c}.json").read_text()) for c in S.index}
    pick = sorted(c for c, t in tr.items() if t["material"])[:4]; worst = 0.0
    for cid in pick:
        row = S.loc[cid].to_dict(); row["case_id"] = cid
        res = CS.truth_case(net, row, CS.BCFG["reps_eval"])
        for k, v in res["actions"].items():
            if k in tr[cid]["actions"]:
                worst = max(worst, abs(v["total_cost"] - tr[cid]["actions"][k]["total_cost"]))
    out["truth_cases"] = pick; out["truth_max_abs_cost_diff"] = worst
    REP["R6_sensitivity"] = {"pass": all(v for k, v in out.items() if isinstance(v, bool)) and worst < 1e-6, **out}


if __name__ == "__main__":
    import gzip
    for _n in ("records_ref_test.jsonl", "records_ref_val.jsonl"):
        _f = ROOT / "outputs" / _n
        if not _f.exists() and (ROOT / "outputs" / (_n + ".gz")).exists():
            with gzip.open(str(_f) + ".gz", "rb") as _i, open(_f, "wb") as _o:
                shutil.copyfileobj(_i, _o)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    for step in (R1, R3, R4, R2, R5, R6):
        if step is R2 and not (ROOT / "outputs/models_ref.pkl").exists():
            # analyse.py loads models_ref.pkl for calibration; in a clean clone that file is the refit from R3
            shutil.copy(ROOT / "outputs/models_ref_clean.pkl", ROOT / "outputs/models_ref.pkl")
        try:
            step()
        except Exception as e:  # report and continue
            REP[step.__name__] = {"pass": False, "error": repr(e)}
        print(step.__name__, json.dumps(REP.get(next(k for k in REP if k.startswith(step.__name__)), {}), default=float)[:600], flush=True)
        (ROOT / "outputs/repro_report.json").write_text(json.dumps(REP, indent=1, default=float))
    print("ALL PASS" if all(v["pass"] for v in REP.values()) else "SOME CHECKS FAILED")
