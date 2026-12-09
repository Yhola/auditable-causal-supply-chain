"""Build the stress-test inputs from the reference study (run once, before any scenario simulation).
  network_sensA/B/C : copies of network_ref; cover_days x0.5 for A and C; sim_override.json records the scenario
                      (its backorder_mult is the ONLY place the backorder-cost change is applied, see twin.Network)
  network_sensBase  : unchanged copy of network_ref used to score the baseline without touching the main benchmark files
  CASE_sensA/B/C    : the 400 cases of CASE_small (all 209 exposed test cases + 191 others), rows taken from CASE_ref
  cases/sensBase    : copies of the reference truth files for those 400 cases
python src/make_scenarios.py [--check]   (--check rebuilds into a temp folder and compares with the committed files)"""
import json, shutil, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; P = ROOT / "data/processed"
SC = {"sensA": (0.5, 1.0), "sensB": (1.0, 2.0), "sensC": (0.5, 2.0)}


def build(out):
    ref = P / "network_ref"; ids = pd.read_csv(P / "CASE_small.csv").case_id
    rows = pd.read_csv(P / "CASE_ref.csv").set_index("case_id").loc[ids].reset_index()
    for tag, (buf, bo) in SC.items():
        d = out / f"network_{tag}"; d.mkdir(parents=True, exist_ok=True)
        for f in ("edges.csv", "validation.json"):
            shutil.copy(ref / f, d / f)
        N = pd.read_csv(ref / "nodes.csv", index_col=0); N["cover_days"] = N.cover_days * buf; N.to_csv(d / "nodes.csv")
        (d / "sim_override.json").write_text(json.dumps({"scenario": tag, "buffer_mult": buf, "backorder_mult": bo,
                                                          "note": "prespecified stress test of frozen policies"}, indent=1))
        rows.to_csv(out / f"CASE_{tag}.csv", index=False)
    d = out / "network_sensBase"; d.mkdir(parents=True, exist_ok=True)
    for f in ("edges.csv", "nodes.csv", "validation.json"):
        shutil.copy(ref / f, d / f)
    c = out / "cases/sensBase"; c.mkdir(parents=True, exist_ok=True)
    for cid in ids:
        shutil.copy(P / "cases/ref" / f"{cid}.json", c / f"{cid}.json")


def check():
    t = Path(tempfile.mkdtemp()); build(t); bad = []
    for tag in list(SC) + ["sensBase"]:
        for f in ("nodes.csv", "edges.csv"):
            a, b = pd.read_csv(t / f"network_{tag}" / f), pd.read_csv(P / f"network_{tag}" / f)
            num = a.select_dtypes("number").columns
            if a.shape != b.shape or not np.allclose(a[num].fillna(0), b[num].fillna(0), rtol=1e-9, atol=1e-9):
                bad.append(f"network_{tag}/{f}")
        if tag != "sensBase":
            if json.loads((t / f"network_{tag}/sim_override.json").read_text()) != json.loads((P / f"network_{tag}/sim_override.json").read_text()):
                bad.append(f"{tag} override")
            a, b = pd.read_csv(t / f"CASE_{tag}.csv"), pd.read_csv(P / f"CASE_{tag}.csv")
            if list(a.case_id) != list(b.case_id) or not np.allclose(a.nearest_node_km, b.nearest_node_km, atol=1e-9):
                bad.append(f"CASE_{tag}")
    print("PASS" if not bad else "FAIL " + ", ".join(bad)); return not bad


if __name__ == "__main__":
    sys.exit(0 if check() else 1) if "--check" in sys.argv else build(P)
