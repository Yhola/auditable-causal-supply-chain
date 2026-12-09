"""Compare every CSV/JSON file in results/ with a saved copy (default results_published/).
Numbers are compared with a relative tolerance of 1e-9; prints one line per file."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NEW, OLD = ROOT / "results", ROOT / (sys.argv[1] if len(sys.argv) > 1 else "results_published")


def flat(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, f"{p}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, f"{p}[{i}]")
    else:
        yield p, x


def same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return (np.isnan(a) and np.isnan(b)) if (isinstance(a, float) and np.isnan(a)) else bool(np.isclose(a, b, rtol=1e-9, atol=1e-9))
    return a == b


rows = []
for f in sorted(OLD.iterdir()):
    n = NEW / f.name
    if f.suffix not in (".csv", ".json") or f.name.startswith(("repro_report", "paper_check")):
        continue
    if not n.exists():
        rows.append((f.name, "missing in new run", "")); continue
    if n.stat().st_mtime <= f.stat().st_mtime + 1 and n.read_bytes() == f.read_bytes():
        status = "not rebuilt in this run (identical)"
    else:
        status = "rebuilt"
    if f.suffix == ".json":
        A, B = dict(flat(json.loads(f.read_text()))), dict(flat(json.loads(n.read_text())))
        bad = [k for k in A if k not in B or not same(A[k], B[k])]
        res = "IDENTICAL" if not bad and A.keys() == B.keys() else f"DIFFERS in {len(bad)} values, e.g. {bad[:3]}"
    else:
        a, b = pd.read_csv(f), pd.read_csv(n)
        if a.shape != b.shape or list(a.columns) != list(b.columns):
            res = f"DIFFERS in shape {a.shape} vs {b.shape}"
        else:
            num = a.select_dtypes("number").columns
            ok_num = np.allclose(a[num].to_numpy(float), b[num].to_numpy(float), rtol=1e-9, atol=1e-9, equal_nan=True) if len(num) else True
            oth = [c for c in a.columns if c not in num]
            ok_txt = a[oth].astype(str).equals(b[oth].astype(str))
            res = "IDENTICAL" if ok_num and ok_txt else "DIFFERS (values)"
    rows.append((f.name, status, res))
T = pd.DataFrame(rows, columns=["file", "status", "comparison with published file"])
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 90)
print(T.to_string(index=False))
nd = T["comparison with published file"].str.startswith(("DIFFERS", "missing")).sum()
print(f"\n{len(T) - nd} of {len(T)} files identical to the published results; {nd} differ.")
