"""Shows exactly which values differ between results_published/ and results/ for every file that is not identical."""
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; A, B = ROOT / "results_published", ROOT / "results"


def flat(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, f"{p}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, f"{p}[{i}]")
    else:
        yield p, x


for f in sorted(A.iterdir()):
    g = B / f.name
    if not g.exists() or f.suffix not in (".csv", ".json") or f.name.startswith(("repro_report", "paper_check")):
        continue
    if f.suffix == ".json":
        x, y = dict(flat(json.loads(f.read_text()))), dict(flat(json.loads(g.read_text())))
        d = [(k, x[k], y.get(k)) for k in x if isinstance(x[k], (int, float)) and not np.isclose(x[k], y.get(k, np.nan), rtol=1e-9, atol=1e-9)]
        if d:
            print(f"\n{f.name}: {len(d)} values differ")
            for k, a, b in d:
                print(f"  {k}: published {a!r}  this run {b!r}  difference {b - a:+.3g}")
    else:
        x, y = pd.read_csv(f), pd.read_csv(g)
        if x.shape != y.shape:
            print(f"\n{f.name}: shape differs {x.shape} vs {y.shape}"); continue
        cols = [c for c in x.select_dtypes("number").columns if not np.allclose(x[c], y[c], rtol=1e-9, atol=1e-9, equal_nan=True)]
        if cols:
            print(f"\n{f.name}: columns that differ: {cols}")
            for c in cols:
                print(pd.DataFrame({"published": x[c], "this run": y[c]}).T.round(4).to_string())
