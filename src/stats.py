"""Statistics: descriptive tables with case-level bootstrap 95% CIs, Friedman global test,
pairwise Wilcoxon signed-rank tests with Holm correction, matched-pairs rank-biserial effect sizes,
paired bootstrap for macro-F1 differences, risk-coverage curves. The case is the independent unit."""
import numpy as np, pandas as pd
from scipy import stats as st
from sklearn.metrics import f1_score

B = 10000
RNG = np.random.default_rng(20261012)


def boot_ci(x, fn=np.mean, b=B, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(x), (b, len(x)))
    v = fn(x[idx], axis=1) if fn in (np.mean, np.median) else np.array([fn(x[i]) for i in idx])
    return float(fn(x)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


LABELS = ["none", "natural_hazard", "port_disruption", "logistics_transport", "supplier_factory", "cyber_operational"]


def macro_f1(df):
    """Macro-F1 over the FIXED six-class ontology label set, identical for every system (comparable across systems)."""
    labs = LABELS
    return f1_score(df.true_class, df.pred_class, labels=labs, average="macro", zero_division=0)


def boot_group(df, fn, b=2000, seed=0):
    """Case-level bootstrap of a statistic computed on a frame (e.g., macro-F1); index-based for speed."""
    df = df.reset_index(drop=True)
    codes, ids = pd.factorize(df.case_id)
    order = np.argsort(codes, kind="stable"); starts = np.searchsorted(codes[order], np.arange(len(ids)))
    ends = np.r_[starts[1:], len(order)]
    groups = [order[s_:e_] for s_, e_ in zip(starts, ends)]
    t = df.true_class.to_numpy(); p = df.pred_class.to_numpy(); labs = LABELS
    f = lambda ix: f1_score(t[ix], p[ix], labels=labs, average="macro", zero_division=0)
    r = np.random.default_rng(seed); vals = []
    for _ in range(b):
        ix = np.concatenate([groups[i] for i in r.integers(0, len(groups), len(groups))])
        vals.append(f(ix))
    return float(f(np.arange(len(df)))), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def summary(df):
    rows = []
    for (sysn, cond), d in df.groupby(["system", "condition"]):
        mat = d[d.true_material]; non = d[~d.true_material]
        auto = d[d.decision == "AUTONOMOUS"]
        r = {"system": sysn, "condition": cond, "n": len(d), "macro_f1": macro_f1(d),
             "material_recall": mat.pred_material.mean() if len(mat) else np.nan,
             "false_alarm": non.pred_material.mean() if len(non) else np.nan,
             "aff_f1_material": mat.aff_f1.mean() if len(mat) else np.nan, "path_f1_material": mat.path_f1.mean() if len(mat) else np.nan,
             "effect_mae": d.effect_abs_err.mean(), "effect_mdae": d.effect_abs_err.median(), "effect_log_mae": d.effect_log_err.mean(),
             "cost": d.cost.mean(), "regret": d.regret.mean(), "regret_median": d.regret.median(), "fill": d.fill.mean(),
             "ttr": d.ttr.mean(), "act_rate": d.acts.mean(), "correct_rate": d.correct.mean(),
             "coverage": (d.decision == "AUTONOMOUS").mean(),
             "accepted_error": (1 - auto.correct.mean()) if len(auto) else np.nan,
             "incorrect_autonomy": ((d.decision == "AUTONOMOUS") & ~d.correct).mean(),
             "realised_regret": d.realised_regret.mean(), "latency_ms": 1000 * d.latency_s.mean()}
        for k in ("hallucination_rate", "contradiction_rate", "citation_correct", "fabricated_cited"):
            if k in d:
                r[k] = d[k].mean()
        rows.append(r)
    return pd.DataFrame(rows)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); adj[k] = min(1.0, run)
    return adj


def rank_biserial(diff):
    d = np.asarray(diff, float); d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = st.rankdata(np.abs(d)); return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def paired_tests(df, metric, ref, others, cond=None):
    d = df if cond is None else df[df.condition == cond]
    piv = d.pivot_table(index=["case_id", "condition"], columns="system", values=metric)
    piv = piv[[ref] + others].dropna()
    out = {"n_pairs": len(piv)}
    fr = st.friedmanchisquare(*[piv[c] for c in [ref] + others]) if len(others) >= 2 else None
    out["friedman_chi2"] = float(fr.statistic) if fr else np.nan; out["friedman_p"] = float(fr.pvalue) if fr else np.nan
    rows, ps = [], []
    for o in others:
        diff = piv[ref] - piv[o]
        w = st.wilcoxon(piv[ref], piv[o], zero_method="wilcox") if (diff != 0).any() else None
        p = float(w.pvalue) if w else 1.0; ps.append(p)
        m, lo, hi = boot_ci(diff.to_numpy())
        rows.append({"comparison": f"{ref} - {o}", "metric": metric, "mean_diff": m, "ci_lo": lo, "ci_hi": hi,
                     "wilcoxon_p": p, "rank_biserial": rank_biserial(diff)})
    adj = holm(ps)
    for r, a in zip(rows, adj):
        r["holm_p"] = float(a)
    out["pairs"] = rows
    return out


def paired_f1_test(df, ref, other, b=2000, seed=1):
    a = df[df.system == ref]; o = df[df.system == other]
    m = a.merge(o, on=["case_id", "condition"], suffixes=("_a", "_o")).reset_index(drop=True)
    codes, ids = pd.factorize(m.case_id)
    order = np.argsort(codes, kind="stable"); starts = np.searchsorted(codes[order], np.arange(len(ids)))
    ends = np.r_[starts[1:], len(order)]; groups = [order[s_:e_] for s_, e_ in zip(starts, ends)]
    t = m.true_class_a.to_numpy(); pa = m.pred_class_a.to_numpy(); po = m.pred_class_o.to_numpy()
    labs = LABELS
    f = lambda ix, p: f1_score(t[ix], p[ix], labels=labs, average="macro", zero_division=0)
    allix = np.arange(len(m)); obs = f(allix, pa) - f(allix, po)
    r = np.random.default_rng(seed); vals = []
    for _ in range(b):
        ix = np.concatenate([groups[i] for i in r.integers(0, len(groups), len(groups))])
        vals.append(f(ix, pa) - f(ix, po))
    vals = np.array(vals); p = 2 * min((vals <= 0).mean(), (vals >= 0).mean())
    return {"comparison": f"{ref} - {other}", "metric": "macro_f1", "mean_diff": float(obs),
            "ci_lo": float(np.percentile(vals, 2.5)), "ci_hi": float(np.percentile(vals, 97.5)), "boot_p": float(max(p, 1 / b))}


def risk_coverage(d):
    d = d.dropna(subset=["confidence"]).sort_values("confidence", ascending=False)
    n = len(d); out = []
    for k in range(1, n + 1):
        s = d.iloc[:k]; out.append({"coverage": k / n, "selective_error": 1 - s.correct.mean(), "tau": s.confidence.iloc[-1]})
    return pd.DataFrame(out)
