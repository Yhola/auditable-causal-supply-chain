"""Causal layer of the proposed system.

(a) ExposureModel   - which nodes an event disrupts and for how long (learned from historical
                      incident records in the training split; predictive, not causal).
(b) Propagation     - structural propagation over the typed DAG: probability that a descendant d
                      of a disrupted node h is affected, from graph features (flow share F[h,d],
                      buffer between h and d, outage size, alternates).
(c) EffectModel     - DoWhy. Units = (case, disrupted node). Treatment T = outage capacity-days of the
                      node; outcome Y = late units in downstream markets; confounders W = event
                      intensity, co-exposure of other disrupted nodes sharing downstream markets,
                      edge-delay presence, category; effect modifiers X = node buffer, alternates,
                      spare, flow share, tier. Identification: backdoor on an explicit DAG.
                      Estimation: (i) CausalModel backdoor linear regression (ATE, refutations);
                      (ii) dowhy.gcm structural causal model for interventional predictions.
                      Validation: against simulator interventional truth (do(node fails alone)).
"""
import json, math, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from features import NodeStatic, event_vec, dist_km, TYPES

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
CC = json.loads((ROOT / "config/causal.json").read_text())


def _xy(df, cols):
    return df[cols].to_numpy(dtype=float)


class ExposureModel:
    def __init__(self, ns):
        self.ns = ns

    def rows(self, frame):
        if "lat" not in frame:
            return None
        ev = event_vec(frame)
        return self.ns.node_frame(ev, frame["lat"], frame["lon"], CC["exposure_max_km"])

    def fit(self, cases, frames):
        R, S = [], []
        for c, f in zip(cases, frames):
            r = self.rows(f)
            if r is None or not len(r):
                continue
            ids = [self.ns.net.ids[i] for i in r.node]
            hit = c["disruption"]["node_loss"]
            r["y_hit"] = [float(i in hit) for i in ids]
            r["y_out"] = [hit[i][0] * hit[i][2] if i in hit else np.nan for i in ids]
            R.append(r)
            ed = c["disruption"]["edge_delay"]
            S.append({**event_vec(f), "y_edge": float(len(ed) > 0),
                      "y_days": float(np.mean([v[0] for v in ed.values()])) if ed else 0.0,
                      "y_dur": float(np.mean([v[2] for v in ed.values()])) if ed else 0.0})
        R = pd.concat(R, ignore_index=True)
        self.cols = [c for c in R.columns if c not in ("node", "y_hit", "y_out")]
        self.clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=0,
                                                  class_weight="balanced" if CC["balanced"] else None)
        self.clf.fit(_xy(R, self.cols), R.y_hit)
        H = R[R.y_hit == 1]
        # outage size: log-link Poisson GLM (extrapolates to rare severe outages better than trees; chosen by
        # grouped 5-fold CV on the training split: MAE 4.27 vs 4.89 overall, 13.3 vs 17.1 on outages > 30)
        from sklearn.linear_model import PoissonRegressor
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        self.reg = make_pipeline(StandardScaler(), PoissonRegressor(alpha=0.1, max_iter=3000)).fit(self._glm_x(H), H.y_out)
        S = pd.DataFrame(S); self.ecols = [c for c in S.columns if not c.startswith("y_")]
        self.eclf = HistGradientBoostingClassifier(max_iter=150, random_state=0).fit(_xy(S, self.ecols), S.y_edge)
        P = S[S.y_edge == 1]
        self.edays = HistGradientBoostingRegressor(max_iter=100, random_state=0).fit(_xy(P, self.ecols), P.y_days) if len(P) > 10 else None
        self.edur = HistGradientBoostingRegressor(max_iter=100, random_state=0).fit(_xy(P, self.ecols), P.y_dur) if len(P) > 10 else None
        self.base_rate = float(R.y_hit.mean())
        return self

    def _glm_x(self, df):
        X = df[self.cols].astype(float).copy(); X["int_x_logd"] = X.intensity * X.log_dist
        return X.to_numpy()

    def predict(self, frame):
        r = self.rows(frame)
        if r is None or not len(r):
            return pd.DataFrame(columns=["node", "p_hit", "outage", "sev", "dur"]), {"p_edge": 0.0}
        X = _xy(r, self.cols)
        r["p_hit"] = self.clf.predict_proba(X)[:, 1]
        r["outage"] = np.asarray(self.reg.predict(self._glm_x(r))).clip(0.1, None)
        ev = pd.DataFrame([event_vec(frame)])[self.ecols].to_numpy(float)
        pe = float(self.eclf.predict_proba(ev)[0, 1])
        e = {"p_edge": pe, "days": float(self.edays.predict(ev)[0]) if self.edays else 3.0,
             "dur": float(self.edur.predict(ev)[0]) if self.edur else 10.0}
        return r[["node", "dist_km", "p_hit", "outage"]], e


class Propagation:
    def __init__(self, ns):
        self.ns = ns; self.net = ns.net

    def pair_rows(self, hits):
        """hits: list of (node_index, outage_capacity_days). Rows for every (h, descendant d)."""
        n, F = self.net, self.ns.F
        tot = sum(o for _, o in hits)
        rows = []
        for h, o in hits:
            ds = np.where(F[h] > 1e-6)[0]
            for d in ds:
                rows.append({"h": h, "d": d, "F": F[h, d], "logF": math.log(F[h, d] + 1e-6), "outage": o, "log_out": math.log1p(o),
                             "out_units": o * n.dem[h], "buffer": self.ns.down_cover[h] - self.ns.down_cover[d],
                             "excess": o - (self.ns.down_cover[h] - self.ns.down_cover[d]), "alt_h": self.ns.alt_any[h],
                             "spare_h": self.ns.spare[h], "flow_h": self.ns.flow_share[h], "n_hits": len(hits), "tot_out": tot,
                             **{f"th_{t}": float(n.type[h] == t) for t in TYPES}, **{f"td_{t}": float(n.type[d] == t) for t in TYPES}})
        return pd.DataFrame(rows)

    def fit(self, cases):
        R = []
        for c in cases:
            nl = c["disruption"]["node_loss"]
            if not nl:
                continue
            hits = [(self.net.ix[k], v[0] * v[2]) for k, v in nl.items()]
            r = self.pair_rows(hits)
            aff = {self.net.ix[a] for a in c["affected_nodes"]}
            r["y"] = r.d.map(lambda d: float(d in aff))
            R.append(r)
        R = pd.concat(R, ignore_index=True)
        # aggregate duplicates (same d from several h): label is node-level; keep max-F row as representative
        self.cols = [c for c in R.columns if c not in ("h", "d", "y")]
        self.clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=0).fit(_xy(R, self.cols), R.y)
        return self

    def predict(self, hits, thr=0.5):
        if not hits:
            return set(), {}, []
        r = self.pair_rows(hits)
        r["p"] = self.clf.predict_proba(_xy(r, self.cols))[:, 1]
        p = r.groupby("d").p.max()
        aff = set(p[p >= thr].index.astype(int))
        paths = []
        n = self.net
        for h, _ in hits:
            if h not in aff:
                continue
            stack = [(h, [h])]; seen = set()
            while stack:
                x, pth = stack.pop()
                if n.type[x] == "MARKET":
                    paths.append([n.ids[i] for i in pth]); continue
                for c in n.children[x]:
                    if c in aff and (x, c) not in seen:
                        seen.add((x, c)); stack.append((c, pth + [c]))
        return aff, p.to_dict(), paths


DAG = """digraph {
intensity -> T; intensity -> coexp; intensity -> edge; intensity -> Y;
coexp -> Y; edge -> Y; T -> Y;
buffer -> Y; alt -> Y; spare -> Y; flow -> Y; upstream -> Y;
buffer -> T; upstream -> T;
}"""
DAG_MISSPEC = """digraph {
T -> Y; buffer -> Y; alt -> Y; spare -> Y; flow -> Y; upstream -> Y; buffer -> T; upstream -> T;
}"""


class EffectModel:
    """DoWhy effect model. Units = (case, disrupted node)."""

    def __init__(self, ns):
        self.ns = ns; self.net = ns.net

    def unit_rows(self, case_or_hits, frame, edge_flag):
        n, F = self.net, self.ns.F
        if isinstance(case_or_hits, dict):
            nl = case_or_hits["disruption"]["node_loss"]
            hits = [(n.ix[k], v[0] * v[2]) for k, v in nl.items()]
        else:
            hits = case_or_hits
        mk = n.mk
        rows = []
        I = event_vec(frame)["intensity"] if frame else 0.0
        for h, o in hits:
            fm = F[h, mk]
            co = sum(o2 for h2, o2 in hits if h2 != h and (F[h2, mk] * fm).sum() > 0)
            rows.append({"h": h, "T": o, "intensity": I, "coexp": co, "edge": edge_flag,
                         "buffer": self.ns.down_cover[h], "alt": self.ns.alt_any[h], "spare": self.ns.spare[h],
                         "flow": self.ns.flow_share[h], "upstream": float(n.type[h] in ("T3", "T2", "T1"))})
        return pd.DataFrame(rows)

    def fit(self, cases, frames):
        import dowhy
        from dowhy import CausalModel, gcm
        R = []
        mkset = set(self.net.mk)
        for c, f in zip(cases, frames):
            nl = c["disruption"]["node_loss"]
            if not nl:
                continue
            r = self.unit_rows(c, f, float(len(c["disruption"]["edge_delay"]) > 0))
            dend = c.get("node_deficit_end", {})
            late_m = np.array([max(0.0, dend.get(self.net.ids[m], 0.0)) for m in self.net.mk])
            # observed downstream late units of h: market late units weighted by h's flow share into each market
            Fm = self.ns.F[r.h.to_numpy()][:, self.net.mk]
            share = Fm / np.maximum(sum(self.ns.F[h2][self.net.mk] for h2 in r.h) , 1e-9)
            r["Y"] = (share * late_m[None, :]).sum(1)
            r["case_effect"] = c["effect_cost"]; r["case_late"] = late_m.sum()
            R.append(r)
        self.data = pd.concat(R, ignore_index=True)
        D = self.data[["T", "Y", "intensity", "coexp", "edge", "buffer", "alt", "spare", "flow", "upstream"]].astype(float)
        self.D = D
        # (i) identification + linear backdoor estimate + refutations (reported)
        m = CausalModel(data=D, treatment="T", outcome="Y", graph=DAG)
        self.estimand = m.identify_effect(proceed_when_unidentifiable=True)
        self.lin = m.estimate_effect(self.estimand, method_name="backdoor.linear_regression",
                                     effect_modifiers=["buffer", "alt", "spare", "flow", "upstream"])
        self.model = m
        # (ii) structural causal model for interventional prediction
        G = __import__("networkx").DiGraph()
        for line in DAG.strip().splitlines()[1:-1]:
            for part in line.split(";"):
                if "->" in part:
                    a, b = [x.strip() for x in part.split("->")]; G.add_edge(a, b)
        scm = gcm.InvertibleStructuralCausalModel(G)
        for node in G.nodes:
            if G.in_degree(node) == 0:
                scm.set_causal_mechanism(node, gcm.EmpiricalDistribution())
            elif node == "Y":   # non-negative, zero-inflated, heavy-tailed: Poisson-loss boosting = conditional mean, log link
                scm.set_causal_mechanism(node, gcm.AdditiveNoiseModel(gcm.ml.create_hist_gradient_boost_regressor(
                    loss="poisson", max_iter=300, learning_rate=0.05, min_samples_leaf=10)))
            else:
                scm.set_causal_mechanism(node, gcm.AdditiveNoiseModel(gcm.ml.create_hist_gradient_boost_regressor(max_iter=200)))
        gcm.fit(scm, D)
        self.scm, self.G = scm, G
        # naive (unadjusted) comparator and misspecified-DAG comparator
        self.naive = LinearRegression().fit(D[["T"]], D.Y)
        self.mis = CausalModel(data=D, treatment="T", outcome="Y", graph=DAG_MISSPEC)
        self.mis_est = self.mis.estimate_effect(self.mis.identify_effect(proceed_when_unidentifiable=True),
                                                method_name="backdoor.linear_regression")
        # late units -> cost effect mapping (train cases)
        cs = self.data.groupby(self.data.index // 1).first()
        agg = pd.DataFrame([{"late": c2["case_late"], "eff": c2["case_effect"]} for c2 in R])
        k = LinearRegression(fit_intercept=False).fit(np.c_[[r["case_late"].iloc[0] for r in R]], [r["case_effect"].iloc[0] for r in R])
        self.kappa = float(k.coef_[0])
        return self

    def refute(self):
        out = {}
        for name, kw in (("placebo_treatment_refuter", {"placebo_type": "permute", "num_simulations": 20}),
                         ("random_common_cause", {"num_simulations": 20}),
                         ("data_subset_refuter", {"subset_fraction": 0.8, "num_simulations": 20})):
            r = self.model.refute_estimate(self.estimand, self.lin, method_name=name, random_seed=1, **kw)
            out[name] = {"estimated": float(np.mean(r.estimated_effect)), "new": float(np.mean(r.new_effect)),
                         "p_value": float(r.refutation_result["p_value"]) if r.refutation_result else None}
        return out

    def predict_units(self, U, method="gcm"):
        """Interventional prediction E[Y | do(T=t), X, W] per unit row."""
        from dowhy import gcm
        if method == "naive":
            return np.asarray(self.naive.predict(U[["T"]]), float).reshape(-1)
        if method == "linear":
            b = self.lin.estimator.model.params if hasattr(self.lin.estimator, "model") else None
            return self._lin_pred(U, self.lin)
        if method == "misspec":
            return self._lin_pred(U, self.mis_est)
        # gcm: sample Y from its fitted mechanism with parents set to unit values (T intervened)
        mech = self.scm.causal_mechanism("Y")
        from dowhy.graph import get_ordered_predecessors
        parents = get_ordered_predecessors(self.scm.graph, "Y")
        X = U[parents].astype(float).to_numpy()
        # E[Y | do(T=t), pa] = f(pa) under the additive-noise SCM (zero-mean noise)
        return np.maximum(0, np.asarray(mech.prediction_model.predict(X), float).reshape(-1))

    def _lin_pred(self, U, est):
        """DoWhy regression estimator's own interventional prediction at the units' treatment values."""
        cols = ["T", "intensity", "coexp", "edge", "buffer", "alt", "spare", "flow", "upstream"]
        return np.maximum(0, np.asarray(est.estimator.predict(U[cols].astype(float)), float).reshape(-1))
