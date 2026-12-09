"""Systems under test (non-LLM part) and the proposed pipeline with a pluggable front end.

A  rule        - keyword/regex extraction, fixed hazard radii, playbook action. No confidence.
B  ml          - LightGBM-style (sklearn HistGradientBoosting) predict-then-select: impact-class
                 classifier, node-affected classifier, effect regressor, lever-benefit regressor.
E  proposed    - Risk extraction (front end: deterministic parser here, LLM in Colab) -> Audit ->
                 Causal (exposure, propagation, DoWhy effect) -> Logistics impact -> Response
                 (OR-Tools MILP + twin verification) -> calibrated confidence -> abstain/escalate.
Ablations of E: no_causal, no_audit, no_retrieval, no_optimiser, no_verify, no_abstention.
C/D (single LLM, non-causal multi-agent) live in llm_systems.py and run in Colab.
"""
import json, math, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from twin import Action, Disruption, SIMCFG
from features import NodeStatic, event_vec, dist_km, TYPES, CATS
from extract import extract_claims, resolve_naive, audit
from causal import ExposureModel, Propagation, EffectModel, CC
import optimiser as OPT
import cases as CS

ROOT = Path(__file__).resolve().parents[1]
MAT = json.loads((ROOT / "config/benchmark.json").read_text())["material_cost"]
CLASSES = ["none"] + CATS


def out_record(case, cond, system, **kw):
    r = {"case_id": case["case_id"], "condition": cond, "system": system, "frame": {}, "claims": [], "material": False,
         "impact_class": "none", "affected_nodes": [], "causal_paths": [], "effect_estimate": 0.0, "action_key": "hold",
         "confidence": None, "decision": "AUTONOMOUS", "audit_signals": {}, "latency_s": 0.0}
    r.update(kw)
    return r


def playbook_levers(net, nodes, aff=()):
    lv = []
    for i in nodes:
        t = net.type[i]
        if t in ("T1", "T2", "T3") and (net.alt_src[(net.src == i) & (net.mode == "supply")] >= 0).any():
            lv.append(("alt", net.ids[i]))
        elif t == "PLANT":
            lv.append(("shift", net.ids[i]))
        elif t in ("PORT_EXP", "PORT_IMP"):
            lv.append(("divert", net.ids[i]))
        elif t == "WH":
            lv.append(("realloc", net.ids[i]))
        elif t == "DC":
            w = net.wd_wh[np.where(net.wd_dc == i)[0][0]]; lv.append(("realloc", net.ids[w]))
    return sorted(set(lv))


# ----------------------------------------------------------------------------------- A: rule
RULE_R = {"EQ": [(7.0, 150), (6.5, 80), (6.0, 40), (0, 20)], "TC": {"Red": 250, "Orange": 150, "Green": 60},
          "FL": {"Red": 200, "Orange": 120, "Green": 50}, "VO": 40, "WF": 40}
NEAREST = {"port_disruption": (("PORT_EXP", "PORT_IMP"), 150), "supplier_factory": (("T1", "T2", "T3", "PLANT"), 100),
           "cyber_operational": (("T1", "PLANT", "PORT_EXP", "PORT_IMP", "WH", "DC"), 150)}


def rule_exposed(net, f):
    if "lat" not in f:
        return []
    d = dist_km(net, f["lat"], f["lon"])
    c = f.get("category") or ("natural_hazard" if f.get("subtype") else None)
    if c == "natural_hazard":
        st = f.get("subtype", "EQ")
        if st == "EQ":
            m = float(f.get("magnitude") or 5.5); r = next(rr for mm, rr in RULE_R["EQ"] if m >= mm)
        elif st in ("TC", "FL"):
            r = RULE_R[st].get(f.get("alert"), 50)
        else:
            r = RULE_R.get(st, 40)
        return [int(i) for i in np.where((d <= r) & (net.type != "MARKET"))[0]]
    if c in NEAREST:
        ts, r = NEAREST[c]
        el = np.where(np.isin(net.type, ts) & (d <= r))[0]
        return [int(el[np.argmin(d[el])])] if len(el) else []
    return []


def run_rule(net, case, items, cond, gaz):
    t = time.time()
    claims = extract_claims(items, gaz); f = resolve_naive(claims)
    ex = rule_exposed(net, f) if f.get("status") != "normal" else []
    lv = playbook_levers(net, ex)
    eff = float(sum(net.dem[i] * 7 * 5.0 for i in ex))
    return out_record(case, cond, "A_rule", frame=f, claims=claims, material=bool(ex),
                      impact_class=(f.get("category") or "natural_hazard") if ex else "none",
                      affected_nodes=[net.ids[i] for i in ex], effect_estimate=eff,
                      action_key=OPT.to_action(lv).key(), latency_s=time.time() - t)


# ----------------------------------------------------------------------------------- B: ML
def geo_feats(net, f):
    v = {}
    if "lat" in f:
        d = dist_km(net, f["lat"], f["lon"])
        for t in TYPES[:-1]:
            dd = d[net.type == t]
            v[f"min_{t}"] = float(np.log1p(dd.min()))
            for r in (100, 300):
                v[f"n{r}_{t}"] = float((dd <= r).sum())
    else:
        for t in TYPES[:-1]:
            v[f"min_{t}"] = 10.0; v[f"n100_{t}"] = 0.0; v[f"n300_{t}"] = 0.0
    return v


class MLBaseline:
    def __init__(self, net, ns):
        self.net, self.ns = net, ns
        self.exp = ExposureModel(ns)

    def case_x(self, f):
        return {**event_vec(f), **geo_feats(self.net, f)}

    def fit(self, cases, frames):
        X = pd.DataFrame([self.case_x(f) for f in frames]); self.ccols = list(X.columns)
        y = [CLASSES.index(c["impact_class"]) for c in cases]
        self.cls = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=0).fit(X, y)
        self.effr = HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(X, [math.log1p(max(c["effect_cost"], 0)) for c in cases])
        # node-affected classifier on event-node rows (affected truth, not just hit)
        R = []
        for c, f in zip(cases, frames):
            r = self.exp.rows(f)
            if r is None or not len(r):
                continue
            aff = set(c["affected_nodes"])
            r["y"] = [float(self.net.ids[i] in aff) for i in r.node]
            R.append(r)
        R = pd.concat(R, ignore_index=True); self.ncols = [c for c in R.columns if c not in ("node", "y")]
        self.ncls = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=0).fit(R[self.ncols], R.y)
        # lever benefit regressor: train-case candidate levers (single-lever actions evaluated in truth)
        L = []
        for c, f in zip(cases, frames):
            hold = c["actions"]["hold"]["total_cost"]
            x = self.case_x(f)
            for k, v in c["actions"].items():
                if k == "hold" or ";" in k or k.count(",") > 0 and not k.startswith(("expedite", "realloc")):
                    continue
                lev, nodes = k.split(":")
                nd = nodes.split(",")[0]
                L.append({**x, **{f"lev_{l}": float(lev == l) for l in ("alt", "divert", "expedite", "realloc", "shift")},
                          **{f"lt_{t}": float(self.net.type[self.net.ix[nd]] == t) for t in TYPES},
                          "n_nodes": len(nodes.split(",")), "y": hold - v["total_cost"]})
        L = pd.DataFrame(L).fillna(0); self.lcols = [c for c in L.columns if c != "y"]
        self.lreg = HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(L[self.lcols], L.y)
        return self

    def run(self, case, items, cond, gaz):
        t = time.time(); net = self.net
        claims = extract_claims(items, gaz); f = resolve_naive(claims)
        x = pd.DataFrame([self.case_x(f)])[self.ccols]
        cl = CLASSES[int(self.cls.predict(x)[0])]
        eff = float(np.expm1(self.effr.predict(x)[0]))
        aff = []
        r = self.exp.rows(f)
        if cl != "none" and r is not None and len(r):
            p = self.ncls.predict_proba(r[self.ncols])[:, 1]
            aff = [int(i) for i, pp in zip(r.node, p) if pp >= 0.5]
        # candidate levers from predicted affected nodes, choose those with positive predicted benefit
        lv = []
        if cl != "none":
            cand = playbook_levers(net, aff)
            whs = sorted({l[1] for l in cand if l[0] == "realloc"})
            cand += [("expedite", w) for w in whs]
            xs = self.case_x(f)
            for lev, nd in cand:
                row = {**xs, **{f"lev_{l}": float(lev == l) for l in ("alt", "divert", "expedite", "realloc", "shift")},
                       **{f"lt_{tt}": float(net.type[net.ix[nd]] == tt) for tt in TYPES}, "n_nodes": 1}
                if self.lreg.predict(pd.DataFrame([row]).reindex(columns=self.lcols, fill_value=0))[0] > 0:
                    lv.append((lev, nd))
        return out_record(case, cond, "B_ml", frame=f, claims=claims, material=cl != "none", impact_class=cl,
                          affected_nodes=[net.ids[i] for i in aff], effect_estimate=eff if cl != "none" else 0.0,
                          action_key=OPT.to_action(lv).key(), latency_s=time.time() - t)


# ----------------------------------------------------------------------------------- E: proposed
class Proposed:
    def __init__(self, net, ns, analog=None):
        self.net, self.ns, self.analog = net, ns, analog
        self.exp = ExposureModel(ns); self.prop = Propagation(ns); self.eff = EffectModel(ns)
        self.calib = None; self.tau = 0.0

    def fit(self, cases, frames):
        self.exp.fit(cases, frames); self.prop.fit(cases); self.eff.fit(cases, frames)
        # severity / duration split for twin verification (train incident records)
        S = [v for c in cases for v in c["disruption"]["node_loss"].values()]
        self.mean_sev = float(np.mean([v[0] for v in S])) if S else 0.6
        # edge-delay pathway: effect of transport delays without node outage (train cases with edge delays only)
        X, y = [], []
        for c, f in zip(cases, frames):
            if c["disruption"]["edge_delay"] and not c["disruption"]["node_loss"]:
                X.append({**event_vec(f), **geo_feats(self.net, f)}); y.append(max(c["effect_cost"], 0.0))
        self.ecols = list(X[0].keys()) if X else []
        self.edge_reg = HistGradientBoostingRegressor(loss="poisson", max_iter=200, random_state=0).fit(pd.DataFrame(X)[self.ecols], y) if len(X) > 20 else None
        # naive association model for the no_causal ablation: Y ~ outage only (no adjustment)
        return self

    def estimate(self, frame, ablate=()):
        net = self.net
        if "no_causal" in ablate:
            ex = rule_exposed(net, frame)
            hits = [(i, 7.0) for i in ex]
            aff = set(ex) | {c for i in ex for c in net.children[i]}
            U = self.eff.unit_rows(hits, frame, 0.0) if hits else None
            late = dict(zip(U.h, self.eff.predict_units(U, "naive"))) if hits else {}
            return {"hits": hits, "cand": hits, "p_hit": {i: 1.0 for i in ex}, "dur": {i: 10.0 for i in ex}, "affected": aff, "paths": [],
                    "late": late, "edge": {"p_edge": 0.0}, "p_aff": {}}
        P, E = self.exp.predict(frame)
        cat = frame.get("category")
        P = P.sort_values("p_hit", ascending=False)
        thr = CC["hit_threshold"]
        if cat in ("port_disruption", "supplier_factory", "cyber_operational"):
            sel = P.head(1); sel = sel[sel.p_hit >= thr]
        else:
            sel = P[P.p_hit >= thr]
        if frame.get("status") == "normal":
            sel = sel.iloc[0:0]
        hits = [(int(r.node), float(r.outage)) for r in sel.itertuples()]
        # expected-loss candidates: all nodes with p_hit >= cand threshold (one node for localised event classes)
        cand = P[P.p_hit >= CC["candidate_threshold"]].head(CC["max_candidates"])
        if cat in ("port_disruption", "supplier_factory", "cyber_operational"):
            cand = cand.head(1)
        if frame.get("status") == "normal":
            cand = cand.iloc[0:0]
        dur = {int(r.node): float(max(1.0, r.outage / max(self.mean_sev, 0.1))) for r in cand.itertuples()}
        aff, p_aff, paths = self.prop.predict(hits, CC["affected_threshold"])
        late = {}
        if len(cand):
            ch = [(int(r.node), float(r.outage)) for r in cand.itertuples()]
            ph = dict(zip(cand.node.astype(int), cand.p_hit))
            U = self.eff.unit_rows([(h, ph[h] * o) for h, o in ch], frame, float(E["p_edge"] >= 0.5))
            U["T"] = [o for _, o in ch]                       # do(T = predicted outage); co-exposure is expected
            late = {int(h): float(ph[int(h)] * y) for h, y in zip(U.h, self.eff.predict_units(U, "gcm"))}
            hits_lv = ch
        else:
            hits_lv = []
        return {"hits": hits, "cand": hits_lv, "p_hit": dict(zip(P.node.astype(int), P.p_hit)), "dur": dur, "affected": aff,
                "paths": paths, "late": late, "edge": E, "p_aff": p_aff, "p_top": float(P.p_hit.max()) if len(P) else 0.0}

    def est_disruptions(self, est, frame, case_id, n_scen):
        """Exposure-uncertainty scenarios: each candidate node fails with its predicted probability;
        the edge-delay pathway is included with its predicted probability (seeded per case)."""
        import zlib
        net = self.net; rng = np.random.default_rng(zlib.crc32(("scen:" + case_id).encode()))
        near = set()
        if "lat" in frame:
            near = set(np.where(dist_km(net, frame["lat"], frame["lon"]) <= 300)[0])
        out = []
        # comonotone sampling: one latent severity u per scenario; node h fails iff u < p_h (captures joint tails)
        us = (np.arange(n_scen) + rng.random()) / n_scen
        for u in us:
            nl, ed = {}, {}
            for h, o in est["cand"]:
                if u < est["p_hit"].get(h, 1.0):
                    du = est["dur"].get(h, 10.0); sev = float(np.clip(o / du, 0.05, 1.0))
                    nl[net.ids[h]] = [sev, 0, int(round(du)), 10]
            if near and u < est["edge"].get("p_edge", 0.0):
                for e in range(net.nE):
                    if net.src[e] in near or net.dst[e] in near:
                        ed[e] = [int(max(1, round(est["edge"].get("days", 3)))), 0, int(max(1, round(est["edge"].get("dur", 10))))]
            out.append(Disruption(nl, ed))
        return out

    def run(self, case, items, cond, gaz, claims=None, front="parser", ablate=(), system="E_proposed"):
        t = time.time(); net = self.net
        claims = extract_claims(items, gaz) if claims is None else claims
        if "no_audit" in ablate:
            frame, sig, lab = resolve_naive(claims), {}, []
        else:
            frame, sig, lab = audit(claims, items)
        est = self.estimate(frame, ablate)
        late_tot = float(sum(est["late"].values()))
        edge_eff = 0.0
        if getattr(self, "edge_reg", None) is not None and "no_causal" not in ablate and frame.get("status") != "normal":
            edge_eff = est["edge"].get("p_edge", 0.0) * float(self.edge_reg.predict(
                pd.DataFrame([{**event_vec(frame), **geo_feats(self.net, frame)}])[self.ecols])[0])
        effect = self.eff.kappa * late_tot + edge_eff
        material = effect >= MAT
        action, margin, vres = Action(), 0.0, {}
        trigger = material or est.get("p_top", 0.0) >= CC["hit_threshold"] or est["edge"].get("p_edge", 0.0) >= 0.5
        if "no_causal" in ablate:
            trigger = material
        if trigger:
            if "no_optimiser" in ablate:
                action = OPT.to_action(playbook_levers(net, [h for h, _ in (est["hits"] or est["cand"][:1])])) if material else Action()
            else:
                levers, pools, tl = OPT.build_levers(net, self.ns, est["cand"], est["late"], est["dur"], est["affected"], self.eff.kappa)
                plans = OPT.solve(levers, pools, tl, self.eff.kappa, k_best=OPT.OC["k_best"])
                cov = playbook_levers(net, [h for h, _ in est["cand"] if est["p_hit"].get(h, 0) >= OPT.OC["coverage_p"]])
                if cov and all(sorted(p["levers"]) != cov for p in plans):
                    plans.append({"levers": cov, "obj": None, "status": "coverage"})
                if "no_verify" in ablate:
                    action = OPT.to_action(plans[0]["levers"]) if (plans and material) else Action()
                else:
                    seeds = CS.plan_seeds(case["case_id"], OPT.OC["planning_reps"])
                    scen = self.est_disruptions(est, frame, case["case_id"], OPT.OC["scenarios"])
                    action, vres, margin = OPT.verify(net, scen, plans, seeds)
                    twin_eff = vres["hold"]["mean"] - OPT.baseline_cost(net, seeds)
                    effect = max(effect, twin_eff)          # mechanistic counterfactual (twin) effect estimate
                    material = effect >= MAT
                    if not material:
                        action = Action()
        cat = frame.get("category") or ("natural_hazard" if frame.get("subtype") else "none")
        an = {}
        if self.analog is not None and "no_retrieval" not in ablate:
            an = self.analog.query(" ".join(f"{i['title']}. {i['text']}" for i in items))
        feats = self.conf_features(sig, est, effect, margin, vres, material, an, frame)
        rec = out_record(case, cond, system, frame=frame, claims=claims if front == "parser" else claims,
                         material=bool(material), impact_class=cat if material else "none",
                         affected_nodes=[net.ids[i] for i in sorted(est["affected"])] if material else [],
                         causal_paths=est["paths"] if material else [], effect_estimate=float(effect),
                         action_key=action.key(), audit_signals=sig, latency_s=time.time() - t,
                         conf_features=feats, audit_labels=[{k: v for k, v in l.items() if k != "cred"} for l in lab],
                         analog_ids=an.get("analog_ids", []), ablation=list(ablate), front_end=front)
        return rec

    @staticmethod
    def conf_features(sig, est, effect, margin, vres, material, an, frame):
        ph = [est["p_hit"].get(h, 0) for h, _ in est["hits"]]
        f = {"support_ratio": sig.get("support_ratio", 1.0), "contradiction_ratio": sig.get("contradiction_ratio", 0.0),
             "unsupported_ratio": sig.get("unsupported_ratio", 0.0), "quarantined": float(sig.get("quarantined", 0)),
             "conflict": float(sig.get("conflict", 0)), "max_cred": sig.get("max_cred", 0.6),
             "has_coords": float("lat" in frame), "gazetteer_loc": float(bool(frame.get("loc_from_gazetteer"))),
             "p_top": est.get("p_top", 0.0), "p_hit_mean": float(np.mean(ph)) if ph else 0.0, "n_hits": float(len(ph)),
             "log_effect": math.log1p(max(effect, 0)), "material": float(material),
             "log_margin": math.log1p(max(margin, 0)), "verify_cv": 0.0, "near_threshold": float(abs(math.log1p(max(effect, 0)) - math.log1p(MAT)) < 1.0)}
        if vres:
            b = min(vres.values(), key=lambda v: v["mean"]); f["verify_cv"] = b["std"] / max(b["mean"], 1)
        f["analog_material"] = an.get("analog_material", -1.0); f["analog_log_effect"] = an.get("analog_log_effect", -1.0)
        f["analog_sim"] = an.get("analog_sim", -1.0)
        f["analog_disagree"] = abs(f["analog_material"] - f["material"]) if an else -1.0
        return f

    # ---- calibration (validation split only)
    FEATS = None

    def fit_confidence(self, recs, correct, use_analog=True, target_err=0.10):
        cols = [k for k in recs[0]["conf_features"] if use_analog or not k.startswith("analog")]
        X = np.array([[r["conf_features"][k] for k in cols] for r in recs]); y = np.array(correct, dtype=int)
        self.cal_cols = cols
        self.calib = LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
        p = self.calib.predict_proba(X)[:, 1]
        # threshold: largest coverage with accepted-decision error <= target on validation
        best = 0.0
        for tau in np.unique(np.r_[0.0, p]):
            acc = p >= tau
            if acc.sum() == 0:
                continue
            err = 1 - y[acc].mean()
            if err <= target_err:
                best = tau; break
        else:
            best = 1.01
        self.tau = float(best)
        return self.tau

    def apply_confidence(self, rec, abstain=True):
        x = np.array([[rec["conf_features"].get(k, 0.0) for k in self.cal_cols]])
        p = float(self.calib.predict_proba(x)[0, 1])
        rec["confidence"] = p
        rec["decision"] = "ESCALATE" if (abstain and p < self.tau) else "AUTONOMOUS"
        return rec
