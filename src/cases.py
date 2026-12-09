"""Phase 4: CASE table and simulator ground truth.

A case = one public event mapped onto a network. Hidden truth (hazard.py) -> disruption ->
paired SimPy runs under common random numbers:
  baseline (no disruption), hold (disruption, no mitigation), candidate mitigations.
Truth recorded per case: material-impact flag, impact class, directly hit nodes, affected nodes
(throughput drop), causal paths (hit node -> affected market), disruption effect on cost, and
outcomes of the candidate action set used for the reference action and regret.
"""
import hashlib, json, sys, itertools, os
from pathlib import Path
import numpy as np, pandas as pd
from twin import Network, Disruption, Action, simulate, SIMCFG
import hazard

ROOT = Path(__file__).resolve().parents[1]
BCFG = json.loads((ROOT / "config/benchmark.json").read_text())
OUT = ROOT / "data/processed/cases"


def seed_of(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def eval_seeds(case_id, R):
    b = seed_of(case_id) % 10_000_000
    return [b * 100 + r for r in range(R)]


def plan_seeds(case_id, R):
    b = seed_of("plan:" + case_id) % 10_000_000
    return [10_000_000_000 + b * 100 + r for r in range(R)]


def nearest_km(net, lat, lon):
    return float(hazard._dist(net, lat, lon).min())


def shortlist(E, net, rng, groups=("hazard", "news")):
    """Group-wise shortlist (hazard records; news clusters). Within a group: all events within near_km of a node
    (news also need >= min_news_sources domains or a linked hazard record) plus far negatives = fraction x kept."""
    E = E.copy()
    E["nearest_node_km"] = [nearest_km(net, a, b) for a, b in zip(E.lat, E.lon)]
    near = E.nearest_node_km <= BCFG["near_km"]
    E["group"] = np.where(E.event_id.str.startswith(("EV-USGS", "EV-GDACS")), "hazard", "news")
    lk = E["linked_hazard"] if "linked_hazard" in E else pd.Series(index=E.index, dtype=object)
    ok = (E.group == "hazard") | (E.num_sources.fillna(1) >= BCFG["min_news_sources"]) | lk.notna()
    parts = []
    for g in groups:
        G = E[(E.group == g) & ok & E.split.notna()]
        keep = G[near.loc[G.index]]
        far = G[~near.loc[G.index]]
        neg = far.sample(min(len(far), int(BCFG["far_negative_fraction"] * len(keep))), random_state=BCFG["seed"] + len(g))
        parts += [keep, neg]
    S = pd.concat(parts).drop_duplicates("event_id").sort_values("occ_start")
    S["case_id"] = ["C-" + e.replace("EV-", "") for e in S.event_id]
    return S


def affected(net, base, hold):
    """Node affected if its cumulative throughput ever lags the paired baseline by >= k days of its
    planned rate (and >= min units). Peak deficit, so later catch-up does not hide an outage."""
    deficit = np.cumsum(base["thru_ts"] - hold["thru_ts"], axis=0).max(0)
    thr = np.maximum(BCFG["affected_deficit_days"] * net.dem, BCFG["affected_min_units"])
    return [net.ids[i] for i in range(net.nN) if deficit[i] >= thr[i]]


def causal_paths(net, hit, aff):
    A = {net.ix[a] for a in aff}; paths = []
    for h in hit:
        hi = net.ix[h]
        if hi not in A:
            continue
        # DFS restricted to affected nodes
        stack = [(hi, [hi])]
        seen = set()
        while stack:
            x, p = stack.pop()
            if net.type[x] == "MARKET":
                paths.append([net.ids[i] for i in p]); continue
            for c in net.children[x]:
                if c in A and (x, c) not in seen:
                    seen.add((x, c)); stack.append((c, p + [c]))
    return paths


def candidate_actions(net, dis, aff):
    """Oracle-informed candidate levers (truth side) used only to define the reference action."""
    lv = []
    for nid in dis.node_loss:
        i = net.ix[nid]; t = net.type[i]
        if t in ("T1", "T2", "T3") and (net.alt_src[(net.src == i) & (net.mode == "supply")] >= 0).any():
            lv.append(("alt", nid))
        if t == "PLANT":
            lv.append(("shift", nid))
        if t in ("PORT_EXP", "PORT_IMP"):
            lv.append(("divert", nid))
    whs = sorted({w for w in aff if w.startswith("WH")} | {net.ids[net.wd_wh[np.where(net.wd_dc == net.ix[d])[0][0]]] for d in aff if d.startswith("DC")})
    if whs:
        lv.append(("expedite", tuple(whs))); lv.append(("realloc", tuple(whs)))
    return lv


def lever_action(l):
    f, x = l
    return Action.from_levers([(f, y) for y in (x if isinstance(x, tuple) else (x,))])


def truth_case(net, row, R):
    cid = row["case_id"]; seeds = eval_seeds(cid, R)
    ev = {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in row.items()}
    dis, meta = hazard.generate(net, ev, seed_of("truth:" + cid))
    base = simulate(net, Disruption(), Action(), seeds)
    res = {"case_id": cid, "event_id": row["event_id"], "split": row["split"], "network": net.tag,
           "disruption": dis.to_json(), "hazard_meta": meta, "R": R}
    if not dis.node_loss and not dis.edge_delay:
        hold = base
    else:
        hold = simulate(net, dis, Action(), seeds)
    aff = affected(net, base, hold) if hold is not base else []
    hit = list(dis.node_loss)
    eff = float(hold["total_cost"].mean() - base["total_cost"].mean())
    material = eff >= BCFG["material_cost"]
    res.update({"hit_nodes": hit, "affected_nodes": aff, "causal_paths": causal_paths(net, hit, aff),
                "effect_cost": eff, "effect_backorder": float(hold["backorder_unit_days"].mean() - base["backorder_unit_days"].mean()),
                "material": bool(material), "impact_class": row["category"] if material else "none",
                "baseline_cost": float(base["total_cost"].mean())})
    # node-level deficits (end-of-horizon and peak) and market late units, for causal evaluation
    if hold is not base:
        dts = base["thru_ts"] - hold["thru_ts"]
        end = dts.sum(0); peak = np.cumsum(dts, 0).max(0)
        res["node_deficit_end"] = {net.ids[i]: round(float(end[i]), 2) for i in range(net.nN) if abs(end[i]) > 1}
        res["node_deficit_peak"] = {net.ids[i]: round(float(peak[i]), 2) for i in range(net.nN) if peak[i] > 1}
        # interventional truth: each hit node failing alone (val/test only) -> downstream late units, cost effect
        if row["split"] != "train" and not os.environ.get("ACSC_SKIP_DO"):
            do = {}
            for h in hit:
                d1 = Disruption({h: dis.node_loss[h]}, {})
                r1 = simulate(net, d1, Action(), seeds)
                late = (base["thru_ts"] - r1["thru_ts"]).sum(0)[net.mk].sum()
                do[h] = {"late_units": float(late), "effect_cost": float(r1["total_cost"].mean() - base["total_cost"].mean())}
            res["do_truth"] = do
    else:
        res["node_deficit_end"] = {}; res["node_deficit_peak"] = {}
    acts = {"hold": hold}
    if hold is not base:
        lv = candidate_actions(net, dis, aff)
        for l in lv:
            a = lever_action(l); acts[a.key()] = simulate(net, dis, a, seeds)
        if len(lv) > 1:
            # all levers, and best pairwise combination of the two best single levers
            singles = sorted(((acts[lever_action(l).key()]["total_cost"].mean(), l) for l in lv))
            a = Action.from_levers([(f, y) for _, (f, x) in singles[:2] for y in (x if isinstance(x, tuple) else (x,))])
            acts[a.key()] = simulate(net, dis, a, seeds)
            a = Action.from_levers([(f, y) for (f, x) in lv for y in (x if isinstance(x, tuple) else (x,))])
            if a.key() not in acts:
                acts[a.key()] = simulate(net, dis, a, seeds)
    res["actions"] = {k: summarise(v) for k, v in acts.items()}
    best = min(res["actions"], key=lambda k: res["actions"][k]["total_cost"])
    res["reference_action"] = best
    res["balance_max"] = float(max(abs(v["balance_residual"]).max() for v in acts.values()))
    return res


def summarise(r):
    out = {k: float(np.mean(v)) for k, v in r.items() if k not in ("thru", "thru_ts", "balance_residual")}
    out["total_cost_reps"] = [float(x) for x in r["total_cost"]]
    out["fill_reps"] = [float(x) for x in r["fill_rate"]]
    out["ttr_reps"] = [float(x) for x in r["ttr_days"]]
    out["balance_residual"] = r["balance_residual"]
    return out


def run(tag, split_filter=None, worker=0, nworkers=1):
    net = Network(tag)
    S = pd.read_csv(ROOT / "data/processed" / f"CASE_{tag}.csv")
    if split_filter:
        S = S[S.split.isin(split_filter.split(","))]
    d = OUT / tag; d.mkdir(parents=True, exist_ok=True)
    for k, row in enumerate(S.to_dict("records")):
        if k % nworkers != worker:
            continue
        f = d / f"{row['case_id']}.json"
        if f.exists():
            continue
        R = BCFG["reps_train"] if row["split"] == "train" else BCFG["reps_eval"]
        res = truth_case(net, row, R)
        res["actions"] = {a: {**v, "balance_residual": float(abs(np.asarray(v["balance_residual"])).max())} for a, v in res["actions"].items()}
        f.write_text(json.dumps(res, default=float))
        del res; import gc; gc.collect()


if __name__ == "__main__":
    if sys.argv[1] == "shortlist":
        tag = sys.argv[2]
        net = Network(tag); E = pd.read_csv(ROOT / "data/processed/EVENT.csv"); E["occ_start"] = pd.to_datetime(E.occ_start, utc=True, format="mixed")
        groups = tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else ("hazard", "news")
        S = shortlist(E, net, np.random.default_rng(BCFG["seed"]), groups)
        S.to_csv(ROOT / "data/processed" / f"CASE_{tag}.csv", index=False)
        print(S.groupby(["split", "category"]).size().unstack(fill_value=0))
    else:
        run(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "all" else None,
            int(sys.argv[4]) if len(sys.argv) > 4 else 0, int(sys.argv[5]) if len(sys.argv) > 5 else 1)
