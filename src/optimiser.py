"""Response optimisation (OR-Tools MILP) + digital-twin verification with planning seeds.

Inputs are ESTIMATES (predicted disrupted nodes, outage size/duration, downstream late units by
region). Levers: alt(h) qualified alternate supplier, shift(p) production reallocation,
divert(port), expedite(WH) air freight, realloc(WH) inter-warehouse transfer.
Constraints: alternate qualification (only nodes with a qualified alternate), alternate/port/air
capacity, lead-time feasibility (qualification and transit must finish inside the disruption),
recoverable units bounded by estimated losses per loss pool, and a mitigation budget.
Objective: maximise value of recovered late units minus mitigation cost.
"""
import json, math
from pathlib import Path
import numpy as np
from ortools.linear_solver import pywraplp
from twin import Action, Disruption, simulate, SIMCFG

ROOT = Path(__file__).resolve().parents[1]
OC = json.loads((ROOT / "config/optimiser.json").read_text())
LV = SIMCFG["levers"]


def region_of_market(net):
    """market index -> WH node index (via its DC)."""
    dc_wh = {int(d): int(w) for w, d in zip(net.wd_wh, net.wd_dc)}
    return {int(m): dc_wh[int(net.dc[net.mk_dc[k]])] for k, m in enumerate(net.mk)}


def build_levers(net, ns, hits, late_by_hit, dur_by_hit, aff, kappa):
    """Return list of lever dicts with capacity (units), cost, pool and value per unit."""
    r_of = region_of_market(net)
    W = SIMCFG["levers"]["window_days"]
    levers, pools = [], {}
    win = W
    for h, o in hits:
        L = late_by_hit.get(h, 0.0)
        if L <= 0:
            continue
        pools[("h", h)] = L
        dur = max(1.0, dur_by_hit.get(h, 10.0))
        t = net.type[h]
        if t in ("T1", "T2", "T3"):
            es = np.where((net.src == h) & (net.mode == "supply") & (net.alt_src >= 0))[0]
            if len(es):
                spare = sum(net.cap[net.alt_src[e]] - net.dem[net.alt_src[e]] for e in es) * LV["alt_spare_fraction"]
                eta = max(0.0, (dur - LV["alt_qualification_days"] - LV["alt_extra_lead"]) / dur)
                cap = min(spare * min(dur, win), sum(net.rate[e] for e in es) * dur) * eta
                levers.append({"lever": ("alt", net.ids[h]), "pool": ("h", h), "cap": cap,
                               "fixed": LV["alt_fixed"], "unit": LV["alt_unit"], "moved": cap})
        if t == "PLANT":
            others = [p for p in net.plants if p != h]
            spare = sum(net.dem[p] * LV["shift_uplift"] for p in others)
            cap = spare * min(win, dur + 10) * 0.7
            levers.append({"lever": ("shift", net.ids[h]), "pool": ("h", h), "cap": cap, "fixed": LV["shift_fixed"],
                           "unit": LV["shift_unit"], "moved": cap})
        if t in ("PORT_EXP", "PORT_IMP"):
            a = net.alt_port[int(h)]
            spare = max(0.0, net.cap[a] - net.dem[a])
            eta = max(0.0, (dur - LV["divert_extra_lead"]) / dur)
            cap = min(spare * dur, net.dem[h] * dur) * eta
            levers.append({"lever": ("divert", net.ids[h]), "pool": ("h", h), "cap": cap, "fixed": LV["divert_fixed"],
                           "unit": LV["divert_unit"], "moved": cap})
    # regional levers: late units by WH region
    reg = {}
    for h, L in late_by_hit.items():
        Fm = ns.F[h, net.mk]; tot = Fm.sum()
        if tot <= 0:
            continue
        for k, m in enumerate(net.mk):
            if Fm[k] > 0:
                w = r_of[int(m)]; reg[w] = reg.get(w, 0.0) + L * Fm[k] / tot
    for w, L in reg.items():
        if L < OC["min_region_late_units"]:
            continue
        pools[("w", w)] = L
        moved = LV["air_daily_fraction"] * net.dem[w] * win * OC["air_utilisation"]
        levers.append({"lever": ("expedite", net.ids[w]), "pool": ("w", w), "cap": min(L, moved) * OC["air_effectiveness"],
                       "fixed": LV["expedite_fixed"], "unit": LV["air_unit"], "moved": moved})
        mv = LV["realloc_days"] * net.dem[w] * OC["realloc_utilisation"]
        levers.append({"lever": ("realloc", net.ids[w]), "pool": ("w", w), "cap": min(L, mv) * OC["realloc_effectiveness"],
                       "fixed": LV["realloc_fixed"], "unit": LV["realloc_unit"], "moved": mv})
    total_late = sum(late_by_hit.values())
    return levers, pools, total_late


def solve(levers, pools, total_late, kappa, budget=None, k_best=3):
    """MILP; returns up to k_best distinct plans (no-good cuts) with objective values."""
    budget = OC["budget"] if budget is None else budget
    plans = []
    if not levers:
        return [{"levers": [], "obj": 0.0, "status": "no_levers"}]
    cuts = []
    for it in range(k_best):
        s = pywraplp.Solver.CreateSolver("SCIP")
        x = [s.BoolVar(f"x{i}") for i in range(len(levers))]
        r = [s.NumVar(0, float(max(l["cap"], 0)), f"r{i}") for i, l in enumerate(levers)]
        for i, l in enumerate(levers):
            s.Add(r[i] <= float(max(l["cap"], 0)) * x[i])
        for p, L in pools.items():
            idx = [i for i, l in enumerate(levers) if l["pool"] == p]
            if idx:
                s.Add(sum(r[i] for i in idx) <= float(L))
        s.Add(sum(r) <= float(total_late))          # regional and node pools describe the same lost units
        cost = [float(l["fixed"] + l["unit"] * l["moved"]) * x[i] for i, l in enumerate(levers)]
        s.Add(sum(cost) <= float(budget))
        for cut in cuts:
            s.Add(sum(1 - x[i] for i in cut) + sum(x[i] for i in range(len(levers)) if i not in cut) >= 1)
        s.Maximize(float(kappa) * sum(r) - sum(cost))
        st = s.Solve()
        if st not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            break
        sel = [i for i in range(len(levers)) if x[i].solution_value() > 0.5]
        plans.append({"levers": [levers[i]["lever"] for i in sel], "obj": s.Objective().Value(), "status": "optimal",
                      "recovered": sum(r[i].solution_value() for i in sel)})
        cuts.append(sel)
        if not sel:
            break
    return plans


def to_action(levers):
    return Action.from_levers([(f, x) for f, x in levers])


_VMEMO = {}


def baseline_cost(net, seeds):
    mk = (net.tag, "baseline", "hold", tuple(seeds))
    if mk not in _VMEMO:
        _VMEMO[mk] = simulate(net, Disruption(), Action(), seeds)["total_cost"].tolist()
    return float(np.mean(_VMEMO[mk]))


def verify(net, scenarios, plans, seeds):
    """Stochastic verification: evaluate hold and candidate plans in the twin over exposure-uncertainty
    scenarios x planning seeds (independent of evaluation seeds). Memoised on exact inputs."""
    cand = {"hold": Action()}
    for p in plans:
        a = to_action(p["levers"])
        cand[a.key()] = a
    res = {}
    for k, a in cand.items():
        vals = []
        for dis in scenarios:
            dk = json.dumps(dis.to_json(), sort_keys=True)
            mk = (net.tag, dk, k, tuple(seeds))
            if mk not in _VMEMO:
                r = simulate(net, dis, a, seeds) if (dis.node_loss or dis.edge_delay or not a.is_hold()) else None
                _VMEMO[mk] = r["total_cost"].tolist() if r is not None else None
            vals.append(_VMEMO[mk])
        if any(v is None for v in vals):   # empty scenario under hold: cost equals baseline; evaluate once
            mk = (net.tag, "baseline", "hold", tuple(seeds))
            if mk not in _VMEMO:
                _VMEMO[mk] = simulate(net, Disruption(), Action(), seeds)["total_cost"].tolist()
            vals = [v if v is not None else _VMEMO[mk] for v in vals]
        flat = np.array(vals, float).ravel()
        res[k] = {"mean": float(flat.mean()), "std": float(flat.std())}
    best = min(res, key=lambda k: res[k]["mean"])
    ordered = sorted(res.values(), key=lambda v: v["mean"])
    margin = (ordered[1]["mean"] - ordered[0]["mean"]) if len(ordered) > 1 else 0.0
    return cand[best], res, margin
