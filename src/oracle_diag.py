"""Post-hoc DIAGNOSTIC (not a tuned system): where does E's decision failure come from?
On material test cases (clean evidence), replace E's estimates step by step with simulator truth:
  O0  E as frozen (its own exposure estimate)
  O1  oracle exposure: true disrupted nodes, severities and durations (and true edge delays); DoWhy effect,
      MILP and twin verification unchanged (verification scenario = the true disruption)
  O2  O1 plus oracle effect: MILP loss pools use the true downstream late units from the case's hold run
Actions are scored with the case's evaluation seeds exactly as in the main benchmark."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from run_benchmark import load_models, load_split, evidence_items
from evidence import Gazetteer
from extract import extract_claims, audit
from twin import Disruption, Action
import optimiser as OPT, cases as CS, evaluate as EV, systems as SY


def main(reps=None, tag_out=""):
    E = load_models("ref")["E"]; net = E.net; gaz = Gazetteer()
    V = pd.read_csv(ROOT / "data/processed/EVIDENCE.csv")
    cs, meta = load_split("ref", "test")
    mat = [c for c in cs if c["material"]]
    recs = []
    for c in mat:
        items = evidence_items(V, c["event_id"]); f = audit(extract_claims(items, gaz), items)[0]
        dis = Disruption.from_json(c["disruption"])
        hits = [(net.ix[k], v[0] * v[2]) for k, v in dis.node_loss.items()]
        dur = {net.ix[k]: float(v[2]) for k, v in dis.node_loss.items()}
        seeds = CS.plan_seeds(c["case_id"], reps or OPT.OC["planning_reps"])
        out = {}
        for level in ("O1", "O2"):
            if level == "O1":
                U = E.eff.unit_rows(hits, f, float(len(dis.edge_delay) > 0)) if hits else None
                late = {int(h): float(y) for h, y in zip(U.h, E.eff.predict_units(U, "gcm"))} if hits else {}
            else:
                dend = c.get("node_deficit_end", {})
                late_m = np.array([max(0.0, dend.get(net.ids[m], 0.0)) for m in net.mk])
                late = {}
                if hits:
                    Fm = np.array([E.ns.F[h][net.mk] for h, _ in hits]); tot = np.maximum(Fm.sum(0), 1e-9)
                    for k, (h, _) in enumerate(hits):
                        late[h] = float((Fm[k] / tot * late_m).sum())
            aff = {net.ix[a] for a in c["affected_nodes"]}
            levers, pools, tl = OPT.build_levers(net, E.ns, hits, late, dur, aff, E.eff.kappa)
            plans = OPT.solve(levers, pools, tl, E.eff.kappa, k_best=OPT.OC["k_best"])
            cov = SY.playbook_levers(net, [h for h, _ in hits])
            if cov and all(sorted(p["levers"]) != cov for p in plans):
                plans.append({"levers": cov, "obj": None, "status": "coverage"})
            act, vres, margin = OPT.verify(net, [dis], plans, seeds)
            out[level] = act.key()
            out[level + "_late_est"] = sum(late.values())
            out[level + "_n_levers"] = len(levers)
        recs.append({"case_id": c["case_id"], **out})
    # score with evaluation seeds (adds the actions to the case cache like any system action)
    R = []
    for r in recs:
        for level in ("O1", "O2"):
            R.append(SY.out_record({"case_id": r["case_id"]}, "clean", f"oracle_{level}{tag_out}", action_key=r[level], material=True))
    EV.ensure_actions(R, "ref")
    Ev = pd.read_csv(ROOT / "data/processed/EVENT.csv").set_index("event_id")
    sc = EV.score(R, "ref", Ev, {})
    base = pd.read_csv(ROOT / "results/scores_ref_test.csv")
    base = base[(base.condition == "clean") & base.case_id.isin([c["case_id"] for c in mat]) & base.system.isin(["A_rule", "B_ml", "E_proposed"])]
    allp = pd.concat([base, sc], ignore_index=True)
    hold = allp[allp.system == "E_proposed"].assign(system="H_hold", regret=lambda d: d.hold_cost - d.best_cost, acts=False)
    allp = pd.concat([allp, hold], ignore_index=True)
    T = allp.groupby("system").agg(n=("case_id", "nunique"), act_rate=("acts", "mean"), mean_regret=("regret", "mean"),
                                   median_regret=("regret", "median"), correct=("correct", "mean")).reset_index()
    T["regret_vs_hold"] = T.mean_regret - T[T.system == "H_hold"].mean_regret.iloc[0]
    # paired bootstrap of regret reduction vs never act, action count and savings
    import stats as ST
    h = allp[allp.system == "H_hold"].set_index("case_id").regret
    for sname in [x for x in T.system if x.startswith("oracle")]:
        o = allp[allp.system == sname].set_index("case_id")
        d = (o.regret - h.loc[o.index]).to_numpy(); mval, lo, hi = ST.boot_ci(d)
        T.loc[T.system == sname, "diff_vs_hold"] = mval; T.loc[T.system == sname, "diff_lo"] = lo; T.loc[T.system == sname, "diff_hi"] = hi
        acted = o[o.acts]
        T.loc[T.system == sname, "n_actions"] = len(acted)
        T.loc[T.system == sname, "actions_correct"] = int(acted.correct.sum())
        T.loc[T.system == sname, "savings_vs_hold"] = float((acted.hold_cost - acted.cost).sum())
    T.to_csv(ROOT / f"results/oracle_diagnostic{tag_out}.csv", index=False)
    pd.DataFrame(recs).to_csv(ROOT / f"results/oracle_diagnostic_cases{tag_out}.csv", index=False)
    return T


if __name__ == "__main__":
    r = int(sys.argv[1]) if len(sys.argv) > 1 else None
    print(main(r, f"_r{r}" if r else "").round(2).to_string())
