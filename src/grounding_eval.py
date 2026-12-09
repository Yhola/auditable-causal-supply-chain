"""Where does event-to-network grounding fail? (camera-ready analysis for reviewer 1; post-hoc, frozen models)

Test cases with a disruption (and the material subset). Clean evidence. Each rung replaces one more input of the
frozen pipeline E with the truth and measures node-level F1 against the simulator:
  R0  recorded   : E's recorded affected nodes (empty when E judged the event not material) -- the paper metric
  R1raw          : exactly E's recorded affected set but without the materiality gate
  R1  extracted  : E's exposure on its own audited claims; predicted hit nodes plus propagated nodes
  R2  gold-attr  : same models, but the event attributes come from the true event record (class, subtype,
                   magnitude, alert, coverage, coordinates) -> removes all evidence-reading (semantic) error
      single swaps from R1: gold location only, gold class only, gold intensity fields only
  R3  footprint oracle : knows the hidden hazard model and the true attributes but not the random draw; predicts the
                   hit set that maximises expected F1 over 300 independent draws, then E's propagation model
  R4  true hits  : the simulator's actual hit nodes, then E's propagation model
Hit-node F1 is scored on cases with at least one hit node; affected-node F1 on all cases (empty/empty = 1).
Also reports how often the extracted attributes are wrong (class, subtype, location error, intensity error).
Systems never use hazard.py; only this diagnostic does (R3)."""
import json, sys, zlib
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import run_benchmark as RB
import hazard
from twin import Network
from evidence import Gazetteer
from extract import extract_claims, audit
from features import frame_intensity, dist_km
from evaluate import setf1

K = 300  # independent hazard draws for the footprint oracle


def gold_frame(row):
    g = lambda k: (None if (k not in row or (isinstance(row[k], float) and np.isnan(row[k]))) else row[k])
    f = {"category": g("category"), "lat": float(row["lat"]), "lon": float(row["lon"]), "n_domains": int(g("num_sources") or 1)}
    for k in ("subtype", "magnitude", "alert"):
        if g(k) is not None:
            f[k] = float(g(k)) if k == "magnitude" else g(k)
    return f


def f1(p, t):
    return setf1(p, t)[2]


def best_set(freq, draws):
    """Top-k nodes by hit frequency, k chosen to maximise mean F1 over the draws (k = 0 allowed)."""
    order = np.argsort(-freq); best, bk = -1.0, 0
    for k in range(0, min(len(order), 40) + 1):
        S = set(order[:k].tolist())
        m = np.mean([f1(S, d) for d in draws])
        if m > best:
            best, bk = m, k
    return set(order[:bk].tolist()), best


def main(tag="ref"):
    M = RB.load_models(tag); E = M["E"]; net = E.net; gaz = Gazetteer()
    V = pd.read_csv(ROOT / "data/processed/EVIDENCE.csv")
    S = pd.read_csv(ROOT / "data/processed/CASE_ref.csv").set_index("case_id")
    cs, _ = RB.load_split(tag, "test")
    cs = [c for c in cs if c["disruption"]["node_loss"] or c["disruption"]["edge_delay"]]
    rec = {}
    for l in open(ROOT / f"outputs/records_{tag}_test.jsonl"):
        r = json.loads(l)
        if r["system"] == "E_proposed" and r["condition"] == "clean" and not r.get("ablation"):
            rec[r["case_id"]] = r
    rows = []
    for c in cs:
        cid = c["case_id"]; row = S.loc[cid].to_dict(); row["case_id"] = cid
        ev = {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in row.items()}
        items = RB.evidence_items(V, c["event_id"])
        fx = audit(extract_claims(items, gaz), items)[0]
        fg = gold_frame(row)
        t_hit = {net.ix[k] for k in c["hit_nodes"]}; t_aff = {net.ix[k] for k in c["affected_nodes"]}

        def est(frame):
            e = E.estimate(frame)
            return {h for h, _ in e["hits"]}, set(e["affected"]) | {h for h, _ in e["hits"]}, set(e["affected"])

        out = {"case_id": cid, "material": c["material"], "category": ev["category"], "subtype": ev.get("subtype"),
               "n_true_hit": len(t_hit), "n_true_aff": len(t_aff)}
        # R0 recorded
        r0 = {net.ix[k] for k in rec[cid]["affected_nodes"]} if cid in rec else set()
        out["aff_R0"] = f1(r0, t_aff)
        variants = {"R1": fx, "R2": fg,
                    "loc": {**fx, "lat": fg["lat"], "lon": fg["lon"]},
                    "cls": {**{k: v for k, v in fx.items() if k not in ("category", "subtype")},
                            **{k: fg[k] for k in ("category", "subtype") if k in fg}},
                    "int": {**{k: v for k, v in fx.items() if k not in ("magnitude", "alert", "n_domains")},
                            **{k: fg[k] for k in ("magnitude", "alert", "n_domains") if k in fg}}}
        for name, fr in variants.items():
            h, a, araw = est(fr)
            out[f"hit_{name}"] = f1(h, t_hit); out[f"aff_{name}"] = f1(a, t_aff); out[f"n_pred_{name}"] = len(h)
            if name == "R1":
                out["aff_R1raw"] = f1(araw, t_aff)   # same output as recorded, only the materiality gate removed
        # R3 footprint oracle
        draws, sev, dur = [], np.zeros(net.nN), np.zeros(net.nN)
        for k in range(K):
            d, _ = hazard.generate(net, ev, zlib.crc32(f"oracle:{cid}:{k}".encode()))
            s = set()
            for nid, v in d.node_loss.items():
                i = net.ix[nid]; s.add(i); sev[i] += v[0]; dur[i] += v[2]
            draws.append(s)
        freq = np.array([sum(i in d for d in draws) for i in range(net.nN)]) / K
        S3, exp_f1 = best_set(freq, draws)
        hits3 = [(i, float(sev[i] / max(freq[i] * K, 1) * dur[i] / max(freq[i] * K, 1))) for i in S3]
        a3 = (set(E.prop.predict(hits3, 0.5)[0]) | S3) if hits3 else set()
        out.update({"hit_R3": f1(S3, t_hit), "hit_R3_expected": exp_f1, "aff_R3": f1(a3, t_aff), "n_pred_R3": len(S3)})
        # R4 true hits through E's propagation
        nl = c["disruption"]["node_loss"]
        hits4 = [(net.ix[k], v[0] * v[2]) for k, v in nl.items()]
        a4 = (set(E.prop.predict(hits4, 0.5)[0]) | t_hit) if hits4 else set()
        out["aff_R4"] = f1(a4, t_aff)
        # attribute errors of the extracted frame
        out["cls_ok"] = fx.get("category") == fg.get("category")
        out["sub_ok"] = (fx.get("subtype") == fg.get("subtype")) if fg.get("category") == "natural_hazard" else np.nan
        out["has_loc"] = "lat" in fx
        out["loc_err_km"] = float(dist_km_pt(fx, fg)) if "lat" in fx else np.nan
        out["int_err"] = abs(frame_intensity(fx) - hazard.intensity(ev))
        rows.append(out)
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / f"results/grounding_cases_{tag}.csv", index=False)
    summ = {}
    for name, d in (("exposed", D), ("material", D[D.material])):
        dh = d[d.n_true_hit > 0]
        s = {"n_cases": int(len(d)), "n_with_hits": int(len(dh)), "n_edge_only": int((d.n_true_hit == 0).sum())}
        for r in ("R1", "R2", "loc", "cls", "int", "R3"):
            s[f"hit_{r}"] = float(dh[f"hit_{r}"].mean())
        s["hit_R3_expected"] = float(dh.hit_R3_expected.mean()); s["hit_R4"] = 1.0
        for r in ("R0", "R1raw", "R1", "R2", "loc", "cls", "int", "R3", "R4"):
            s[f"aff_{r}"] = float(d[f"aff_{r}"].mean())
        s.update({"class_acc": float(d.cls_ok.mean()), "subtype_acc": float(d.sub_ok.dropna().mean()) if d.sub_ok.notna().any() else None,
                  "loc_missing": float(1 - d.has_loc.mean()), "loc_err_median_km": float(d.loc_err_km.median()),
                  "loc_err_gt100km": float((d.loc_err_km > 100).mean()), "int_err_mean": float(d.int_err.mean()),
                  "mean_true_hits": float(dh.n_true_hit.mean()), "mean_pred_hits_R1": float(dh.n_pred_R1.mean()),
                  "mean_pred_hits_R2": float(dh.n_pred_R2.mean()), "mean_pred_hits_R3": float(dh.n_pred_R3.mean())})
        # bootstrap CI for the semantic gain (R2 - R1) and the model gap (R3 - R2) on hit F1
        rng = np.random.default_rng(0)
        for a, b, key in (("hit_R2", "hit_R1", "gain_semantic"), ("hit_R3", "hit_R2", "gap_model")):
            x = (dh[a] - dh[b]).to_numpy()
            bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(10000)]
            s[key] = float(x.mean()); s[key + "_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        summ[name] = s
    (ROOT / f"results/grounding_eval_{tag}.json").write_text(json.dumps(summ, indent=1))
    return summ


def dist_km_pt(a, b):
    p1, p2 = np.radians(a["lat"]), np.radians(b["lat"]); dl = np.radians(b["lon"] - a["lon"])
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(min(1.0, h)))


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1] if len(sys.argv) > 1 else "ref"), indent=1))
