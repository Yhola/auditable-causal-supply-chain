"""Compares the numbers printed in the camera-ready paper with the values in results/ (after they have been rebuilt).
Each value is rounded to the precision printed in the paper before comparison.
Usage: python src/paper_check.py            -> prints one line per value and a final PASS / FAIL count
"""
import json, sys
from pathlib import Path
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
rows = []


def chk(where, name, got, printed, nd):
    g = round(float(got), nd) if nd > 0 else round(float(got))
    rows.append({"paper item": where, "value": name, "printed in paper": printed, "recomputed": g, "match": abs(g - printed) < 1e-9})


def main():
    T = pd.read_csv(RES / "table_main_pooled.csv").set_index("system")
    # Table II
    for s, f1, rc, fa, rg, ar in [("A_rule", .221, .214, .085, 6051, .074), ("B_ml", .305, .281, .012, 2272, .003),
                                  ("E_proposed", .341, .348, .020, 2131, .000), ("H_hold", .164, .000, .000, 2127, .000)]:
        chk("Table II", f"{s} macro-F1", T.loc[s, "macro_f1"], f1, 3); chk("Table II", f"{s} recall", T.loc[s, "recall"], rc, 3)
        chk("Table II", f"{s} false alarm", T.loc[s, "false_alarm"], fa, 3); chk("Table II", f"{s} regret", T.loc[s, "regret"], rg, 0)
        chk("Table II", f"{s} act rate", T.loc[s, "act_rate"], ar, 3)
    for s, lo, hi in [("A_rule", .195, .251), ("B_ml", .252, .347), ("E_proposed", .282, .390)]:
        chk("Table II note", f"{s} macro-F1 CI low", T.loc[s, "f1_lo"], lo, 3); chk("Table II note", f"{s} macro-F1 CI high", T.loc[s, "f1_hi"], hi, 3)
    for s, v in [("A_rule", 66807), ("B_ml", 61286), ("E_proposed", 57897)]:
        chk("Sec. VII-A", f"{s} regret on material cases", T.loc[s, "regret_material"], v, 0)
    # Table III
    for s, f1, rc, fa, rg in [("E_no_causal", .201, .119, .016, 2127), ("E_no_audit", .337, .338, .018, 2131),
                              ("E_no_optimiser", .310, .238, .014, 2670), ("E_no_verify", .310, .238, .014, 2268)]:
        chk("Table III", f"{s} macro-F1", T.loc[s, "macro_f1"], f1, 3); chk("Table III", f"{s} recall", T.loc[s, "recall"], rc, 3)
        chk("Table III", f"{s} false alarm", T.loc[s, "false_alarm"], fa, 3); chk("Table III", f"{s} regret", T.loc[s, "regret"], rg, 0)
    # statistics in Sec. VII-A
    t = json.loads((RES / "tests.json").read_text())
    chk("Sec. VII-A", "Friedman chi-square", t["friedman_regret"]["chi2"], 664.9, 1)
    rp = {x["comparison"]: x for x in t["regret_pairs"]}
    chk("Sec. VII-A", "E-A regret difference", rp["E_proposed - A_rule"]["mean_diff"], -3919, 0)
    chk("Sec. VII-A", "E-A Holm p (x1e39)", rp["E_proposed - A_rule"]["holm_p"] * 1e39, 4.7, 1)
    chk("Sec. VII-A", "E-B regret difference", rp["E_proposed - B_ml"]["mean_diff"], -140, 0)
    chk("Sec. VII-A", "E-B Holm p", rp["E_proposed - B_ml"]["holm_p"], .023, 3)
    chk("Sec. VII-A", "E-B cases that differ", rp["E_proposed - B_ml"]["n_nonzero"], 8, 0)
    chk("Sec. VII-A", "E-H regret difference", rp["E_proposed - H_hold"]["mean_diff"], 4, 0)
    chk("Sec. VII-A", "E-H p", rp["E_proposed - H_hold"]["holm_p"], .36, 2)
    fp = {x["comparison"]: x for x in t["macro_f1_pairs"]}
    chk("Sec. VII-A", "macro-F1 E-A", fp["E_proposed - A_rule"]["mean_diff"], .120, 3)
    chk("Sec. VII-A", "macro-F1 E-A Holm p", fp["E_proposed - A_rule"]["holm_p"], .002, 3)
    chk("Sec. VII-A", "macro-F1 E-B", fp["E_proposed - B_ml"]["mean_diff"], .036, 3)
    chk("Sec. VII-A", "macro-F1 E-B Holm p", fp["E_proposed - B_ml"]["holm_p"], .238, 3)
    # oracle diagnostic
    O = pd.read_csv(RES / "oracle_diagnostic.csv").set_index("system")
    chk("Sec. VII-A oracle", "never-act regret, material cases", O.loc["H_hold", "mean_regret"], 57778, 0)
    chk("Sec. VII-A oracle", "true-exposure regret", O.loc["oracle_O1", "mean_regret"], 12974, 0)
    chk("Sec. VII-A oracle", "CI of change, low", O.loc["oracle_O1", "diff_lo"], -121975, 0)
    chk("Sec. VII-A oracle", "CI of change, high", O.loc["oracle_O1", "diff_hi"], 0, 0)
    chk("Sec. VII-A oracle", "cases acted", O.loc["oracle_O1", "n_actions"], 2, 0)
    chk("Sec. VII-A oracle", "saving vs holding", O.loc["oracle_O1", "savings_vs_hold"], 1881758, 0)
    chk("Sec. VII-A oracle", "variant with true late units", O.loc["oracle_O2", "mean_regret"], 22185, 0)
    chk("Sec. VII-A oracle", "rule on same cases", O.loc["A_rule", "mean_regret"], 73895, 0)
    chk("Sec. VII-A oracle", "ML on same cases", O.loc["B_ml", "mean_regret"], 61424, 0)
    # Table IV
    c = json.loads((RES / "causal_eval_ref.json").read_text())["test"]
    for m, mae, b, sp, auc in [("gcm", 4628, -3419, .35, .91), ("linear", 8487, 3131, .39, .91),
                               ("misspec", 8545, 3086, .41, .92), ("naive", 12419, -3307, .35, .93)]:
        chk("Table IV", f"{m} MAE", c[m]["mae"], mae, 0); chk("Table IV", f"{m} bias", c[m]["bias"], b, 0)
        chk("Table IV", f"{m} Spearman", c[m]["spearman"], sp, 2); chk("Table IV", f"{m} material AUC", c[m]["material_auc"], auc, 2)
    chk("Table IV", "test units", c["n_units"], 187, 0); chk("Table IV", "test cases", c["n_cases"], 117, 0)
    chk("Table IV note", "mean true effect", c["mean_true"], 6235, 0)
    # Table V (grounding ladder)
    g = json.loads((RES / "grounding_eval_ref.json").read_text()); m, e = g["material"], g["exposed"]
    for k, vm, ve in [("hit_R1", .37, .30), ("hit_R2", .40, .37), ("hit_R3", .59, .47)]:
        chk("Table V", f"{k} material", m[k], vm, 2); chk("Table V", f"{k} exposed", e[k], ve, 2)
    for k, vm, ve in [("aff_R0", .075, .342), ("aff_R1", .160, .378), ("aff_R2", .233, .364), ("aff_R3", .289, .412), ("aff_R4", .359, .485)]:
        chk("Table V", f"{k} material", m[k], vm, 3); chk("Table V", f"{k} exposed", e[k], ve, 3)
    chk("Sec. VII-D", "affected F1 without the gate (material)", m["aff_R1raw"], .146, 3)
    chk("Sec. VII-D", "semantic gain, exposed", e["gain_semantic"], .07, 2)
    chk("Sec. VII-D", "semantic gain CI low", e["gain_semantic_ci"][0], .02, 2); chk("Sec. VII-D", "semantic gain CI high", e["gain_semantic_ci"][1], .12, 2)
    chk("Sec. VII-D", "semantic gain, material", m["gain_semantic"], .03, 2)
    chk("Sec. VII-D", "model gap, exposed", e["gap_model"], .10, 2); chk("Sec. VII-D", "model gap, material", m["gap_model"], .19, 2)
    chk("Sec. VII-D", "oracle expected F1 (exposed)", e["hit_R3_expected"], .61, 2)
    chk("Sec. VII-D", "class accuracy (%)", e["class_acc"] * 100, 99, 0)
    chk("Sec. VII-D", "median location error (km)", e["loc_err_median_km"], .3, 1)
    chk("Sec. VII-D", "material cases with no hit node", m["n_edge_only"], 21, 0)
    D = pd.read_csv(RES / "grounding_cases_ref.csv")
    chk("Sec. VII-D", "max location error (km), printed as 'none more than 76'", min(D.loc_err_km.max(), 76), 76, 0)
    fl = D[D.subtype == "FL"]; chk("Sec. VII-D", "floods in exposed cases", len(fl), 90, 0)
    # Table VI (stress conditions)
    S = pd.read_csv(RES / "table_sensitivity.csv").set_index(["scenario", "system"])
    exp = {"base": (42, 14316, 6468, 6079, 6067), "sensA": (53, 22549, 16873, 13937, 19580),
           "sensB": (50, 23299, 15757, 15705, 15554), "sensC": (64, 41176, 37457, 31256, 43382)}
    for sc, (nm, a, b, ee, h) in exp.items():
        chk("Table VI", f"{sc} material cases", S.loc[(sc, "E_proposed"), "n_material"], nm, 0)
        for sys_, v in zip(("A_rule", "B_ml", "E_proposed", "H_hold"), (a, b, ee, h)):
            chk("Table VI", f"{sc} {sys_} regret", S.loc[(sc, sys_), "mean_regret"], v, 0)
    K = pd.read_csv(RES / "table_sensitivity_ranks.csv").set_index("scenario")
    chk("Sec. VII-F", "C: CI low E-never", K.loc["sensC", "ci_lo_E_H_hold"], -31426, 0)
    chk("Sec. VII-F", "C: CI high E-never", K.loc["sensC", "ci_hi_E_H_hold"], 142, 0)
    chk("Sec. VII-F", "C: cases where E saved", K.loc["sensC", "n_cases_E_saves_vs_H"], 4, 0)
    # out-of-distribution and network size
    od = pd.read_csv(RES / "table_ood.csv").set_index(["group", "train", "system"])
    chk("Sec. VII-E", "geo E in-distribution", od.loc[("geo", "id", "E_proposed"), "macro_f1"], .293, 3)
    chk("Sec. VII-E", "geo E held out", od.loc[("geo", "ood", "E_proposed"), "macro_f1"], .242, 3)
    chk("Sec. VII-E", "geo B held out", od.loc[("geo", "ood", "B_ml"), "macro_f1"], .292, 3)
    chk("Sec. VII-E", "geo B in-distribution", od.loc[("geo", "id", "B_ml"), "macro_f1"], .303, 3)
    chk("Sec. VII-E", "cyber E held out", od.loc[("cat", "ood", "E_proposed"), "macro_f1"], .177, 3)
    chk("Sec. VII-E", "cyber E full training", od.loc[("cat", "id", "E_proposed"), "macro_f1"], .163, 3)
    ns = pd.read_csv(RES / "table_netsize.csv").set_index(["network", "system"])
    chk("Sec. VII-E", "small network E", ns.loc[("small", "E_proposed"), "macro_f1"], .340, 3)
    chk("Sec. VII-E", "large network E", ns.loc[("large", "E_proposed"), "macro_f1"], .374, 3)
    chk("Sec. VII-E", "small network B", ns.loc[("small", "B_ml"), "macro_f1"], .203, 3)
    # retrieval
    r = json.loads((RES / "retrieval_eval_ref.json").read_text())["evidence"]
    chk("Sec. VII-G", "recall@1 clean", r["clean"]["recall@1"], .888, 3); chk("Sec. VII-G", "recall@1 noisy", r["noisy"]["recall@1"], .711, 3)

    R = pd.DataFrame(rows)
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 500)
    print(R.to_string(index=False))
    n_bad = int((~R.match).sum())
    print(f"\n{len(R) - n_bad} of {len(R)} printed values match the recomputed results." + ("" if n_bad == 0 else f" {n_bad} DO NOT MATCH."))
    R.to_csv(RES / "paper_check.csv", index=False)
    return n_bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
